"""Phase 5 / Test 7: flooding the pipeline gives BUSY retries and polite rejections, never a crash,
and worker memory stays bounded.

The pipeline here has a slow Worker B (40 ms extra per step), tiny queues (2) and at most 4 requests in
flight, so a burst of 16 clients overloads it.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from src.client import generate
from src.rpc import pb
from tests.conftest import start_pipeline, stop_pipeline

N_CLIENTS = 16
MAX_NEW = 12


@pytest.fixture(scope="module")
def slow_pipeline(tmp_path_factory):
    p = start_pipeline(tmp_path_factory, "--delay-ms-b", "40", "--queue", "2", "--max-in-flight", "4")
    yield p
    stop_pipeline(p)


def test_flood(slow_pipeline, references):
    stub = slow_pipeline.coordinator()
    workers = {s: slow_pipeline.worker(s) for s in "AB"}
    rss = {s: [] for s in "AB"}
    queue_depth = {s: [] for s in "AB"}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            for s, w in workers.items():
                hb = w.Heartbeat(pb.HeartbeatRequest(), timeout=2)
                rss[s].append(hb.rss_bytes)
                queue_depth[s].append(hb.queue_depth)
            time.sleep(0.05)

    def client(i):
        r = references[i % len(references)]
        try:
            return r, generate(stub, prompt_ids=r["prompt_ids"], max_new_tokens=MAX_NEW), None
        except grpc.RpcError as e:
            return r, None, e.code()

    # The first wave also warms up PyTorch (allocator, math-library buffers): a one-time jump in memory.
    with ThreadPoolExecutor(N_CLIENTS) as pool:
        results = list(pool.map(client, range(N_CLIENTS)))
    warm_rss = {s: w.Heartbeat(pb.HeartbeatRequest(), timeout=2).rss_bytes for s, w in workers.items()}

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        with ThreadPoolExecutor(N_CLIENTS) as pool:
            for _ in range(3):
                results += list(pool.map(client, range(N_CLIENTS)))
    finally:
        stop.set()
        sampler.join()

    served = [(r, ev) for r, ev, err in results if ev is not None]
    rejected = [err for _, ev, err in results if ev is None]
    assert served, "nothing was served"
    assert rejected, "nothing was rejected: the flood did not overload the pipeline"
    assert set(rejected) == {grpc.StatusCode.RESOURCE_EXHAUSTED}
    for r, events in served:
        assert [e.token_id for e in events] == r["output_ids"][:MAX_NEW]   # still correct under load
    assert sum(e.retries for _, events in served for e in events) > 0      # BUSY backpressure happened
    assert max(queue_depth["B"]) <= 2                                       # queue never above capacity

    # Both workers are alive and, after warm-up, memory stays flat however long the flood lasts.
    for s, w in workers.items():
        hb = w.Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.active_requests == 0
        growth_mb = (max(rss[s]) - warm_rss[s]) / 2**20
        assert growth_mb < 50, f"worker {s} grew {growth_mb:.0f} MB after warm-up"

    status = stub.Status(pb.StatusRequest(), timeout=2)
    assert status.rejected == len(rejected)
    assert not status.recoveries  # overload must not be mistaken for a crash
