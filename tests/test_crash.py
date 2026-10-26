"""Phase 6 / Tests 4 and 5: kill a worker mid-generation; the output is still exactly the reference and
no token is delivered twice.

Kills are SIGKILL (crash-stop). Each recovery restarts a worker process, which takes a few seconds,
so this is the slowest test file.
"""

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import config
from src.client import generate
from src.rpc import pb


def check(events, r):
    assert [e.step for e in events] == list(range(config.MAX_NEW_TOKENS)), "a step was skipped or repeated"
    assert [e.token_id for e in events] == r["output_ids"]


def recoveries(pipeline):
    return list(pipeline.coordinator().Status(pb.StatusRequest(), timeout=2).recoveries)


@pytest.mark.parametrize("stage,step", [("B", 1), ("B", 25), ("B", 49), ("A", 0), ("A", 17), ("A", 49)])
def test_kill_one_worker_at_step(pipeline, references, stage, step):
    stub = pipeline.coordinator()
    before = len(recoveries(pipeline))
    r = references[(step + ord(stage)) % 20]
    assert stub.InjectCrash(pb.CrashRequest(stage=stage, at_step=step), timeout=2).scheduled
    events = generate(stub, prompt_ids=r["prompt_ids"])
    check(events, r)
    rec = recoveries(pipeline)
    assert len(rec) == before + 1 and rec[-1].stage == stage
    if step > 0:
        assert events[step].recovered  # the token for the crash step came from a replay
    assert not any(e.recovered for e in events[step + 1:])


def test_kill_during_concurrent_requests(pipeline, references):
    stub = pipeline.coordinator()
    chosen = references[5:10]
    stub.InjectCrash(pb.CrashRequest(stage="B", at_step=20), timeout=2)
    with ThreadPoolExecutor(len(chosen)) as pool:
        results = list(pool.map(lambda r: generate(stub, prompt_ids=r["prompt_ids"]), chosen))
    for r, events in zip(chosen, results):
        check(events, r)


@pytest.mark.parametrize("seed", range(4))
def test_random_kill_at_random_time(pipeline, references, seed):
    """Kill a random worker at a random moment (not tied to a step) while 3 requests run."""
    rng = random.Random(seed)
    stub = pipeline.coordinator()
    chosen = rng.sample(references, 3)
    stage = rng.choice("AB")

    def killer():
        time.sleep(rng.uniform(0.2, 2.0))
        stub.InjectCrash(pb.CrashRequest(stage=stage, at_step=-1), timeout=2)

    t = threading.Thread(target=killer)
    t.start()
    with ThreadPoolExecutor(len(chosen)) as pool:
        results = list(pool.map(lambda r: generate(stub, prompt_ids=r["prompt_ids"]), chosen))
    t.join()
    for r, events in zip(chosen, results):
        check(events, r)


def test_both_workers_killed(pipeline, references):
    stub = pipeline.coordinator()
    r = references[15]
    stub.InjectCrash(pb.CrashRequest(stage="A", at_step=10), timeout=2)
    stub.InjectCrash(pb.CrashRequest(stage="B", at_step=10), timeout=2)
    check(generate(stub, prompt_ids=r["prompt_ids"]), r)


def test_no_leftover_state_after_crashes(pipeline):
    for stage in "AB":
        hb = pipeline.worker(stage).Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.active_requests == 0
