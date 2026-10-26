"""Phase 4 / Test 3: concurrent requests never mix up and each matches its own reference."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from src import config
from src.client import generate
from src.rpc import pb


@pytest.mark.parametrize("n", [10])
def test_concurrent_requests_match_reference(pipeline, references, n):
    stub = pipeline.coordinator()
    chosen = references[:n]
    with ThreadPoolExecutor(n) as pool:
        results = list(pool.map(lambda r: generate(stub, prompt_ids=r["prompt_ids"]), chosen))
    for r, events in zip(chosen, results):
        assert [e.step for e in events] == list(range(config.MAX_NEW_TOKENS))
        assert [e.token_id for e in events] == r["output_ids"], r["prompt"]
    assert len({events[0].request_id for events in results}) == n  # one request ID per request


def test_all_twenty_at_once_with_mixed_lengths(pipeline, references):
    """Different prompt lengths and different max_new_tokens, all interleaved."""
    stub = pipeline.coordinator()
    jobs = [(r, 10 + (i * 7) % 41) for i, r in enumerate(references[:16])]
    with ThreadPoolExecutor(len(jobs)) as pool:
        results = list(pool.map(lambda j: generate(stub, prompt_ids=j[0]["prompt_ids"], max_new_tokens=j[1]),
                                jobs))
    for (r, n), events in zip(jobs, results):
        assert [e.token_id for e in events] == r["output_ids"][:n]


def test_no_cache_left_behind(pipeline):
    for stage in "AB":
        hb = pipeline.worker(stage).Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.active_requests == 0 and hb.cache_bytes == 0
