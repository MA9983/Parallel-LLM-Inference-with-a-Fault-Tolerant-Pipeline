"""Phase 3 / Test 2: all 20 prompts through the real two-process pipeline, one at a time."""

import grpc
import pytest

from src import config
from src.client import generate
from src.rpc import pb


@pytest.fixture(scope="module")
def stub(pipeline):
    return pipeline.coordinator()


@pytest.mark.parametrize("i", range(20))
def test_pipeline_matches_reference(stub, references, i):
    r = references[i]
    events = generate(stub, prompt_ids=r["prompt_ids"])
    assert [e.step for e in events] == list(range(config.MAX_NEW_TOKENS))  # each step exactly once
    assert [e.token_id for e in events] == r["output_ids"]


def test_text_prompt_is_tokenized_by_coordinator(stub, references):
    r = references[2]
    events = generate(stub, prompt=r["prompt"], max_new_tokens=10)
    assert [e.token_id for e in events] == r["output_ids"][:10]
    assert "".join(e.text for e in events) == r["output_text"][:len("".join(e.text for e in events))]


def test_bytes_transferred(stub, references):
    """Prefill sends every prompt position (768 float32 each); a decode step sends one."""
    r = references[17]
    events = generate(stub, prompt_ids=r["prompt_ids"], max_new_tokens=5)
    per_token = config.HIDDEN_SIZE * 4
    assert events[0].bytes_a_to_b == len(r["prompt_ids"]) * per_token
    assert all(e.bytes_a_to_b == per_token for e in events[1:])


def test_invalid_request_is_rejected(stub):
    with pytest.raises(grpc.RpcError) as err:
        generate(stub, prompt_ids=[1] * 1000, max_new_tokens=100)
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_workers_released_caches(pipeline, references):
    for stage in "AB":
        hb = pipeline.worker(stage).Heartbeat(pb.HeartbeatRequest(), timeout=2)
        assert hb.active_requests == 0
        assert hb.cache_bytes == 0
