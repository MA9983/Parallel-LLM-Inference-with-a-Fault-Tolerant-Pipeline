"""Phase 2: the model split into Stage1 + Stage2 in one process reproduces the reference exactly.

Activations go through to_bytes/from_bytes between the stages, as they will over the network.
"""

import pytest
import torch

from src import config
from src.serialization import from_bytes, to_bytes
from src.stages import Stage1, Stage2


@pytest.fixture(scope="module")
def stages(hf_model):
    return Stage1(config.SPLIT_LAYER, hf_model), Stage2(config.SPLIT_LAYER, hf_model)


def send(h: torch.Tensor) -> torch.Tensor:
    return from_bytes(*to_bytes(h))


def prefill(s1, s2, rid, seq):
    """Run a whole sequence from an empty cache (normal prefill, or a replay). Returns the next token."""
    return s2.forward(rid, send(s1.forward(rid, seq, list(range(len(seq))), reset=True)), reset=True)


def decode(s1, s2, rid, token, position):
    return s2.forward(rid, send(s1.forward(rid, [token], [position])))


def generate(s1, s2, rid, prompt_ids, n, replay_at=None):
    out = [prefill(s1, s2, rid, prompt_ids)]
    while len(out) < n:
        if len(out) == replay_at:
            # Throw both caches away and rebuild them from prompt + everything generated so far.
            s1.release(rid), s2.release(rid)
            out.append(prefill(s1, s2, rid, prompt_ids + out))
        else:
            out.append(decode(s1, s2, rid, out[-1], len(prompt_ids) + len(out) - 1))
    s1.release(rid), s2.release(rid)
    return out


# --- serialization ---------------------------------------------------------------------------

def test_float32_round_trip_is_exact():
    t = torch.randn(1, 37, config.HIDDEN_SIZE)
    data, shape, dtype = to_bytes(t)
    assert len(data) == 37 * config.HIDDEN_SIZE * 4
    assert torch.equal(from_bytes(data, shape, dtype), t)


def test_float16_halves_bytes():
    t = torch.randn(1, 5, config.HIDDEN_SIZE)
    data, shape, dtype = to_bytes(t, "float16")
    assert len(data) == 5 * config.HIDDEN_SIZE * 2
    assert torch.allclose(from_bytes(data, shape, dtype), t, atol=1e-2)


def test_wrong_byte_count_is_rejected():
    data, shape, dtype = to_bytes(torch.zeros(1, 2, config.HIDDEN_SIZE))
    with pytest.raises(ValueError):
        from_bytes(data[:-4], shape, dtype)


# --- split model -----------------------------------------------------------------------------

@pytest.mark.parametrize("i", range(20))
def test_split_matches_reference(stages, references, i):
    s1, s2 = stages
    r = references[i]
    assert generate(s1, s2, f"req-{i}", r["prompt_ids"], config.MAX_NEW_TOKENS) == r["output_ids"]


def test_interleaved_requests_stay_isolated(stages, references):
    """Two requests advanced one step at a time in turn, sharing the same stage objects."""
    s1, s2 = stages
    ra, rb = references[3], references[19]
    out = {"a": [prefill(s1, s2, "a", ra["prompt_ids"])], "b": [prefill(s1, s2, "b", rb["prompt_ids"])]}
    prompts = {"a": ra["prompt_ids"], "b": rb["prompt_ids"]}
    while len(out["a"]) < config.MAX_NEW_TOKENS:
        for rid in ("b", "a"):
            out[rid].append(decode(s1, s2, rid, out[rid][-1], len(prompts[rid]) + len(out[rid]) - 1))
    assert out["a"] == ra["output_ids"]
    assert out["b"] == rb["output_ids"]
    assert s1.release("a") and s1.release("b") and s2.release("a") and s2.release("b")


@pytest.mark.parametrize("replay_at", [1, 17, 49])
@pytest.mark.parametrize("i", [0, 7, 19])
def test_replay_rebuilds_cache_exactly(stages, references, i, replay_at):
    s1, s2 = stages
    r = references[i]
    assert generate(s1, s2, f"replay-{i}", r["prompt_ids"], config.MAX_NEW_TOKENS, replay_at) == r["output_ids"]


@pytest.mark.parametrize("split", [3, 7])
def test_other_split_points_match(hf_model, references, split):
    s1, s2 = Stage1(split, hf_model), Stage2(split, hf_model)
    assert len(s1.blocks) + len(s2.blocks) == config.N_LAYERS
    r = references[5]
    assert generate(s1, s2, "split", r["prompt_ids"], config.MAX_NEW_TOKENS) == r["output_ids"]


def test_wrong_position_is_rejected(stages, references):
    s1, _ = stages
    ids = references[0]["prompt_ids"]
    s1.forward("pos", ids, list(range(len(ids))), reset=True)
    with pytest.raises(ValueError):
        s1.forward("pos", [42], [0])  # should be len(ids)
    s1.release("pos")


def test_release_frees_cache(stages, references):
    s1, s2 = stages
    prefill(s1, s2, "rel", references[0]["prompt_ids"])
    assert s1.cache_length("rel") == len(references[0]["prompt_ids"])
    assert s1.release("rel") and s2.release("rel")
    assert s1.cache_length("rel") == 0
    assert not s1.release("rel")
    assert s1.cache_bytes() == 0 and s2.cache_bytes() == 0
