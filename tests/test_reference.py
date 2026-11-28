"""Phase 1 / Test 1: our own forward pass and KV cache reproduce Hugging Face's greedy generate()."""

import pytest
import torch

from src import config
from src.model_core import KVCache, ReferenceModel


@pytest.fixture(scope="module")
def ref_model(hf_model):
    return ReferenceModel(hf_model)


def test_reference_file_has_every_prompt(references):
    assert len(references) == 20
    for r in references:
        assert len(r["output_ids"]) == config.MAX_NEW_TOKENS


@pytest.mark.parametrize("i", range(20))
def test_manual_loop_matches_hf_generate(hf_model, ref_model, references, i):
    prompt_ids = references[i]["prompt_ids"]
    with torch.no_grad():
        hf_out = hf_model.generate(
            torch.tensor([prompt_ids], device=hf_model.device), max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False, eos_token_id=None, pad_token_id=50256,
        )[0, len(prompt_ids):].tolist()
    ours = ref_model.generate(prompt_ids)
    assert ours == hf_out
    assert ours == references[i]["output_ids"]


def test_prefill_logits_match_hf(hf_model, ref_model, references):
    prompt_ids = references[1]["prompt_ids"]
    with torch.no_grad():
        hf_logits = hf_model(torch.tensor([prompt_ids], device=hf_model.device)).logits[0, -1]
    ours = ref_model.forward(prompt_ids, KVCache.empty(config.N_LAYERS))
    assert torch.allclose(ours, hf_logits, atol=1e-4)


def test_cache_grows_one_token_per_decode_step(ref_model, references):
    prompt_ids = references[0]["prompt_ids"]
    cache = KVCache.empty(config.N_LAYERS)
    nxt = int(ref_model.forward(prompt_ids, cache).argmax())
    assert cache.length == len(prompt_ids)
    for step in range(1, 4):
        nxt = int(ref_model.forward([nxt], cache).argmax())
        assert cache.length == len(prompt_ids) + step
