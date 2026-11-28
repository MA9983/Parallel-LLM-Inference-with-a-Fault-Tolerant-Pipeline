"""Phase 0 checks: the environment is ready and the local model behaves deterministically."""

import json

import pytest
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from src import config


@pytest.fixture(scope="module")
def model():
    if not (config.MODEL_DIR / "config.json").exists():
        pytest.fail("Model missing: run scripts/download_model.py first")
    m = GPT2LMHeadModel.from_pretrained(config.MODEL_DIR, local_files_only=True)
    return m.eval().float()


@pytest.fixture(scope="module")
def tokenizer():
    return GPT2TokenizerFast.from_pretrained(config.MODEL_DIR, local_files_only=True)


def test_libraries_import():
    import grpc  # noqa: F401
    import grpc_tools  # noqa: F401
    import matplotlib  # noqa: F401
    import pandas  # noqa: F401
    import psutil  # noqa: F401


def test_model_shape_matches_config(model):
    cfg = model.config
    assert cfg.n_layer == config.N_LAYERS
    assert cfg.n_embd == config.HIDDEN_SIZE
    assert cfg.n_head == config.N_HEADS
    assert cfg.vocab_size == config.VOCAB_SIZE
    assert len(model.transformer.h) == config.N_LAYERS
    assert model.transformer.wte.weight.dtype == torch.float32


def test_prompts_file(tokenizer):
    prompts = json.loads(config.PROMPTS_FILE.read_text())
    assert len(prompts) == 20
    assert len(set(prompts)) == 20
    for p in prompts:
        assert 0 < len(tokenizer(p)["input_ids"]) + config.MAX_NEW_TOKENS <= config.MAX_POSITIONS


def test_greedy_generation_is_deterministic(model, tokenizer):
    ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"].to(model.device)
    with torch.no_grad():
        runs = [
            model.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            for _ in range(2)
        ]
    assert torch.equal(runs[0], runs[1])
    assert runs[0].shape[1] == ids.shape[1] + 10
