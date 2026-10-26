"""The two pipeline stages as plain Python classes (no networking).

Stage1 (Worker A): token + position embeddings, then blocks [0, split).
Stage2 (Worker B): blocks [split, 12), final layer norm, LM head, greedy pick of the next token.

Each stage keeps one KV cache per request_id. The worker server (Phase 3) wraps these classes and adds
the ordering, epoch and duplicate rules; the classes only do the maths and hold the caches.
"""

from __future__ import annotations

import gc

import torch

from src import config
from src.model_core import KVCache, embed, lm_logits, load_hf_model, run_blocks


class _Stage:
    def __init__(self, blocks):
        self.blocks = blocks
        self.caches: dict[str, KVCache] = {}

    def _cache_for(self, request_id: str, reset: bool) -> KVCache:
        if reset or request_id not in self.caches:
            self.caches[request_id] = KVCache.empty(len(self.blocks))
        return self.caches[request_id]

    def cache_length(self, request_id: str) -> int:
        cache = self.caches.get(request_id)
        return 0 if cache is None else cache.length

    def release(self, request_id: str) -> bool:
        """Delete a request's cache. Returns False if there was nothing to delete."""
        return self.caches.pop(request_id, None) is not None

    def cache_bytes(self) -> int:
        return sum(c.nbytes() for c in self.caches.values())


class Stage1(_Stage):
    def __init__(self, split: int = config.SPLIT_LAYER, hf_model=None):
        if not 0 < split < config.N_LAYERS:
            raise ValueError(f"split must be between 1 and {config.N_LAYERS - 1}, got {split}")
        m = hf_model or load_hf_model()
        super().__init__(list(m.transformer.h[:split]))
        self.wte, self.wpe = m.transformer.wte, m.transformer.wpe
        if hf_model is None:
            del m
            gc.collect()

    @torch.no_grad()
    def forward(self, request_id: str, token_ids: list[int], positions: list[int],
                reset: bool = False) -> torch.Tensor:
        """Run new tokens through this stage; returns hidden states [1, T, 768].

        reset=True starts the request's cache from empty (used for prefill and for replay).
        """
        cache = self._cache_for(request_id, reset)
        if len(token_ids) != len(positions):
            raise ValueError("token_ids and positions must have the same length")
        if positions[0] != cache.length:
            raise ValueError(f"{request_id}: first position {positions[0]} but cache holds {cache.length} tokens")
        ids = torch.tensor([token_ids], dtype=torch.long)
        pos = torch.tensor([positions], dtype=torch.long)
        return run_blocks(self.blocks, embed(self.wte, self.wpe, ids, pos), cache)


class Stage2(_Stage):
    def __init__(self, split: int = config.SPLIT_LAYER, hf_model=None):
        if not 0 < split < config.N_LAYERS:
            raise ValueError(f"split must be between 1 and {config.N_LAYERS - 1}, got {split}")
        m = hf_model or load_hf_model()
        super().__init__(list(m.transformer.h[split:]))
        self.ln_f = m.transformer.ln_f
        self.wte = m.transformer.wte  # GPT-2's LM head reuses the token embedding matrix
        if hf_model is None:
            del m
            gc.collect()

    @torch.no_grad()
    def forward(self, request_id: str, hidden: torch.Tensor, reset: bool = False) -> int:
        """Run hidden states [1, T, 768] through this stage; returns the greedy next token ID."""
        cache = self._cache_for(request_id, reset)
        h = run_blocks(self.blocks, hidden, cache)
        logits = lm_logits(self.ln_f, self.wte, h[:, -1:, :])
        return int(logits[0, -1].argmax())
