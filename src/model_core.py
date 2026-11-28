"""GPT-2 forward pass with a KV cache we manage ourselves.

Weights come from Hugging Face, but the cache is plain tensors held in our own objects. That lets
a worker run only some of the blocks, keep one cache per request, throw a cache away on release,
and rebuild it by replay, without depending on the library's internal cache format.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from src import config


@dataclass
class LayerCache:
    """Keys and values of every token seen so far by one attention layer, shape [B, heads, T, head_dim]."""

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.shape[2]


@dataclass
class KVCache:
    """Cache for a contiguous range of layers (a whole model or one pipeline stage) for one request."""

    layers: list[LayerCache] = field(default_factory=list)

    @classmethod
    def empty(cls, n_layers: int) -> "KVCache":
        return cls([LayerCache() for _ in range(n_layers)])

    @property
    def length(self) -> int:
        """Number of tokens cached (same for every layer)."""
        return self.layers[0].length if self.layers else 0

    def nbytes(self) -> int:
        return sum(c.k.numel() * c.k.element_size() * 2 for c in self.layers if c.k is not None)


def load_hf_model(model_dir=config.MODEL_DIR, device: str | None = None) -> GPT2LMHeadModel:
    """Load GPT-2 from local disk in eval mode, float32, with gradients off, on `device` (default config.DEVICE)."""
    model = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True)
    model = model.eval().float().to(device or config.DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _split_heads(x: torch.Tensor) -> torch.Tensor:
    # [B, T, 768] -> [B, 12, T, 64]
    b, t, _ = x.shape
    return x.view(b, t, config.N_HEADS, config.HIDDEN_SIZE // config.N_HEADS).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    # [B, 12, T, 64] -> [B, T, 768]
    b, _, t, _ = x.shape
    return x.transpose(1, 2).reshape(b, t, config.HIDDEN_SIZE)


def embed(wte: torch.nn.Embedding, wpe: torch.nn.Embedding, token_ids: torch.Tensor,
          positions: torch.Tensor) -> torch.Tensor:
    """Token embedding + position embedding. token_ids and positions are [B, T] int64."""
    return wte(token_ids) + wpe(positions)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention where the T new queries are the last T positions of the P+T keys."""
    t_new, t_all = q.shape[2], k.shape[2]
    if t_new == 1:
        # One new token may look at everything before it, so no mask is needed.
        return F.scaled_dot_product_attention(q, k, v)
    if t_new == t_all:
        # Prefill from an empty cache: the usual lower-triangular mask.
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # Several new tokens on top of an existing cache: query i sits at position (t_all - t_new + i).
    past = t_all - t_new
    mask = torch.ones(t_new, t_all, dtype=torch.bool, device=q.device).tril(diagonal=past)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def run_block(block, h: torch.Tensor, cache: LayerCache) -> torch.Tensor:
    """One GPT-2 block (ln_1 -> attention -> residual -> ln_2 -> MLP -> residual), extending its cache."""
    attn = block.attn
    x = block.ln_1(h)
    q, k, v = attn.c_attn(x).split(config.HIDDEN_SIZE, dim=2)
    q, k, v = _split_heads(q), _split_heads(k), _split_heads(v)
    if cache.k is not None:
        k = torch.cat([cache.k, k], dim=2)
        v = torch.cat([cache.v, v], dim=2)
    cache.k, cache.v = k, v
    h = h + attn.c_proj(_merge_heads(attention(q, k, v)))
    h = h + block.mlp(block.ln_2(h))
    return h


def run_blocks(blocks, h: torch.Tensor, cache: KVCache) -> torch.Tensor:
    assert len(blocks) == len(cache.layers)
    for block, layer_cache in zip(blocks, cache.layers):
        h = run_block(block, h, layer_cache)
    return h


def lm_logits(ln_f, wte: torch.nn.Embedding, h: torch.Tensor) -> torch.Tensor:
    """Final layer norm, then the LM head (GPT-2 ties it to the token embedding matrix)."""
    return F.linear(ln_f(h), wte.weight)


def positions_for(start: int, length: int, device=None) -> torch.Tensor:
    """Position IDs [1, length] for tokens that follow `start` already-cached tokens."""
    return torch.arange(start, start + length, dtype=torch.long, device=device).unsqueeze(0)


class ReferenceModel:
    """Single-process GPT-2 using our own forward pass. This is the ground truth for every test."""

    def __init__(self, hf_model: GPT2LMHeadModel | None = None):
        m = hf_model or load_hf_model()
        self.wte, self.wpe = m.transformer.wte, m.transformer.wpe
        self.blocks = list(m.transformer.h)
        self.ln_f = m.transformer.ln_f
        self.device = self.wte.weight.device  # runs wherever the weights are

    @torch.no_grad()
    def forward(self, token_ids: list[int], cache: KVCache) -> torch.Tensor:
        """Run new tokens through all 12 layers on top of `cache`; returns logits of the last token."""
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        h = embed(self.wte, self.wpe, ids, positions_for(cache.length, len(token_ids), self.device))
        h = run_blocks(self.blocks, h, cache)
        return lm_logits(self.ln_f, self.wte, h[:, -1:, :])[0, -1]

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = config.MAX_NEW_TOKENS) -> list[int]:
        """Greedy decoding: one prefill step, then one decode step per new token. Never stops early."""
        cache = KVCache.empty(len(self.blocks))
        out: list[int] = []
        next_id = int(self.forward(prompt_ids, cache).argmax())
        out.append(next_id)
        while len(out) < max_new_tokens:
            next_id = int(self.forward([next_id], cache).argmax())
            out.append(next_id)
        return out
