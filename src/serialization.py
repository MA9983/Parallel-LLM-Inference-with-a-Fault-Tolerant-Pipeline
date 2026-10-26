"""Convert activation tensors to raw bytes and back, for sending them between workers.

The bytes are the tensor's memory in C order, so float32 survives the round trip exactly.
Shape and dtype travel next to the bytes (the Tensor message in proto/pipeline.proto).
"""

from __future__ import annotations

import numpy as np
import torch

_DTYPES = {
    "float32": (torch.float32, np.float32),
    "float16": (torch.float16, np.float16),
}


def to_bytes(t: torch.Tensor, dtype: str = "float32") -> tuple[bytes, list[int], str]:
    """Tensor -> (raw bytes, shape, dtype name). dtype="float16" halves the size but is lossy."""
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    torch_dtype, _ = _DTYPES[dtype]
    arr = t.detach().to("cpu", torch_dtype).contiguous().numpy()
    return arr.tobytes(), list(arr.shape), dtype


def from_bytes(data: bytes, shape: list[int], dtype: str) -> torch.Tensor:
    """Inverse of to_bytes. Always returns a float32 tensor, since the model runs in float32."""
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    _, np_dtype = _DTYPES[dtype]
    expected = int(np.prod(shape)) * np.dtype(np_dtype).itemsize
    if len(data) != expected:
        raise ValueError(f"got {len(data)} bytes, expected {expected} for shape {shape} {dtype}")
    arr = np.frombuffer(data, dtype=np_dtype).reshape(shape)
    return torch.from_numpy(arr.copy()).float()
