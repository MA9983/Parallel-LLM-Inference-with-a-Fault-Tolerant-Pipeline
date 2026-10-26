"""Generated gRPC code for proto/pipeline.proto, rebuilt automatically when the .proto changes.

Everything else imports the messages from here:  from src.rpc import pb, pb_grpc
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from src.config import PROJECT_ROOT

PROTO = PROJECT_ROOT / "proto" / "pipeline.proto"
OUT_DIR = PROJECT_ROOT / "src"
_GENERATED = (OUT_DIR / "pipeline_pb2.py", OUT_DIR / "pipeline_pb2_grpc.py")


def _is_stale() -> bool:
    return any(not f.exists() or f.stat().st_mtime < PROTO.stat().st_mtime for f in _GENERATED)


def generate() -> None:
    """Run protoc into a temp dir, fix the import so it works inside the src package, then swap in."""
    from grpc_tools import protoc

    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        rc = protoc.main([
            "grpc_tools.protoc", f"-I{PROTO.parent}", f"--python_out={tmp}", f"--grpc_python_out={tmp}",
            str(PROTO),
        ])
        if rc != 0:
            raise RuntimeError(f"protoc failed with exit code {rc}")
        grpc_file = Path(tmp) / "pipeline_pb2_grpc.py"
        grpc_file.write_text(grpc_file.read_text().replace(
            "import pipeline_pb2 as pipeline__pb2", "from src import pipeline_pb2 as pipeline__pb2"))
        for f in _GENERATED:
            os.replace(Path(tmp) / f.name, f)  # atomic, so several processes starting at once are safe


if _is_stale():
    generate()

from src import pipeline_pb2 as pb  # noqa: E402
from src import pipeline_pb2_grpc as pb_grpc  # noqa: E402

# gRPC channel options shared by every client: no hidden retries (every retry goes through our own
# step/epoch logic) and room for long replay activations.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
CHANNEL_OPTIONS = [
    ("grpc.enable_retries", 0),
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    # Reconnect quickly after a worker restarts on the same port.
    ("grpc.initial_reconnect_backoff_ms", 100),
    ("grpc.min_reconnect_backoff_ms", 100),
    ("grpc.max_reconnect_backoff_ms", 500),
]
SERVER_OPTIONS = [
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
]

__all__ = ["pb", "pb_grpc", "CHANNEL_OPTIONS", "SERVER_OPTIONS", "generate"]
