"""Shared constants for every component (workers, coordinator, tests, benchmarks)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Model weights are saved here once by scripts/download_model.py; workers load from disk, never the internet.
MODEL_DIR = PROJECT_ROOT / "models" / "gpt2"
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_FILE = DATA_DIR / "prompts.json"
REFERENCE_FILE = DATA_DIR / "reference_outputs.json"

# GPT-2 small
N_LAYERS = 12
HIDDEN_SIZE = 768
N_HEADS = 12
VOCAB_SIZE = 50257
MAX_POSITIONS = 1024

# Pipeline split: Worker A runs blocks [0, SPLIT_LAYER), Worker B runs [SPLIT_LAYER, N_LAYERS)
SPLIT_LAYER = 6

# Generation
MAX_NEW_TOKENS = 50
DTYPE = "float32"

# Distributed-systems parameters (proposal sections 6.5 and 6.6)
QUEUE_CAPACITY = 8
HEARTBEAT_INTERVAL_S = 0.5
MISSED_HEARTBEATS_LIMIT = 3
DECODE_DEADLINE_S = 2.0
PREFILL_DEADLINE_S = 10.0

# Coordinator: admission control, retry backoff on BUSY, and when to give up on a step
MAX_IN_FLIGHT = 16
BACKOFF_START_S = 0.01
BACKOFF_MAX_S = 0.64
STEP_GIVE_UP_S = 120.0
HEARTBEAT_TIMEOUT_S = 0.5
WORKER_START_TIMEOUT_S = 120.0

# Workers drop the cache of a request nobody has touched for this long (abandoned clients).
IDLE_TIMEOUT_S = 60.0
# PyTorch CPU threads per worker; both workers usually share one machine, so each gets a part of it.
TORCH_THREADS = 4

# Where the maths runs: "cpu" (default) or "cuda". With cuda, the launcher gives each worker its own GPU:
# Worker A gets GPU_A and Worker B gets GPU_B (set both to the same index to share one GPU).
# The environment variables let tests and benchmarks, which start the launcher as a subprocess, switch too.
DEVICE = os.environ.get("PIPELINE_DEVICE", "cpu")
GPU_A, GPU_B = (os.environ.get("PIPELINE_GPUS", "0,1").split(",") + ["0"])[:2]

# Default ports (coordinator, Worker A, Worker B)
COORDINATOR_PORT = 50050
WORKER_A_PORT = 50051
WORKER_B_PORT = 50052
