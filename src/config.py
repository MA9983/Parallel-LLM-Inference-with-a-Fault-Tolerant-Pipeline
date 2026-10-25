"""Shared constants for every component (workers, coordinator, tests, benchmarks)."""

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
