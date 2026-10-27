# Parallel LLM Inference with a Fault-Tolerant Pipeline

Distributed Systems, Project 38, Team 4 (Mohd Ahmad, Ishaan Giri).

GPT-2 small is split into two pipeline stages that run as separate processes and exchange activations over gRPC. A coordinator serves concurrent requests, applies backpressure, detects worker crashes and recovers them by replaying the prompt. The output must match single-process GPT-2 token for token. See [plan.md](plan.md) for the full phase plan and [docs/](docs/) for the proposal and concept guide.

## Setup

Requirements: Linux or macOS, Python 3.11, about 3 GB of free disk space, no GPU needed.

```bash
# 1. Create the environment (conda, or python3.11 -m venv .venv)
conda create -p ./.venv python=3.11 -y

# 2. Install the pinned libraries (PyTorch CPU build comes from the PyTorch index listed in the file)
./.venv/bin/python -m pip install -r requirements.txt

# 3. Download GPT-2 small once into models/gpt2 (about 500 MB, not committed to git)
./.venv/bin/python scripts/download_model.py

# 4. Check the setup
./.venv/bin/python -m pytest tests/test_setup.py -v
```

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All components; `config.py` holds shared constants (split layer, queue size, deadlines) |
| `proto/` | gRPC / Protocol Buffers definitions |
| `tests/` | pytest suite (correctness, concurrency, crash, duplicate and overload tests) |
| `bench/` | Benchmark scripts; raw CSV results in `bench/results/` |
| `data/` | `prompts.json` (20 test prompts) and, from Phase 1, `reference_outputs.json` |
| `scripts/` | Helper scripts such as `download_model.py` |
| `models/` | Local GPT-2 weights (git-ignored) |
| `docs/` | Proposal, concept guide, writeup |

## Status

- [x] Phase 0: environment, pinned versions, local model, test prompts
- [x] Phase 1: single-process reference with a manual KV cache
- [x] Phase 2: in-process split into two stages
- [x] Phase 3: two processes over gRPC
- [x] Phase 4: concurrency, ordering, duplicate handling (gaps at Worker A are filled by resending only the missing steps)
- [ ] Phase 5: bounded queues and backpressure (implemented, `test_overload.py` passes; review pending)
- [ ] Phase 6: failure detection and recovery by replay (implemented, `test_crash.py` passes; review pending)
- [ ] Phase 7: micro-batching (optional)
- [ ] Phase 8: benchmarks
- [ ] Phase 9: report and demo
