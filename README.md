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
| `bench/` | Benchmark scripts; raw CSV results in `bench/results/` (laptop CPU) and `bench/results_kaggle/` (two GPUs) |
| `data/` | `prompts.json` (20 test prompts) and, from Phase 1, `reference_outputs.json` |
| `scripts/` | Helper scripts: `download_model.py`, `make_reference.py`, the live demo (`demo.py`) and the Kaggle GPU run (`kaggle_push.py`, `kaggle_gpu_run.py`) |
| `models/` | Local GPT-2 weights (git-ignored) |
| `docs/` | Proposal, concept guide, final report (`Team4_Final_Report.pdf`, LaTeX source in `docs/report/`) |

## Demo

```bash
./.venv/bin/python scripts/demo.py           # about 1 minute; add --pause to wait for Enter between parts
```

Starts the pipeline and shows, with live checks against the single-process output: the same text from one
process and from the pipeline, five users at once, `kill -9` of Worker B in the middle of a reply (the reply
pauses about 5 s, continues in epoch 2 and is still exact), and 40 requests at once (16 served, the rest
refused with "server busy", nothing breaks). The coordinator's log goes to `logs/demo_launcher.log`.

## Benchmarks

```bash
./.venv/bin/python -m bench.run_all            # every experiment, 5 repeats (about an hour on a 4-core laptop)
./.venv/bin/python -m bench.run_all --quick    # 1 repeat, fewer settings: checks that everything runs
./.venv/bin/python -m bench.plot               # rebuild graphs and tables from the CSV files only
```

Each experiment can also run on its own (`python -m bench.e2_concurrency --help`). Raw rows go to `bench/results/*.csv`, graphs to `bench/figures/`, and every table to `bench/results/summary.md`.

| Script | Experiment |
|---|---|
| `bench/e1_baseline.py` | E1: single process vs in-process split vs pipeline (TTFT, per-token latency) |
| `bench/e2_concurrency.py` | E2: 1 to 16 concurrent clients (throughput, latency) |
| `bench/e4_communication.py` | E4: bytes A to B for prompts of 16, 64, 256 tokens, float32 and float16 |
| `bench/e5_recovery.py` | E5: kill A or B early, middle, late (detection, restart, replay time) |
| `bench/e6_overload.py` | E6: Poisson arrivals below and above capacity, queue sizes 4, 8, 16 |
| `bench/split_point.py` | Bonus: split 5/7, 6/6, 7/5, 8/4 (per-stage compute) |

E3 (micro-batching) is not measured because Phase 7 was skipped. To measure two machines, start the workers and coordinator by hand on them and run `python -m bench.e1_baseline --external HOST:PORT --label two_machines`.

## Running on GPUs

Each worker can run on its own GPU. The coordinator, protocol and recovery are unchanged; activations still go
from Worker A to Worker B over gRPC (through host memory).

```bash
python -m src.launcher --device cuda --gpus 0,1                    # Worker A on GPU 0, Worker B on GPU 1
python -m src.launcher --device cuda --gpus 0,0                    # both workers share GPU 0
PIPELINE_DEVICE=cuda PIPELINE_GPUS=0,1 python -m pytest -q         # whole test suite on two GPUs
PIPELINE_DEVICE=cuda PIPELINE_GPUS=0,1 python -m bench.run_all     # every benchmark on two GPUs
```

Needs a CUDA build of PyTorch (the pinned `requirements.txt` installs the CPU build). Tests compare against
`data/reference_outputs.json`, made on the CPU. On the T4s the GPU gave identical outputs for all 20 prompts; on
other GPUs, regenerate the file there with `PIPELINE_DEVICE=cuda python scripts/make_reference.py` (this overwrites it).

**Kaggle ("GPU T4 x2").** `python scripts/kaggle_push.py` packs the project into a private Kaggle script and
starts it on two T4s; it installs the libraries, downloads GPT-2, regenerates the references on the GPU, runs the
tests and every benchmark with two GPUs, then E1 and E2 with one shared GPU and with the CPU only. Needs the Kaggle
CLI and `~/.kaggle/kaggle.json`; options `--quick` (smoke run) and `--tests-only`. Fetch the results with
`kaggle kernels output <user>/parallel-llm-pipeline-gpu -p bench/results_kaggle`, then
`python -m bench.plot_gpu` makes `bench/figures/gpu_comparison.png` and `bench/results_kaggle/summary_gpu.md`.

Results on Kaggle (2× T4, 4 vCPUs): 114/114 tests pass and every output matches single-process inference. Per
token: 83.6 ms CPU only, 11.3 ms one GPU, 11.4 ms two GPUs; throughput peaks at about 147 tok/s. Two GPUs are
barely faster than one because GPT-2 small keeps each T4 only 16–18% busy: the RPC hop (about 3.3 ms per token)
and the host CPU set the pace. See Section 7 of the report.

## Status

- [x] Phase 0: environment, pinned versions, local model, test prompts
- [x] Phase 1: single-process reference with a manual KV cache
- [x] Phase 2: in-process split into two stages
- [x] Phase 3: two processes over gRPC
- [x] Phase 4: concurrency, ordering, duplicate handling (gaps at Worker A are filled by resending only the missing steps)
- [x] Phase 5: bounded queues and backpressure
- [x] Phase 6: failure detection and recovery by replay
- [ ] Phase 7: micro-batching (optional, skipped for now)
- [x] Phase 8: benchmarks (E1, E2, E4, E5, E6 and the split-point bonus)
- [x] Multi-GPU run: one GPU per worker, tests and benchmarks on Kaggle's two T4s
- [x] Phase 9: report (`docs/Team4_Final_Report.pdf`) and live demo (`scripts/demo.py`)
