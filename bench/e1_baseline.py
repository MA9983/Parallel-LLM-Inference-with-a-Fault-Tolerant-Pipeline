"""E1: baseline vs pipeline. Time to first token (TTFT) and per-token latency, one request at a time.

Configs:
  single_process    the whole model in this process (ReferenceModel), no network
  split_inprocess   Stage1 then Stage2 in this process, no network: same maths as the pipeline
  pipeline_local    coordinator + Worker A + Worker B as three processes on this machine, over gRPC
  <label>           (optional) an already-running pipeline elsewhere, e.g. on two laptops:
                    --external HOST:PORT --label two_machines

Each in-process config uses config.TORCH_THREADS threads, the same as one pipeline worker.

    python -m bench.e1_baseline [--repeats 5]
"""

from __future__ import annotations

import argparse
import time

import torch

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, Pipeline, pipeline, references,
                           request_row, run_request, token_rows, warm_up)
from src import config
from src.model_core import KVCache, ReferenceModel, load_hf_model
from src.stages import Stage1, Stage2

EXPERIMENT = "e1"


def _time_inprocess(generate_step, prompt_ids: list[int], max_new: int) -> tuple[list[int], list[float]]:
    """Greedy decoding with a step function; returns tokens and the wall time of each step in ms."""
    tokens, times = [], []
    nxt = None
    for step in range(max_new):
        t0 = time.perf_counter()
        nxt = generate_step(step, prompt_ids if step == 0 else [nxt], len(prompt_ids) + step - 1 if step else 0)
        times.append((time.perf_counter() - t0) * 1000)
        tokens.append(nxt)
    return tokens, times


def _rows_inprocess(cfg: str, run: int, idx: int, prompt_ids, tokens, times, expected):
    t, req_id = time.time(), f"{cfg}-{run}-{idx}"
    tok = [dict(experiment=EXPERIMENT, config=cfg, run=run, request_id=req_id, prompt_len=len(prompt_ids),
                step=s, epoch=0, t_submit=t, t_token=t, latency_ms=ms, bytes_a_to_b=0, stage_a_ms="",
                stage_b_ms="", retries=0, recovered=0) for s, ms in enumerate(times)]
    req = dict(experiment=EXPERIMENT, config=cfg, run=run, request_id=req_id, prompt_len=len(prompt_ids),
               max_new_tokens=len(times), status="ok", t_submit=t, t_first=t, t_done=t, ttft_ms=times[0],
               tokens=len(times), retries=0, correct=int(tokens == expected))
    return tok, req


def bench_inprocess(repeats: int, tok_csv: CsvWriter, req_csv: CsvWriter) -> None:
    torch.set_num_threads(config.TORCH_THREADS)
    hf = load_hf_model()
    ref = ReferenceModel(hf)
    s1, s2 = Stage1(config.SPLIT_LAYER, hf), Stage2(config.SPLIT_LAYER, hf)
    refs = references()

    def single(cache):
        def step(_s, ids, _start):
            return int(ref.forward(ids, cache).argmax())
        return step

    def split(req_id):
        def step(s, ids, start):
            positions = list(range(start, start + len(ids)))
            return s2.forward(req_id, s1.forward(req_id, ids, positions, reset=s == 0), reset=s == 0)
        return step

    for cfg in ("single_process", "split_inprocess"):
        print(f"  {cfg}", flush=True)
        for run in range(-1, repeats):            # run -1 is a warm-up and is not written
            for i, r in enumerate(refs):
                fn = single(KVCache.empty(config.N_LAYERS)) if cfg == "single_process" else split(f"r{i}")
                tokens, times = _time_inprocess(fn, r["prompt_ids"], config.MAX_NEW_TOKENS)
                s1.release(f"r{i}")
                s2.release(f"r{i}")
                if run >= 0:
                    tok, req = _rows_inprocess(cfg, run, i, r["prompt_ids"], tokens, times, r["output_ids"])
                    tok_csv.write(tok)
                    req_csv.write(req)


def bench_pipeline(p: Pipeline, cfg: str, repeats: int, tok_csv: CsvWriter, req_csv: CsvWriter) -> None:
    stub = p.coordinator()
    warm_up(stub)
    for run in range(repeats):
        print(f"  {cfg} run {run + 1}/{repeats}", flush=True)
        for r in references():
            res = run_request(stub, r["prompt_ids"], config.MAX_NEW_TOKENS)
            labels = dict(experiment=EXPERIMENT, config=cfg, run=run)
            tok_csv.write(token_rows(res, **labels))
            req_csv.write(request_row(res, r["output_ids"], **labels))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--external", help="coordinator address of a pipeline that is already running")
    ap.add_argument("--label", default="two_machines", help="config name for --external")
    args = ap.parse_args(argv)

    if args.external:
        # Appends to separate files so the local results are kept.
        with CsvWriter(f"{EXPERIMENT}_{args.label}_tokens", TOKEN_FIELDS) as tok, \
                CsvWriter(f"{EXPERIMENT}_{args.label}_requests", REQUEST_FIELDS) as req:
            bench_pipeline(Pipeline(args.external, "", ""), args.label, args.repeats, tok, req)
        return

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req:
        bench_inprocess(args.repeats, tok, req)
        with pipeline("e1") as p:
            bench_pipeline(p, "pipeline_local", args.repeats, tok, req)


if __name__ == "__main__":
    main()
