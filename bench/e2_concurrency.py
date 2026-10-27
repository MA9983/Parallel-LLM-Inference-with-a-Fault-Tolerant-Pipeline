"""E2: concurrency scaling. N clients start at the same moment (N = 1, 2, 4, 8, 16); each asks for
MAX_NEW_TOKENS tokens. Throughput should rise while A and B overlap work, then flatten once the CPU is
saturated, while per-token latency keeps rising.

    python -m bench.e2_concurrency [--repeats 5] [--levels 1 2 4 8 16]
"""

from __future__ import annotations

import argparse

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, pipeline, references, request_row,
                           run_concurrently, token_rows, warm_up)
from src import config

EXPERIMENT = "e2"
RUN_FIELDS = ["experiment", "concurrency", "run", "wall_s", "tokens", "throughput_tok_s", "all_correct"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    args = ap.parse_args(argv)
    refs = references()

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req, \
            CsvWriter(f"{EXPERIMENT}_runs", RUN_FIELDS) as runs, \
            pipeline("e2") as p:
        stub = p.coordinator()
        warm_up(stub)
        for n in args.levels:
            for run in range(args.repeats):
                chosen = [refs[(run * n + i) % len(refs)] for i in range(n)]
                results = run_concurrently(stub, [(r["prompt_ids"], config.MAX_NEW_TOKENS) for r in chosen])
                labels = dict(experiment=EXPERIMENT, config=f"c{n}", run=run)
                correct = True
                for r, res in zip(chosen, results):
                    tok.write(token_rows(res, **labels))
                    req.write(request_row(res, r["output_ids"], **labels))
                    correct &= res.status == "ok" and res.token_ids == r["output_ids"]
                wall = max(r.t_done for r in results) - min(r.t_submit for r in results)
                n_tok = sum(len(r.events) for r in results)
                runs.write(dict(experiment=EXPERIMENT, concurrency=n, run=run, wall_s=wall, tokens=n_tok,
                                throughput_tok_s=n_tok / wall, all_correct=int(correct)))
                print(f"  {n:2} clients run {run + 1}/{args.repeats}: {n_tok / wall:6.1f} tok/s"
                      f"{'' if correct else '  (MISMATCH)'}", flush=True)


if __name__ == "__main__":
    main()
