"""Bonus: split point. Compute time per decode step on Worker A and Worker B for splits 5/7, 6/6, 7/5
and 8/4 (blocks on A / blocks on B). B also runs the LM head (768 x 50257 matrix), so an even 6/6 split
of the blocks does not mean an even split of the work.

    python -m bench.split_point [--repeats 5] [--splits 5 6 7 8]
"""

from __future__ import annotations

import argparse

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, pipeline, references, request_row,
                           run_request, token_rows, warm_up)
from src import config

EXPERIMENT = "split"
N_PROMPTS = 5


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--splits", type=int, nargs="+", default=[5, 6, 7, 8])
    args = ap.parse_args(argv)
    refs = references()[:N_PROMPTS]

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req:
        for split in args.splits:
            with pipeline(f"split{split}", "--split", str(split)) as p:
                stub = p.coordinator()
                warm_up(stub)
                for run in range(args.repeats):
                    for r in refs:
                        res = run_request(stub, r["prompt_ids"], config.MAX_NEW_TOKENS)
                        labels = dict(experiment=EXPERIMENT, config=f"{split}/{config.N_LAYERS - split}", run=run)
                        tok.write(token_rows(res, **labels))
                        req.write(request_row(res, r["output_ids"], **labels))
                decode = [ev for _, ev in res.events[1:]]
                print(f"  split {split}/{config.N_LAYERS - split}: A {sum(e.stage_a_ms for e in decode) / len(decode):.2f} ms, "
                      f"B {sum(e.stage_b_ms for e in decode) / len(decode):.2f} ms per decode step", flush=True)


if __name__ == "__main__":
    main()
