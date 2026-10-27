"""E4: communication cost. Bytes Worker A sends to Worker B for the prefill step vs one decode step,
for prompt lengths 16, 64 and 256 tokens.

Prefill sends one 768-number hidden state per prompt token, so it grows with the prompt; a decode step
sends exactly one. The same runs are repeated with float16 activations (half the bytes) to check whether
the generated tokens change.

    python -m bench.e4_communication [--repeats 5] [--lengths 16 64 256]
"""

from __future__ import annotations

import argparse

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, pipeline, prompt_of_length,
                           request_row, run_request, token_rows, warm_up)
from src.model_core import ReferenceModel

EXPERIMENT = "e4"
MAX_NEW = 20


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 256])
    args = ap.parse_args(argv)

    prompts = {n: prompt_of_length(n) for n in args.lengths}
    ref = ReferenceModel()
    expected = {n: ref.generate(ids, MAX_NEW) for n, ids in prompts.items()}
    del ref

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req:
        for dtype in ("float32", "float16"):
            with pipeline(f"e4_{dtype}", "--activation-dtype", dtype) as p:
                stub = p.coordinator()
                warm_up(stub)
                for n, ids in prompts.items():
                    for run in range(args.repeats):
                        res = run_request(stub, ids, MAX_NEW)
                        labels = dict(experiment=EXPERIMENT, config=f"{dtype}_L{n}", run=run)
                        tok.write(token_rows(res, **labels))
                        req.write(request_row(res, expected[n], **labels))
                    print(f"  {dtype} prompt {n:3}: prefill {res.events[0][1].bytes_a_to_b:,} B, "
                          f"decode {res.events[1][1].bytes_a_to_b:,} B, "
                          f"tokens {'match' if res.token_ids == expected[n] else 'DIFFER'}", flush=True)


if __name__ == "__main__":
    main()
