"""E5: failure recovery. SIGKILL Worker A or Worker B just before an early, middle or late step of a
request and measure how long the client waits for the next token, split into:

  detection  kill -> coordinator declares the worker failed   (RecoveryEvent.detected_at - killed_at)
  restart    declared failed -> new worker answering, weights loaded   (RecoveryEvent.restart_ms)
  replay     compute time of the REPLAY step that rebuilds both caches  (stage_a_ms + stage_b_ms)
  other      the rest of the client-visible gap (backoff sleeps, RPC overhead)

It also records how many tokens the replay had to resend (prompt + tokens generated so far) and checks
that the output still equals the reference.

    python -m bench.e5_recovery [--repeats 5] [--steps 1 25 49]
"""

from __future__ import annotations

import argparse

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, pipeline, references, request_row,
                           run_request, token_rows, warm_up)
from src import config
from src.rpc import pb

EXPERIMENT = "e5"
RUN_FIELDS = ["experiment", "stage", "at_step", "run", "replayed_tokens", "detection_ms", "restart_ms",
              "replay_ms", "other_ms", "gap_ms", "normal_token_ms", "recoveries", "correct"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 25, 49])
    args = ap.parse_args(argv)
    r = references()[-1]          # the longest test prompt (28 tokens)

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req, \
            CsvWriter(f"{EXPERIMENT}_runs", RUN_FIELDS) as runs, \
            pipeline("e5") as p:
        stub = p.coordinator()
        warm_up(stub)
        for stage in "AB":
            for at_step in args.steps:
                for run in range(args.repeats):
                    before = len(p.status().recoveries)
                    stub.InjectCrash(pb.CrashRequest(stage=stage, at_step=at_step), timeout=5)
                    res = run_request(stub, r["prompt_ids"], config.MAX_NEW_TOKENS)
                    new = list(p.status().recoveries)[before:]
                    labels = dict(experiment=EXPERIMENT, config=f"{stage}@{at_step}", run=run)
                    tok.write(token_rows(res, **labels))
                    req.write(request_row(res, r["output_ids"], **labels))

                    events = [ev for _, ev in res.events]
                    replayed = [ev for ev in events if ev.recovered]
                    normal = [ev.latency_ms for ev in events[1:] if not ev.recovered]
                    row = dict(experiment=EXPERIMENT, stage=stage, at_step=at_step, run=run,
                               recoveries=len(new), normal_token_ms=sum(normal) / max(1, len(normal)),
                               correct=int(res.status == "ok" and res.token_ids == r["output_ids"]))
                    if new and replayed:
                        rec, ev = new[0], replayed[0]
                        row.update(replayed_tokens=len(r["prompt_ids"]) + ev.step,
                                   detection_ms=(rec.detected_at - rec.killed_at) * 1000 if rec.killed_at else "",
                                   restart_ms=rec.restart_ms, replay_ms=ev.stage_a_ms + ev.stage_b_ms,
                                   gap_ms=ev.latency_ms)
                        if rec.killed_at:
                            row["other_ms"] = row["gap_ms"] - row["detection_ms"] - row["restart_ms"] - row["replay_ms"]
                    runs.write(row)
                    print(f"  kill {stage} before step {at_step:2} run {run + 1}/{args.repeats}: "
                          f"gap {row.get('gap_ms', float('nan')):6.0f} ms, recoveries {len(new)}, "
                          f"{'correct' if row['correct'] else 'WRONG'}", flush=True)


if __name__ == "__main__":
    main()
