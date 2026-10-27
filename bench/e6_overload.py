"""E6: overload. Open-loop clients arrive at random (Poisson) at a fixed rate, from below to far above
what the pipeline can serve (about 1.1 requests/s of 20 tokens on a 4-core laptop), for worker queue
sizes 4, 8 and 16. Measures how many requests are rejected (RESOURCE_EXHAUSTED), BUSY retries,
latency, and the workers' memory and queue depth.

Arrivals do not wait for earlier requests to finish, so above capacity the load really piles up and
only admission control (max_in_flight) and the bounded queues hold it back.

    python -m bench.e6_overload [--repeats 5] [--rates 0.5 1 2 4] [--queues 4 8 16] [--duration 15]
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from bench.harness import (REQUEST_FIELDS, TOKEN_FIELDS, CsvWriter, WorkerSampler, pipeline, references,
                           request_row, run_request, token_rows, warm_up)
from src import config

EXPERIMENT = "e6"
MAX_NEW = 20
RUN_FIELDS = ["experiment", "queue", "rate", "run", "offered", "served", "rejected", "failed", "wrong",
              "goodput_tok_s", "retries", "rss_a_start_mb", "rss_a_peak_mb", "rss_b_start_mb", "rss_b_peak_mb",
              "queue_a_peak", "queue_b_peak", "recoveries"]
SAMPLE_FIELDS = ["experiment", "queue", "rate", "run", "t", "stage", "rss_bytes", "queue_depth",
                 "cache_bytes", "active_requests"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4], help="arrivals per second")
    ap.add_argument("--queues", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--duration", type=float, default=15.0, help="seconds of arrivals per run")
    args = ap.parse_args(argv)
    refs = references()

    with CsvWriter(f"{EXPERIMENT}_tokens", TOKEN_FIELDS) as tok, \
            CsvWriter(f"{EXPERIMENT}_requests", REQUEST_FIELDS) as req, \
            CsvWriter(f"{EXPERIMENT}_runs", RUN_FIELDS) as runs, \
            CsvWriter(f"{EXPERIMENT}_samples", SAMPLE_FIELDS) as samples:
        for q in args.queues:
            with pipeline(f"e6_q{q}", "--queue", str(q)) as p:
                stub = p.coordinator()
                warm_up(stub)
                for rate in args.rates:
                    for run in range(args.repeats):
                        rng = random.Random(f"{q}-{rate}-{run}")
                        recoveries_before = len(p.status().recoveries)
                        with WorkerSampler(p) as sampler, ThreadPoolExecutor(256) as pool:
                            futures, t_start = [], time.monotonic()
                            t_next = t_start + rng.expovariate(rate)
                            while t_next < t_start + args.duration:
                                time.sleep(max(0.0, t_next - time.monotonic()))
                                r = refs[rng.randrange(len(refs))]
                                futures.append((r, pool.submit(run_request, stub, r["prompt_ids"], MAX_NEW)))
                                t_next += rng.expovariate(rate)
                            results = [(r, f.result()) for r, f in futures]
                        t_end = max(res.t_done for _, res in results)
                        t0 = min(res.t_submit for _, res in results)

                        labels = dict(experiment=EXPERIMENT, config=f"q{q}_r{rate:g}", run=run)
                        for r, res in results:
                            tok.write(token_rows(res, **labels))
                            req.write(request_row(res, r["output_ids"][:MAX_NEW], **labels))
                        samples.write([dict(s, experiment=EXPERIMENT, queue=q, rate=rate, run=run)
                                       for s in sampler.rows])
                        ok = [(r, res) for r, res in results if res.status == "ok"]
                        rss = {s: [x["rss_bytes"] for x in sampler.rows if x["stage"] == s] for s in "AB"}
                        row = dict(
                            experiment=EXPERIMENT, queue=q, rate=rate, run=run, offered=len(results),
                            served=len(ok),
                            rejected=sum(res.status == "RESOURCE_EXHAUSTED" for _, res in results),
                            failed=sum(res.status not in ("ok", "RESOURCE_EXHAUSTED") for _, res in results),
                            wrong=sum(res.token_ids != r["output_ids"][:MAX_NEW] for r, res in ok),
                            goodput_tok_s=sum(len(res.events) for _, res in ok) / (t_end - t0),
                            retries=sum(ev.retries for _, res in ok for _, ev in res.events),
                            rss_a_start_mb=rss["A"][0] / 2**20, rss_a_peak_mb=max(rss["A"]) / 2**20,
                            rss_b_start_mb=rss["B"][0] / 2**20, rss_b_peak_mb=max(rss["B"]) / 2**20,
                            queue_a_peak=sampler.peak("A", "queue_depth"),
                            queue_b_peak=sampler.peak("B", "queue_depth"),
                            recoveries=len(p.status().recoveries) - recoveries_before)
                        runs.write(row)
                        print(f"  queue {q:2} rate {rate:g}/s run {run + 1}/{args.repeats}: "
                              f"{row['served']}/{row['offered']} served, {row['rejected']} rejected, "
                              f"{row['retries']} BUSY retries, peak queue A/B {row['queue_a_peak']}/"
                              f"{row['queue_b_peak']}, wrong {row['wrong']}", flush=True)
                        time.sleep(1.0)   # let the last releases finish before the next run


if __name__ == "__main__":
    main()
