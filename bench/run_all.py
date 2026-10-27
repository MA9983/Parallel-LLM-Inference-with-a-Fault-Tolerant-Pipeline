"""Run every experiment one after another, then make the graphs and the summary table.

    python -m bench.run_all              # full run, 5 repeats each (about 45 minutes on a 4-core laptop)
    python -m bench.run_all --quick      # 1 repeat and fewer settings, to check that everything works

E3 (micro-batching) is not run: Phase 7 was skipped. Experiments run one at a time so they do not
compete for the CPU.
"""

from __future__ import annotations

import argparse
import time

from bench import e1_baseline, e2_concurrency, e4_communication, e5_recovery, e6_overload, plot, split_point


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    r = ["--repeats", "1" if args.quick else "5"]
    steps = [
        ("E1 baseline vs pipeline", e1_baseline.main, r),
        ("E2 concurrency scaling", e2_concurrency.main, r + (["--levels", "1", "4"] if args.quick else [])),
        ("E4 communication cost", e4_communication.main, r),
        ("E5 failure recovery", e5_recovery.main, r + (["--steps", "1"] if args.quick else [])),
        ("E6 overload", e6_overload.main,
         r + (["--queues", "4", "--rates", "4", "--duration", "5"] if args.quick else [])),
        ("Split point", split_point.main, r + (["--splits", "6", "8"] if args.quick else [])),
    ]
    t0 = time.monotonic()
    for name, fn, fn_args in steps:
        print(f"== {name}", flush=True)
        t = time.monotonic()
        fn(fn_args)
        print(f"   done in {time.monotonic() - t:.0f} s", flush=True)
    print("== Graphs and summary", flush=True)
    plot.main()
    print(f"All done in {(time.monotonic() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
