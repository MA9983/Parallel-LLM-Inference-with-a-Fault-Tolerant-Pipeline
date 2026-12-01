"""Live demo: starts the pipeline and shows the four things the project promises.

    python scripts/demo.py            # runs all four parts one after another (about 1 minute on a laptop)
    python scripts/demo.py --pause    # waits for Enter between parts (for presenting)

1. Same text: the whole model in one process vs the two-worker pipeline.
2. Five users at once, every reply still exact.
3. kill -9 Worker B in the middle of a reply: the reply pauses, the worker is restarted in a new epoch,
   the prompt is replayed, and the finished text is still exactly right.
4. A flood of 40 requests at once: some are refused with "server busy", nothing breaks.

The launcher log (coordinator and supervisor messages) goes to logs/demo_launcher.log.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grpc  # noqa: E402

from src import config  # noqa: E402
from src.client import connect  # noqa: E402
from src.rpc import pb  # noqa: E402

BOLD, DIM, GREEN, RED, YELLOW, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[0m"
LOG = config.PROJECT_ROOT / "logs" / "demo_launcher.log"


def say(title: str, pause: bool) -> None:
    if pause:
        input(f"\n{DIM}[Enter] {title}{RESET}")
    print(f"\n{BOLD}== {title} =={RESET}")


def ok(flag: bool) -> str:
    return f"{GREEN}MATCH{RESET}" if flag else f"{RED}DIFFERENT{RESET}"


def free_ports(n: int) -> list[int]:
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def start_pipeline() -> tuple[subprocess.Popen, str]:
    port, port_a, port_b = free_ports(3)
    LOG.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "src.launcher", "--port", str(port), "--port-a", str(port_a),
           "--port-b", str(port_b)]
    with open(LOG, "w") as log:
        proc = subprocess.Popen(cmd, cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
    addr = f"127.0.0.1:{port}"
    channel, stub = connect(addr)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180:
        if proc.poll() is not None:
            sys.exit(f"launcher exited early, see {LOG}")
        try:
            st = stub.Status(pb.StatusRequest(), timeout=1)
            print(f"pipeline up in {time.monotonic() - t0:.1f}s: coordinator {addr}, "
                  f"Worker A pid {st.pid_a}, Worker B pid {st.pid_b}, epoch {st.epoch}")
            channel.close()
            return proc, addr
        except grpc.RpcError:
            time.sleep(0.25)
    proc.kill()
    sys.exit("pipeline did not start in time")


def part1(stub, refs) -> bool:
    from transformers import GPT2TokenizerFast
    from transformers.utils import logging as hf_logging

    from src.model_core import ReferenceModel, load_hf_model

    hf_logging.disable_progress_bar()

    r = refs[0]
    tok = GPT2TokenizerFast.from_pretrained(config.MODEL_DIR, local_files_only=True)
    t = time.perf_counter()
    single = ReferenceModel(load_hf_model()).generate(r["prompt_ids"])
    single_s = time.perf_counter() - t
    t = time.perf_counter()
    events = list(stub.Generate(pb.GenerateRequest(prompt_ids=r["prompt_ids"])))
    pipe_s = time.perf_counter() - t
    piped = [e.token_id for e in events]
    print(f"prompt: {BOLD}{r['prompt']}{RESET}")
    print(f"  one process ({single_s:.1f}s): {tok.decode(single)!r}")
    print(f"  pipeline    ({pipe_s:.1f}s): {tok.decode(piped)!r}")
    print(f"  {len(piped)} tokens, {sum(e.bytes_a_to_b for e in events):,} bytes A->B   {ok(single == piped)}")
    return single == piped


def part2(stub, refs) -> bool:
    chosen = refs[1:6]
    t = time.perf_counter()
    with ThreadPoolExecutor(len(chosen)) as pool:
        results = list(pool.map(lambda r: list(stub.Generate(pb.GenerateRequest(prompt_ids=r["prompt_ids"]))),
                                chosen))
    took = time.perf_counter() - t
    good = True
    for r, events in zip(chosen, results):
        same = [e.token_id for e in events] == r["output_ids"]
        good &= same
        text = "".join(e.text for e in events)[:48].replace("\n", " ")
        print(f"  {r['prompt'][:28]:<28} -> {text!r:<52} {ok(same)}")
    n = sum(len(x) for x in results)
    print(f"  {len(chosen)} users, {n} tokens in {took:.1f}s = {n / took:.0f} tokens/s together")
    return good


def part3(stub, refs, kill_at: int = 20) -> bool:
    r = refs[6]
    pid_b = stub.Status(pb.StatusRequest(), timeout=2).pid_b
    before = len(stub.Status(pb.StatusRequest(), timeout=2).recoveries)
    print(f"prompt: {BOLD}{r['prompt']}{RESET}   (kill -9 Worker B, pid {pid_b}, after token {kill_at})\n  ",
          end="", flush=True)
    events, last, killed_at = [], time.perf_counter(), 0.0
    for ev in stub.Generate(pb.GenerateRequest(prompt_ids=r["prompt_ids"])):
        gap = time.perf_counter() - last
        last = time.perf_counter()
        if ev.recovered:
            print(f"{YELLOW}[paused {gap:.1f}s, recovered in epoch {ev.epoch}]{RESET}", end="", flush=True)
        print(ev.text, end="", flush=True)
        events.append(ev)
        if len(events) == kill_at:
            os.kill(pid_b, signal.SIGKILL)
            killed_at = time.time()
            print(f"{RED}[kill -9 B]{RESET}", end="", flush=True)
    st = stub.Status(pb.StatusRequest(), timeout=2)
    print()
    for rec in st.recoveries[before:]:
        print(f"  coordinator: worker {rec.stage} failed ({rec.reason}); epoch {rec.old_epoch} -> {rec.new_epoch}, "
              f"noticed after {rec.detected_at - (rec.killed_at or killed_at):.2f}s, "
              f"restart took {rec.restart_ms / 1000:.1f}s; new Worker B pid {st.pid_b}")
    steps_ok = [e.step for e in events] == list(range(len(events)))
    same = [e.token_id for e in events] == r["output_ids"]
    print(f"  steps 0..{len(events) - 1} each delivered once: {ok(steps_ok)}   text vs reference: {ok(same)}")
    return steps_ok and same and len(st.recoveries) > before


def part4(stub, refs, n: int = 40) -> bool:
    served, refused, failed = [], [], []
    lock = threading.Lock()

    def one(i):
        r = refs[i % len(refs)]
        try:
            ev = list(stub.Generate(pb.GenerateRequest(prompt_ids=r["prompt_ids"], max_new_tokens=20)))
            with lock:
                served.append([e.token_id for e in ev] == r["output_ids"][:20])
        except grpc.RpcError as e:
            with lock:
                (refused if e.code() == grpc.StatusCode.RESOURCE_EXHAUSTED else failed).append(e.code().name)

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(one, range(n)))
    print(f"  {n} requests at once (admission limit {config.MAX_IN_FLIGHT}): {len(served)} served "
          f"({sum(served)} exact), {len(refused)} refused \"server busy\", {len(failed)} errors")
    alive = stub.Status(pb.StatusRequest(), timeout=2)
    print(f"  afterwards: still epoch {alive.epoch}, {alive.in_flight} in flight, workers pid "
          f"{alive.pid_a}/{alive.pid_b} alive   {ok(not failed and all(served) and alive.in_flight == 0)}")
    return not failed and all(served) and alive.in_flight == 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pause", action="store_true", help="wait for Enter before each part")
    args = ap.parse_args(argv)
    refs = json.loads(config.REFERENCE_FILE.read_text())

    print(f"{BOLD}Parallel LLM inference with a fault-tolerant pipeline: demo{RESET}")
    print("starting Worker A (layers 0-5), Worker B (layers 6-11) and the coordinator ...")
    proc, addr = start_pipeline()
    channel, stub = connect(addr)
    results = {}
    try:
        say("1. One process vs the pipeline", args.pause)
        results["same text"] = part1(stub, refs)
        say("2. Five users at once", args.pause)
        results["five users"] = part2(stub, refs)
        say("3. kill -9 Worker B in the middle of a reply", args.pause)
        results["crash recovery"] = part3(stub, refs)
        say("4. Flood: 40 requests at once", args.pause)
        results["overload"] = part4(stub, refs)
    finally:
        channel.close()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"\n{BOLD}Summary{RESET}: " + ", ".join(f"{k} {ok(v)}" for k, v in results.items()))
    print(f"{DIM}launcher log: {LOG.relative_to(config.PROJECT_ROOT)}{RESET}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
