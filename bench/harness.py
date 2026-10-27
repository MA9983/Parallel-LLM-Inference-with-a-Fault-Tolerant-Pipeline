"""Shared helpers for the benchmarks: start a pipeline, run requests, sample the workers, write CSV.

Every experiment writes raw rows to bench/results/<experiment>_*.csv; bench/plot.py makes every graph
and table from those files, so each number in the report can be traced back to a CSV row.
"""

from __future__ import annotations

import csv
import json
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import grpc

from src import config
from src.rpc import CHANNEL_OPTIONS, pb, pb_grpc

RESULTS_DIR = config.PROJECT_ROOT / "bench" / "results"
LOG_DIR = config.PROJECT_ROOT / "logs"

# One row per token, as listed in plan.md (Phase 8), plus labels saying which run it belongs to.
TOKEN_FIELDS = ["experiment", "config", "run", "request_id", "prompt_len", "step", "epoch", "t_submit",
                "t_token", "latency_ms", "bytes_a_to_b", "stage_a_ms", "stage_b_ms", "retries", "recovered"]
# One row per request.
REQUEST_FIELDS = ["experiment", "config", "run", "request_id", "prompt_len", "max_new_tokens", "status",
                  "t_submit", "t_first", "t_done", "ttft_ms", "tokens", "retries", "correct"]


def references() -> list[dict]:
    return json.loads(config.REFERENCE_FILE.read_text())


def prompt_of_length(n: int) -> list[int]:
    """A real-text prompt of exactly n tokens: the test prompts joined together, repeated if needed."""
    ids: list[int] = []
    while len(ids) < n:
        for r in references():
            ids += r["prompt_ids"]
    return ids[:n]


# ---- pipeline processes ----------------------------------------------------------------------------

def _free_ports(n: int) -> list[int]:
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


@dataclass
class Pipeline:
    coord_addr: str
    a_addr: str
    b_addr: str

    def coordinator(self):
        return pb_grpc.CoordinatorStub(grpc.insecure_channel(self.coord_addr, options=CHANNEL_OPTIONS))

    def worker(self, stage: str):
        addr = self.a_addr if stage == "A" else self.b_addr
        return pb_grpc.StageStub(grpc.insecure_channel(addr, options=CHANNEL_OPTIONS))

    def status(self) -> pb.StatusReply:
        return self.coordinator().Status(pb.StatusRequest(), timeout=5)


@contextmanager
def pipeline(name: str, *launcher_args: str):
    """Start coordinator + Worker A + Worker B (python -m src.launcher) on free ports; stop them after."""
    port, port_a, port_b = _free_ports(3)
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"bench_{name}.log"
    cmd = [sys.executable, "-m", "src.launcher", "--port", str(port), "--port-a", str(port_a),
           "--port-b", str(port_b), *launcher_args]
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
    p = Pipeline(f"127.0.0.1:{port}", f"127.0.0.1:{port_a}", f"127.0.0.1:{port_b}")
    try:
        deadline = time.monotonic() + 180
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"launcher exited early, see {log_path}")
            try:
                p.status()
                break
            except grpc.RpcError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"pipeline did not start, see {log_path}") from None
                time.sleep(0.25)
        print(f"  pipeline '{name}' up ({' '.join(launcher_args) or 'defaults'})", flush=True)
        yield p
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# ---- requests --------------------------------------------------------------------------------------

@dataclass
class Result:
    prompt_ids: list[int]
    max_new_tokens: int
    t_submit: float
    t_done: float = 0.0
    status: str = "ok"                     # ok, or the gRPC status code name
    events: list[tuple[float, pb.TokenEvent]] = field(default_factory=list)   # (arrival time, event)

    @property
    def token_ids(self) -> list[int]:
        return [ev.token_id for _, ev in self.events]


def run_request(stub, prompt_ids: list[int], max_new_tokens: int, timeout: float = 600) -> Result:
    """One client request; records when each token arrived. Never raises on an RPC error."""
    res = Result(list(prompt_ids), max_new_tokens, time.time())
    try:
        req = pb.GenerateRequest(prompt_ids=prompt_ids, max_new_tokens=max_new_tokens)
        for ev in stub.Generate(req, timeout=timeout):
            res.events.append((time.time(), ev))
    except grpc.RpcError as e:
        res.status = e.code().name
    res.t_done = time.time()
    return res


def run_concurrently(stub, jobs: list[tuple[list[int], int]]) -> list[Result]:
    """Start every (prompt_ids, max_new_tokens) job at the same moment, one thread each."""
    results: list[Result | None] = [None] * len(jobs)
    start = threading.Barrier(len(jobs))

    def go(i):
        start.wait()
        results[i] = run_request(stub, *jobs[i])

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def warm_up(stub) -> None:
    """The first requests pay one-time costs (allocator, math-library buffers); keep them out of results."""
    for r in references()[:2]:
        run_request(stub, r["prompt_ids"], 10)


def token_rows(res: Result, **labels) -> list[dict]:
    return [dict(labels, request_id=ev.request_id, prompt_len=len(res.prompt_ids), step=ev.step,
                 epoch=ev.epoch, t_submit=res.t_submit, t_token=t, latency_ms=ev.latency_ms,
                 bytes_a_to_b=ev.bytes_a_to_b, stage_a_ms=ev.stage_a_ms, stage_b_ms=ev.stage_b_ms,
                 retries=ev.retries, recovered=int(ev.recovered))
            for t, ev in res.events]


def request_row(res: Result, expected: list[int] | None = None, **labels) -> dict:
    first = res.events[0][0] if res.events else 0.0
    return dict(labels, request_id=res.events[0][1].request_id if res.events else "",
                prompt_len=len(res.prompt_ids), max_new_tokens=res.max_new_tokens, status=res.status,
                t_submit=res.t_submit, t_first=first, t_done=res.t_done,
                ttft_ms=(first - res.t_submit) * 1000 if res.events else "",
                tokens=len(res.events), retries=sum(ev.retries for _, ev in res.events),
                correct="" if expected is None or res.status != "ok" else int(res.token_ids == expected))


# ---- worker sampling -------------------------------------------------------------------------------

class WorkerSampler:
    """Polls both workers' heartbeats in the background: memory (RSS) and queue depth over time."""

    def __init__(self, p: Pipeline, period_s: float = 0.05):
        self.workers = {s: p.worker(s) for s in "AB"}
        self.period_s = period_s
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            for s, w in self.workers.items():
                try:
                    hb = w.Heartbeat(pb.HeartbeatRequest(), timeout=1)
                    self.rows.append({"t": time.time(), "stage": s, "rss_bytes": hb.rss_bytes,
                                      "queue_depth": hb.queue_depth, "cache_bytes": hb.cache_bytes,
                                      "active_requests": hb.active_requests})
                except grpc.RpcError:
                    pass
            self._stop.wait(self.period_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def peak(self, stage: str, key: str) -> int:
        return max((r[key] for r in self.rows if r["stage"] == stage), default=0)


# ---- CSV output ------------------------------------------------------------------------------------

class CsvWriter:
    """Appends rows to bench/results/<name>.csv, writing the header on first use."""

    def __init__(self, name: str, fields: list[str]):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = RESULTS_DIR / f"{name}.csv"
        self._f = open(self.path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=fields, extrasaction="ignore")
        self._w.writeheader()

    def write(self, rows) -> None:
        if isinstance(rows, dict):
            rows = [rows]
        self._w.writerows(rows)
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
