"""Worker server: Stage1 (Worker A) or Stage2 (Worker B) behind gRPC.

Threads inside one worker:
  * gRPC handler threads: reject stale epochs, put the job on a bounded queue (full -> BUSY) and wait.
  * one compute thread: takes jobs in order, applies the per-request step rules, runs the layers.
    It is the only code that touches KV caches, so a request's cache can never be modified twice at once.
  * a janitor thread: drops caches of requests nobody has touched for a while.

Worker A's handler forwards the hidden states to Worker B once its own compute is done, so A's compute
thread can already start on another request's step while B works (pipelining).

Run:  python -m src.worker --stage A --port 50051 --next localhost:50052 --epoch 1
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import signal
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field
from typing import Any

import grpc
import psutil
import torch

from src import config
from src.rpc import CHANNEL_OPTIONS, SERVER_OPTIONS, pb, pb_grpc
from src.serialization import from_bytes, to_bytes

log = logging.getLogger("worker")


@dataclass
class RequestState:
    """What a worker remembers about one request between steps."""

    epoch: int                 # epoch in which this cache was built
    expected_step: int = 0     # next step this worker will compute
    last_step: int = -1        # most recent step computed
    last_output: Any = None    # A: pb.Tensor it sent to B; B: the token it produced
    touched: float = field(default_factory=time.monotonic)


@dataclass
class Outcome:
    status: int
    output: Any = None         # pb.Tensor (A) or int token (B); None if there is nothing to return
    compute_ms: float = 0.0
    detail: str = ""
    expected_step: int = 0


class Job:
    __slots__ = ("req", "future")

    def __init__(self, req):
        self.req = req
        self.future: futures.Future = futures.Future()


class Worker(pb_grpc.StageServicer):
    def __init__(self, stage_name: str, stage, epoch: int = 1, next_addr: str | None = None,
                 queue_capacity: int = config.QUEUE_CAPACITY, delay_ms: float = 0.0,
                 idle_timeout_s: float = config.IDLE_TIMEOUT_S, activation_dtype: str = "float32"):
        if stage_name not in ("A", "B"):
            raise ValueError("stage must be A or B")
        if stage_name == "A" and not next_addr:
            raise ValueError("Worker A needs the address of Worker B (--next)")
        self.stage_name = stage_name
        self.stage = stage
        self.epoch = epoch
        self.delay_s = delay_ms / 1000
        self.idle_timeout_s = idle_timeout_s
        self.activation_dtype = activation_dtype
        self.queue: queue.Queue[Job | None] = queue.Queue(maxsize=queue_capacity)
        self.states: dict[str, RequestState] = {}
        self.lock = threading.Lock()   # guards states + stage caches (compute thread, janitor, Release)
        self.cache_bytes = 0           # snapshot, so Heartbeat never waits for the lock
        self.process = psutil.Process()
        self._stop = threading.Event()
        self.b_stub = None
        if stage_name == "A":
            self.b_channel = grpc.insecure_channel(next_addr, options=CHANNEL_OPTIONS)
            self.b_stub = pb_grpc.StageStub(self.b_channel)
        self.threads = [
            threading.Thread(target=self._compute_loop, name="compute", daemon=True),
            threading.Thread(target=self._janitor_loop, name="janitor", daemon=True),
        ]
        for t in self.threads:
            t.start()

    # ---- gRPC handlers ------------------------------------------------------------------------

    def Forward(self, req, context):
        if req.epoch < self.epoch:
            return self._reply(req, Outcome(pb.STALE_EPOCH, detail=f"epoch {req.epoch} < {self.epoch}"))
        job = Job(req)
        try:
            self.queue.put_nowait(job)
        except queue.Full:
            return self._reply(req, Outcome(pb.BUSY, detail="queue full"))
        try:
            outcome: Outcome = job.future.result(timeout=_remaining(context, config.PREFILL_DEADLINE_S))
        except futures.TimeoutError:
            # The job stays queued and will still run; a retry of this step is answered as a duplicate.
            return self._reply(req, Outcome(pb.BUSY, detail="timed out waiting in queue"))

        if self.stage_name == "B" or outcome.output is None:
            return self._reply(req, outcome)
        return self._forward_to_b(req, outcome, context)

    def Release(self, req, context):
        with self.lock:
            had_state = self.states.pop(req.request_id, None) is not None
            had_cache = self.stage.release(req.request_id)
            self.cache_bytes = self.stage.cache_bytes()
        return pb.ReleaseReply(released=had_state or had_cache)

    def Heartbeat(self, req, context):
        return pb.HeartbeatReply(
            stage=self.stage_name, epoch=self.epoch, active_requests=len(self.states),
            queue_depth=self.queue.qsize(), rss_bytes=self.process.memory_info().rss,
            cache_bytes=self.cache_bytes, pid=os.getpid(),
        )

    # ---- Worker A -> Worker B ---------------------------------------------------------------

    def _forward_to_b(self, req, outcome: Outcome, context):
        """Send A's hidden states to B and merge B's answer into the reply for the coordinator."""
        hidden: pb.Tensor = outcome.output
        b_req = pb.StageRequest(request_id=req.request_id, step=req.step, epoch=req.epoch,
                                kind=req.kind, hidden=hidden)
        timeout = _remaining(context, config.PREFILL_DEADLINE_S)
        try:
            b_reply = self.b_stub.Forward(b_req, timeout=timeout)
        except grpc.RpcError as e:
            # A has already stored this step's hidden states, so a retry of the step is re-sent to B
            # without recomputing (and B's own step rules make the resend safe).
            return self._reply(req, Outcome(pb.UNAVAILABLE, compute_ms=outcome.compute_ms,
                                            detail=f"worker B: {e.code().name}"))
        reply = pb.StageReply()
        reply.CopyFrom(b_reply)
        reply.epoch = self.epoch
        reply.bytes_a_to_b = len(hidden.data)
        reply.stage_a_ms = outcome.compute_ms
        if outcome.status == pb.DUPLICATE and b_reply.status == pb.OK:
            reply.status = pb.DUPLICATE
            reply.stage = "A"
        return reply

    # ---- compute thread -----------------------------------------------------------------------

    def _compute_loop(self):
        while not self._stop.is_set():
            job = self.queue.get()
            if job is None:
                return
            try:
                with self.lock:
                    outcome = self._process(job.req)
                    self.cache_bytes = self.stage.cache_bytes()
            except Exception as e:  # never let one bad request kill the worker
                log.exception("step failed")
                outcome = Outcome(pb.ERROR, detail=f"{type(e).__name__}: {e}")
            job.future.set_result(outcome)

    def _process(self, req) -> Outcome:
        """Epoch and step rules, then the actual layers. Runs on the compute thread under self.lock."""
        if req.epoch < self.epoch:
            return Outcome(pb.STALE_EPOCH, detail=f"epoch {req.epoch} < {self.epoch}")
        if req.epoch > self.epoch:
            log.info("adopting epoch %d (was %d)", req.epoch, self.epoch)
            self.epoch = req.epoch

        rid, step = req.request_id, req.step
        st = self.states.get(rid)
        if req.kind == pb.DECODE:
            if st is None or st.epoch < req.epoch:
                # No cache, or a cache from before the last recovery: the request must be replayed.
                return Outcome(pb.OUT_OF_ORDER, expected_step=0, detail="no valid cache, replay needed")
            if step != st.expected_step:
                return self._not_next(st, step)
        elif req.kind == pb.PREFILL:
            if step != 0:
                return Outcome(pb.ERROR, detail="PREFILL must be step 0")
            if st is not None and st.epoch == req.epoch:
                return self._not_next(st, step)
        elif req.kind != pb.REPLAY:
            return Outcome(pb.ERROR, detail=f"unknown kind {req.kind}")

        # A new step: compute it. PREFILL and REPLAY start the cache from empty.
        reset = req.kind != pb.DECODE
        start = time.perf_counter()
        if self.stage_name == "A":
            h = self.stage.forward(rid, list(req.token_ids), list(req.positions), reset=reset)
            data, shape, dtype = to_bytes(h, self.activation_dtype)
            output = pb.Tensor(data=data, shape=shape, dtype=dtype)
        else:
            t = req.hidden
            output = self.stage.forward(rid, from_bytes(t.data, list(t.shape), t.dtype), reset=reset)
        if self.delay_s:
            time.sleep(self.delay_s)  # simulate a slow stage (backpressure experiments)
        compute_ms = (time.perf_counter() - start) * 1000

        if reset or st is None:
            st = RequestState(epoch=req.epoch)
            self.states[rid] = st
        st.last_step, st.expected_step, st.last_output = step, step + 1, output
        st.touched = time.monotonic()
        return Outcome(pb.OK, output=output, compute_ms=compute_ms)

    @staticmethod
    def _not_next(st: RequestState, step: int) -> Outcome:
        st.touched = time.monotonic()
        if step == st.last_step:
            # Retry of the latest step: answer from what we stored, without touching the cache.
            return Outcome(pb.DUPLICATE, output=st.last_output, detail="repeat of latest step")
        if step < st.expected_step:
            return Outcome(pb.DUPLICATE, detail=f"step {step} already done (now at {st.expected_step})")
        return Outcome(pb.OUT_OF_ORDER, expected_step=st.expected_step,
                       detail=f"got step {step}, expected {st.expected_step}")

    def _reply(self, req, o: Outcome):
        reply = pb.StageReply(status=o.status, step=req.step, epoch=self.epoch,
                              expected_step=o.expected_step, detail=o.detail, stage=self.stage_name)
        if self.stage_name == "B":
            reply.stage_b_ms = o.compute_ms
            if o.output is not None:
                reply.next_token, reply.has_token = o.output, True
        else:
            reply.stage_a_ms = o.compute_ms
        return reply

    # ---- housekeeping -------------------------------------------------------------------------

    def _janitor_loop(self):
        while not self._stop.wait(min(5.0, self.idle_timeout_s / 2)):
            cutoff = time.monotonic() - self.idle_timeout_s
            with self.lock:
                for rid in [r for r, s in self.states.items() if s.touched < cutoff]:
                    log.info("dropping idle request %s", rid)
                    del self.states[rid]
                    self.stage.release(rid)
                self.cache_bytes = self.stage.cache_bytes()

    def close(self):
        self._stop.set()
        self.queue.put(None)
        if self.b_stub is not None:
            self.b_channel.close()


def _remaining(context, default: float, margin: float = 0.05) -> float:
    """Time left before the caller's deadline, minus a margin so we can still answer before it expires."""
    left = context.time_remaining() if context is not None else None
    return default if left is None else max(0.0, min(left, 3600.0) - margin)


def build_stage(stage_name: str, split: int, device: str | None = None):
    from src.stages import Stage1, Stage2
    return Stage1(split, device=device) if stage_name == "A" else Stage2(split, device=device)


def _describe(device: torch.device) -> str:
    if device.type == "cuda":
        # With CUDA_VISIBLE_DEVICES set by the launcher, cuda:0 is the physical GPU named there.
        physical = os.environ.get("CUDA_VISIBLE_DEVICES", str(device.index or 0))
        return f"{device} = physical GPU {physical} ({torch.cuda.get_device_name(device)})"
    return str(device)


def serve(args) -> None:
    torch.set_num_threads(args.threads)
    stage = build_stage(args.stage, args.split, args.device)
    worker = Worker(args.stage, stage, epoch=args.epoch, next_addr=args.next, queue_capacity=args.queue,
                    delay_ms=args.delay_ms, idle_timeout_s=args.idle_timeout,
                    activation_dtype=args.activation_dtype)
    # Enough handler threads that a full queue still leaves room for heartbeats and BUSY replies.
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.queue + 16), options=SERVER_OPTIONS)
    pb_grpc.add_StageServicer_to_server(worker, server)
    server.add_insecure_port(f"{args.host}:{args.port}")
    server.start()
    log.info("worker %s ready on %s:%d (epoch %d, pid %d, blocks %s, device %s)", args.stage, args.host,
             args.port, args.epoch, os.getpid(),
             f"0-{args.split - 1}" if args.stage == "A" else f"{args.split}-11", _describe(stage.device))

    def shutdown(*_):
        server.stop(grace=0.5)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    server.wait_for_termination()
    worker.close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["A", "B"], required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--next", help="host:port of Worker B (Worker A only)")
    p.add_argument("--epoch", type=int, default=1)
    p.add_argument("--split", type=int, default=config.SPLIT_LAYER)
    p.add_argument("--queue", type=int, default=config.QUEUE_CAPACITY)
    p.add_argument("--delay-ms", type=float, default=0.0, help="extra time per step (simulate a slow stage)")
    p.add_argument("--threads", type=int, default=config.TORCH_THREADS, help="PyTorch CPU threads")
    p.add_argument("--idle-timeout", type=float, default=config.IDLE_TIMEOUT_S)
    p.add_argument("--activation-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--device", default=config.DEVICE,
                   help="cpu, cuda or cuda:N (the launcher sets CUDA_VISIBLE_DEVICES, so cuda means its GPU)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [worker {args.stage}] %(message)s")
    serve(args)


if __name__ == "__main__":
    main()
