"""Coordinator: the control logic of the pipeline. It never touches model weights.

For every client request it runs the token loop  prefill (step 0) -> decode 1, 2, ...  by calling
Worker A, which forwards to Worker B. Each request is its own asyncio task, so while B computes a step
of one request, A can already compute a step of another (pipelining).

Rules:
  * Every token is delivered to the client exactly once: step s is yielded only after a reply carrying
    a token for step s, and the loop then moves on to s+1.
  * BUSY  -> exponential backoff, then retry the same step (safe: workers answer repeats from storage).
  * OUT_OF_ORDER from Worker A (its cache is valid but misses steps e..s-1) -> resend only those steps,
    using tokens the client already has, then retry step s. Nothing is delivered twice.
    OUT_OF_ORDER from Worker B after A has moved on -> replay: A no longer has the old activations,
    so the two caches can only be made consistent again by rebuilding both.
  * A step that fails (RPC error, A cannot reach B) -> heartbeat both workers right away. A worker that
    does not answer is declared failed. The heartbeat monitor also declares a worker failed after
    MISSED_HEARTBEATS_LIMIT misses in a row.
  * Recovery: pause new steps, restart the failed worker with epoch+1, resume. Requests then REPLAY
    prompt + generated tokens to rebuild the caches; the replay's token is the next undelivered one.
  * Admission control: at most max_in_flight requests; more get RESOURCE_EXHAUSTED.

Run on its own (workers started elsewhere, no automatic restart):
    python -m src.coordinator --a 127.0.0.1:50051 --b 127.0.0.1:50052
Normally started by:  python -m src.launcher
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import time
import uuid
from dataclasses import dataclass, field

import grpc
from transformers import GPT2TokenizerFast

from src import config
from src.rpc import CHANNEL_OPTIONS, SERVER_OPTIONS, pb, pb_grpc

log = logging.getLogger("coordinator")
STAGES = ("A", "B")


class StepFailed(Exception):
    pass


@dataclass
class RequestRun:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    epoch: int
    generated: list[int] = field(default_factory=list)


class Coordinator(pb_grpc.CoordinatorServicer):
    def __init__(self, a_addr: str, b_addr: str, supervisor=None, max_in_flight: int = config.MAX_IN_FLIGHT,
                 epoch: int = 1):
        self.addrs = {"A": a_addr, "B": b_addr}
        self.channels = {s: grpc.aio.insecure_channel(a, options=CHANNEL_OPTIONS) for s, a in self.addrs.items()}
        self.stubs = {s: pb_grpc.StageStub(c) for s, c in self.channels.items()}
        self.supervisor = supervisor
        self.max_in_flight = max_in_flight
        self.epoch = epoch
        self.in_flight = 0
        self.rejected = 0
        self.healthy = asyncio.Event()
        self.healthy.set()
        self.recovery_lock = asyncio.Lock()
        self.missed = {s: 0 for s in STAGES}
        self.recoveries: list[pb.RecoveryEvent] = []
        self.crash_plan: list[tuple[str, int]] = []   # (stage, step): kill that worker before sending step
        self.kill_times: dict[str, float] = {}
        self.tokenizer = GPT2TokenizerFast.from_pretrained(config.MODEL_DIR, local_files_only=True)
        self._monitor_task: asyncio.Task | None = None

    def start(self) -> None:
        self._monitor_task = asyncio.create_task(self._monitor())

    async def close(self) -> None:
        if self._monitor_task:
            self._monitor_task.cancel()
        for ch in self.channels.values():
            await ch.close()

    # ---- client API ---------------------------------------------------------------------------

    async def Generate(self, request, context):
        prompt_ids = list(request.prompt_ids) or self.tokenizer(request.prompt)["input_ids"]
        max_new = request.max_new_tokens or config.MAX_NEW_TOKENS
        if not prompt_ids or len(prompt_ids) + max_new > config.MAX_POSITIONS:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                                f"prompt length + max_new_tokens must be 1..{config.MAX_POSITIONS}")
        if self.in_flight >= self.max_in_flight:
            self.rejected += 1
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "server busy, try again later")

        self.in_flight += 1
        rq = RequestRun(uuid.uuid4().hex[:12], prompt_ids, max_new, self.epoch)
        log.info("request %s: %d prompt tokens, %d new", rq.request_id, len(prompt_ids), max_new)
        t_prev = time.perf_counter()
        try:
            for step in range(max_new):
                reply, retries, replayed = await self._run_step(rq, step)
                rq.generated.append(reply.next_token)
                now = time.perf_counter()
                yield pb.TokenEvent(
                    request_id=rq.request_id, step=step, token_id=reply.next_token,
                    text=self.tokenizer.decode([reply.next_token]), epoch=rq.epoch,
                    latency_ms=(now - t_prev) * 1000, bytes_a_to_b=reply.bytes_a_to_b,
                    stage_a_ms=reply.stage_a_ms, stage_b_ms=reply.stage_b_ms, retries=retries,
                    recovered=replayed,
                )
                t_prev = now
        except StepFailed as e:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
        finally:
            self.in_flight -= 1
            await self._release(rq.request_id)

    async def InjectCrash(self, request, context):
        if self.supervisor is None:
            return pb.CrashReply(scheduled=False, detail="no supervisor: workers were started elsewhere")
        if request.stage not in STAGES:
            return pb.CrashReply(scheduled=False, detail="stage must be A or B")
        if request.at_step < 0:
            self._kill(request.stage)
            return pb.CrashReply(scheduled=True, detail="killed now")
        self.crash_plan.append((request.stage, request.at_step))
        return pb.CrashReply(scheduled=True, detail=f"will kill {request.stage} before step {request.at_step}")

    async def Status(self, request, context):
        sup = self.supervisor
        return pb.StatusReply(epoch=self.epoch, in_flight=self.in_flight, rejected=self.rejected,
                              pid_a=sup.pid("A") if sup else 0, pid_b=sup.pid("B") if sup else 0,
                              recoveries=self.recoveries)

    # ---- one step of one request --------------------------------------------------------------

    def _build(self, rq: RequestRun, step: int, kind: int, epoch: int) -> pb.StageRequest:
        if kind == pb.DECODE:
            # Decode step s feeds the token produced by step s-1, at position prompt_len + s - 1.
            tokens = [rq.generated[step - 1]]
            positions = [len(rq.prompt_ids) + step - 1]
        else:  # PREFILL or REPLAY: the whole sequence so far, from position 0
            tokens = rq.prompt_ids + rq.generated
            positions = list(range(len(tokens)))
        return pb.StageRequest(request_id=rq.request_id, step=step, epoch=epoch, kind=kind,
                               token_ids=tokens, positions=positions)

    async def _run_step(self, rq: RequestRun, step: int) -> tuple[pb.StageReply, int, bool]:
        """Get the token for `step`, retrying and replaying as needed. Returns (reply, retries, replayed)."""
        self._maybe_inject_crash(step)
        give_up = time.monotonic() + config.STEP_GIVE_UP_S
        backoff = config.BACKOFF_START_S
        retries, replay = 0, False
        resend: int | None = None   # while filling a gap at Worker A: the next missing step to resend

        async def back_off():
            nonlocal backoff
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, config.BACKOFF_MAX_S)

        while True:
            if time.monotonic() > give_up:
                raise StepFailed(f"step {step} of {rq.request_id} failed for {config.STEP_GIVE_UP_S:.0f}s")
            await self._wait_healthy(give_up)
            epoch = self.epoch
            if epoch != rq.epoch:
                replay = True        # a worker restarted since our last step: caches must be rebuilt
                rq.epoch = epoch
            if replay:
                resend = None        # a replay rebuilds everything, so there is no gap left to fill
            if resend is not None:
                cur, kind = resend, pb.DECODE
            else:
                cur, kind = step, pb.PREFILL if step == 0 else (pb.REPLAY if replay else pb.DECODE)
            req = self._build(rq, cur, kind, epoch)
            deadline = config.DECODE_DEADLINE_S if kind == pb.DECODE else config.PREFILL_DEADLINE_S
            try:
                reply = await self.stubs["A"].Forward(req, timeout=deadline)
            except grpc.aio.AioRpcError as e:
                retries += 1
                log.warning("%s step %d: A call failed (%s)", rq.request_id, step, e.code().name)
                await self._check_health(epoch)
                await back_off()
                continue

            if cur != step and reply.status in (pb.OK, pb.DUPLICATE):
                # A missing step was resent. Its token was delivered long ago, so it is only checked,
                # never yielded again. DUPLICATE means a worker already had this step.
                retries += 1
                if reply.has_token and reply.step == cur and reply.next_token != rq.generated[cur]:
                    log.warning("%s: resent step %d gave a different token -> replay", rq.request_id, cur)
                    replay = True
                else:
                    resend = cur + 1 if cur + 1 < step else None
                continue
            if cur == step and reply.has_token and reply.step == step and reply.status in (pb.OK, pb.DUPLICATE):
                return reply, retries, replay and step > 0

            retries += 1
            if reply.status == pb.BUSY:
                await back_off()
            elif reply.status == pb.UNAVAILABLE:
                log.warning("%s step %d: %s", rq.request_id, step, reply.detail)
                await self._check_health(epoch)
                await back_off()
            elif reply.status == pb.STALE_EPOCH:
                if reply.epoch > self.epoch:
                    log.warning("worker is at epoch %d, ahead of us (%d): adopting it", reply.epoch, self.epoch)
                    self.epoch = reply.epoch
                replay = True
            elif reply.status == pb.OUT_OF_ORDER and reply.stage == "A" and 0 < reply.expected_step < step:
                # Worker A's cache is fine but misses steps expected_step..step-1: resend only those.
                log.info("%s step %d: %s -> resending steps %d..%d", rq.request_id, step, reply.detail,
                         reply.expected_step, step - 1)
                resend = reply.expected_step
            elif reply.status in (pb.OUT_OF_ORDER, pb.DUPLICATE):
                # The worker has no usable cache for this request (restarted, or cache from an old epoch).
                log.info("%s step %d: %s -> replay", rq.request_id, step, reply.detail)
                replay = True
            else:
                raise StepFailed(f"worker error at step {step}: {reply.detail}")

    async def _wait_healthy(self, give_up: float) -> None:
        if self.healthy.is_set():
            return
        try:
            await asyncio.wait_for(self.healthy.wait(), timeout=max(0.0, give_up - time.monotonic()))
        except asyncio.TimeoutError:
            raise StepFailed("pipeline did not recover in time") from None

    async def _release(self, request_id: str) -> None:
        req = pb.ReleaseRequest(request_id=request_id, epoch=self.epoch)
        await asyncio.gather(*(self.stubs[s].Release(req, timeout=1.0) for s in STAGES),
                             return_exceptions=True)

    # ---- failure detection and recovery -------------------------------------------------------

    async def _heartbeat(self, stage: str, wait_for_ready: bool = False) -> bool:
        """One heartbeat. wait_for_ready=True lets the call wait (up to the timeout) for our channel to
        reconnect, instead of failing at once while the channel is still backing off from an old error."""
        try:
            await self.stubs[stage].Heartbeat(pb.HeartbeatRequest(), timeout=config.HEARTBEAT_TIMEOUT_S,
                                              wait_for_ready=wait_for_ready)
            return True
        except grpc.aio.AioRpcError:
            return False

    async def _monitor(self) -> None:
        while True:
            await asyncio.sleep(config.HEARTBEAT_INTERVAL_S)
            if not self.healthy.is_set():
                continue
            epoch = self.epoch
            alive = await asyncio.gather(*(self._heartbeat(s) for s in STAGES))
            for stage, ok in zip(STAGES, alive):
                self.missed[stage] = 0 if ok else self.missed[stage] + 1
                if self.missed[stage] >= config.MISSED_HEARTBEATS_LIMIT:
                    await self._recover(stage, f"{self.missed[stage]} missed heartbeats", epoch)

    async def _check_health(self, observed_epoch: int) -> None:
        """After a failed step: is a worker dead, or was it only slow? Two heartbeat rounds decide.

        The heartbeats wait for the channel to be ready: right after a restart our channel to the new
        worker may still be in reconnect backoff, and a fail-fast heartbeat would then declare a healthy
        worker dead and restart it again. A dead worker still fails, because nothing answers in time.
        """
        for attempt in range(2):
            alive = await asyncio.gather(*(self._heartbeat(s, wait_for_ready=True) for s in STAGES))
            if all(alive):
                return
            if attempt == 0:
                await asyncio.sleep(0.1)
        for stage, ok in zip(STAGES, alive):
            if not ok:
                await self._recover(stage, "failed step and no heartbeat", observed_epoch)

    async def _recover(self, stage: str, reason: str, observed_epoch: int) -> None:
        async with self.recovery_lock:
            if self.epoch > observed_epoch:
                return  # another task already recovered from this failure
            self.healthy.clear()
            old, new = self.epoch, self.epoch + 1
            detected_at = time.time()
            log.warning("worker %s FAILED (%s); restarting with epoch %d", stage, reason, new)
            t0 = time.perf_counter()
            try:
                if self.supervisor is not None:
                    await asyncio.to_thread(self.supervisor.restart, stage, new)
                else:
                    await self._wait_for_external_restart(stage)
            except Exception:
                log.exception("restart of worker %s failed", stage)
            # The supervisor checked the new worker over its own connection. Ours saw the old process die
            # and may still be waiting to reconnect, so wait until it is ready before steps resume.
            try:
                await asyncio.wait_for(self.channels[stage].channel_ready(), timeout=config.DECODE_DEADLINE_S)
            except asyncio.TimeoutError:
                log.warning("channel to worker %s not ready after restart", stage)
            restart_ms = (time.perf_counter() - t0) * 1000
            self.epoch = new
            self.missed = {s: 0 for s in STAGES}
            self.recoveries.append(pb.RecoveryEvent(
                stage=stage, reason=reason, old_epoch=old, new_epoch=new, detected_at=detected_at,
                killed_at=self.kill_times.pop(stage, 0.0), restart_ms=restart_ms))
            log.warning("worker %s back after %.0f ms; epoch %d -> %d, unfinished requests will replay",
                        stage, restart_ms, old, new)
            self.healthy.set()

    async def _wait_for_external_restart(self, stage: str) -> None:
        deadline = time.monotonic() + config.WORKER_START_TIMEOUT_S
        while time.monotonic() < deadline:
            if await self._heartbeat(stage):
                return
            await asyncio.sleep(0.25)
        raise TimeoutError(f"worker {stage} did not come back")

    # ---- fault injection ----------------------------------------------------------------------

    def _maybe_inject_crash(self, step: int) -> None:
        for item in list(self.crash_plan):
            if item[1] == step:
                self.crash_plan.remove(item)
                self._kill(item[0])

    def _kill(self, stage: str) -> None:
        if self.supervisor.kill(stage):
            self.kill_times[stage] = time.time()


async def serve(bind: str, a_addr: str, b_addr: str, supervisor=None,
                max_in_flight: int = config.MAX_IN_FLIGHT) -> None:
    server = grpc.aio.server(options=SERVER_OPTIONS)
    coord = Coordinator(a_addr, b_addr, supervisor=supervisor, max_in_flight=max_in_flight)
    pb_grpc.add_CoordinatorServicer_to_server(coord, server)
    server.add_insecure_port(bind)
    await server.start()
    coord.start()
    log.info("coordinator ready on %s (A=%s, B=%s)", bind, a_addr, b_addr)

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    log.info("shutting down")
    await server.stop(grace=1.0)
    await coord.close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bind", default=f"127.0.0.1:{config.COORDINATOR_PORT}")
    p.add_argument("--a", default=f"127.0.0.1:{config.WORKER_A_PORT}", help="Worker A address")
    p.add_argument("--b", default=f"127.0.0.1:{config.WORKER_B_PORT}", help="Worker B address")
    p.add_argument("--max-in-flight", type=int, default=config.MAX_IN_FLIGHT)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    asyncio.run(serve(args.bind, args.a, args.b, max_in_flight=args.max_in_flight))


if __name__ == "__main__":
    main()
