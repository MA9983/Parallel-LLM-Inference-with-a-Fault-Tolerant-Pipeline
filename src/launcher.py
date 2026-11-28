"""Start the whole pipeline on one machine: Worker A, Worker B and the coordinator.

The Supervisor class starts, kills and restarts worker processes; the coordinator uses it to restart a
crashed worker with a new epoch.

Run:  python -m src.launcher            (then: python -m src.client "The capital of France is")
Two GPUs (Worker A on GPU 0, Worker B on GPU 1):  python -m src.launcher --device cuda --gpus 0,1
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

import grpc

from src import config
from src.rpc import CHANNEL_OPTIONS, pb, pb_grpc

log = logging.getLogger("launcher")
LOG_DIR = config.PROJECT_ROOT / "logs"


@dataclass
class WorkerSpec:
    port: int
    delay_ms: float = 0.0
    gpu: str = "0"  # GPU index for this worker when device is cuda


class Supervisor:
    """Owns the two worker processes."""

    def __init__(self, host: str = "127.0.0.1", port_a: int = config.WORKER_A_PORT,
                 port_b: int = config.WORKER_B_PORT, split: int = config.SPLIT_LAYER,
                 queue: int = config.QUEUE_CAPACITY, threads: int = config.TORCH_THREADS,
                 delay_ms_a: float = 0.0, delay_ms_b: float = 0.0, activation_dtype: str = "float32",
                 idle_timeout: float = config.IDLE_TIMEOUT_S, log_dir=LOG_DIR,
                 device: str = config.DEVICE, gpus: tuple[str, str] = (config.GPU_A, config.GPU_B)):
        self.host = host
        self.specs = {"A": WorkerSpec(port_a, delay_ms_a, gpus[0]), "B": WorkerSpec(port_b, delay_ms_b, gpus[1])}
        self.device = device
        self.split, self.queue, self.threads = split, queue, threads
        self.activation_dtype, self.idle_timeout = activation_dtype, idle_timeout
        self.log_dir = log_dir
        self.procs: dict[str, subprocess.Popen] = {}

    def addr(self, stage: str) -> str:
        return f"{self.host}:{self.specs[stage].port}"

    def pid(self, stage: str) -> int:
        p = self.procs.get(stage)
        return p.pid if p is not None else 0

    def start(self, stage: str, epoch: int) -> None:
        spec = self.specs[stage]
        cmd = [sys.executable, "-m", "src.worker", "--stage", stage, "--host", self.host,
               "--port", str(spec.port), "--epoch", str(epoch), "--split", str(self.split),
               "--queue", str(self.queue), "--threads", str(self.threads),
               "--delay-ms", str(spec.delay_ms), "--activation-dtype", self.activation_dtype,
               "--idle-timeout", str(self.idle_timeout)]
        if stage == "A":
            cmd += ["--next", self.addr("B")]
        env = os.environ.copy()
        if self.device.startswith("cuda"):
            # Each worker sees only its own GPU, as "cuda:0". A restarted worker gets the same GPU back.
            env["CUDA_VISIBLE_DEVICES"] = spec.gpu
            cmd += ["--device", "cuda"]
        else:
            cmd += ["--device", self.device]
        self.log_dir.mkdir(exist_ok=True)
        logfile = open(self.log_dir / f"worker_{stage}_{spec.port}.log", "a")
        self.procs[stage] = subprocess.Popen(cmd, cwd=config.PROJECT_ROOT, stdout=logfile,
                                             stderr=subprocess.STDOUT, env=env)
        logfile.close()  # the child keeps its own handle
        where = f"GPU {spec.gpu}" if self.device.startswith("cuda") else self.device
        log.info("started worker %s (pid %d, epoch %d, %s)", stage, self.procs[stage].pid, epoch, where)

    def wait_ready(self, stage: str, epoch: int, timeout: float = config.WORKER_START_TIMEOUT_S) -> None:
        """Block until the worker answers a heartbeat with the expected epoch."""
        deadline = time.monotonic() + timeout
        with grpc.insecure_channel(self.addr(stage), options=CHANNEL_OPTIONS) as ch:
            stub = pb_grpc.StageStub(ch)
            while time.monotonic() < deadline:
                proc = self.procs.get(stage)
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f"worker {stage} exited with code {proc.returncode}; "
                                       f"see {self.log_dir}/worker_{stage}_{self.specs[stage].port}.log")
                try:
                    hb = stub.Heartbeat(pb.HeartbeatRequest(), timeout=1.0)
                    if hb.epoch >= epoch and (proc is None or hb.pid == proc.pid):
                        return
                except grpc.RpcError:
                    pass
                time.sleep(0.1)
        raise TimeoutError(f"worker {stage} not ready after {timeout:.0f}s")

    def start_all(self, epoch: int = 1) -> None:
        self.start("B", epoch)
        self.start("A", epoch)
        self.wait_ready("B", epoch)
        self.wait_ready("A", epoch)

    def kill(self, stage: str, sig: int = signal.SIGKILL) -> bool:
        p = self.procs.get(stage)
        if p is None or p.poll() is not None:
            return False
        os.kill(p.pid, sig)
        log.warning("sent signal %d to worker %s (pid %d)", sig, stage, p.pid)
        return True

    def restart(self, stage: str, epoch: int) -> None:
        """Make sure the old process is dead (crash-stop), then start a fresh one with the new epoch."""
        p = self.procs.get(stage)
        if p is not None and p.poll() is None:
            p.kill()
        if p is not None:
            p.wait()
        self.start(stage, epoch)
        self.wait_ready(stage, epoch)

    def stop_all(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=config.COORDINATOR_PORT, help="coordinator port")
    p.add_argument("--port-a", type=int, default=config.WORKER_A_PORT)
    p.add_argument("--port-b", type=int, default=config.WORKER_B_PORT)
    p.add_argument("--split", type=int, default=config.SPLIT_LAYER)
    p.add_argument("--queue", type=int, default=config.QUEUE_CAPACITY)
    p.add_argument("--threads", type=int, default=config.TORCH_THREADS)
    p.add_argument("--max-in-flight", type=int, default=config.MAX_IN_FLIGHT)
    p.add_argument("--delay-ms-a", type=float, default=0.0)
    p.add_argument("--delay-ms-b", type=float, default=0.0, help="slow down Worker B (backpressure tests)")
    p.add_argument("--activation-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--idle-timeout", type=float, default=config.IDLE_TIMEOUT_S)
    p.add_argument("--device", default=config.DEVICE, help="cpu or cuda (env PIPELINE_DEVICE)")
    p.add_argument("--gpus", default=f"{config.GPU_A},{config.GPU_B}",
                   help="GPU for Worker A,Worker B when --device cuda, e.g. 0,1 (env PIPELINE_GPUS)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    from src.coordinator import serve

    sup = Supervisor(args.host, args.port_a, args.port_b, args.split, args.queue, args.threads,
                     args.delay_ms_a, args.delay_ms_b, args.activation_dtype, args.idle_timeout,
                     device=args.device, gpus=tuple((args.gpus.split(",") * 2)[:2]))
    try:
        sup.start_all(epoch=1)
        asyncio.run(serve(f"{args.host}:{args.port}", sup.addr("A"), sup.addr("B"), supervisor=sup,
                          max_in_flight=args.max_in_flight))
    finally:
        sup.stop_all()


if __name__ == "__main__":
    main()
