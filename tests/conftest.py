"""Shared fixtures: the model, the saved reference outputs, and a running pipeline."""

import json
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

import grpc
import pytest

from src import config
from src.model_core import load_hf_model


@pytest.fixture(scope="session")
def hf_model():
    if not (config.MODEL_DIR / "config.json").exists():
        pytest.fail("Model missing: run scripts/download_model.py first")
    return load_hf_model()


@pytest.fixture(scope="session")
def references():
    if not config.REFERENCE_FILE.exists():
        pytest.fail("Reference outputs missing: run scripts/make_reference.py first")
    return json.loads(config.REFERENCE_FILE.read_text())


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
    """A running launcher (coordinator + Worker A + Worker B) on free ports."""

    proc: subprocess.Popen
    coord_addr: str
    a_addr: str
    b_addr: str
    log_path: str

    def channel(self, addr: str | None = None):
        from src.rpc import CHANNEL_OPTIONS
        return grpc.insecure_channel(addr or self.coord_addr, options=CHANNEL_OPTIONS)

    def coordinator(self):
        from src.rpc import pb_grpc
        return pb_grpc.CoordinatorStub(self.channel())

    def worker(self, stage: str):
        from src.rpc import pb_grpc
        return pb_grpc.StageStub(self.channel(self.a_addr if stage == "A" else self.b_addr))


def start_pipeline(tmp_path_factory, *extra_args: str) -> Pipeline:
    from src.rpc import pb, pb_grpc

    port, port_a, port_b = _free_ports(3)
    log_path = tmp_path_factory.mktemp("pipeline") / "launcher.log"
    cmd = [sys.executable, "-m", "src.launcher", "--port", str(port), "--port-a", str(port_a),
           "--port-b", str(port_b), *extra_args]
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=config.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
    p = Pipeline(proc, f"127.0.0.1:{port}", f"127.0.0.1:{port_a}", f"127.0.0.1:{port_b}", str(log_path))
    stub = pb_grpc.CoordinatorStub(p.channel())
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"launcher exited early; log:\n{open(log_path).read()[-3000:]}")
        try:
            stub.Status(pb.StatusRequest(), timeout=1)
            return p
        except grpc.RpcError:
            time.sleep(0.25)
    stop_pipeline(p)
    pytest.fail("pipeline did not start in time")


def stop_pipeline(p: Pipeline) -> None:
    if p.proc.poll() is None:
        p.proc.send_signal(signal.SIGINT)
        try:
            p.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.proc.kill()
            p.proc.wait()


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Default pipeline (split 6/6, default queues). One per test module."""
    p = start_pipeline(tmp_path_factory)
    yield p
    stop_pipeline(p)
