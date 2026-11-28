"""Run the project on a Kaggle "GPU T4 x2" machine: Worker A on GPU 0, Worker B on GPU 1.

scripts/kaggle_push.py uploads the project and starts this script on Kaggle. It can also be run by hand in
any machine with two GPUs:  python scripts/kaggle_gpu_run.py [--quick] [--out DIR]

Steps (each one is logged; a failing step is recorded and the next one still runs):
  1. environment: GPUs, CPU cores, RAM, library versions
  2. install the Python packages (Kaggle's own CUDA build of PyTorch is kept)
  3. download GPT-2 small
  4. expected outputs: regenerate data/reference_outputs.json on the GPU and compare with the CPU version
  5. the full test suite with two GPUs
  6. every benchmark with two GPUs (bench.run_all), graphs included
  7. E1 + E2 with both workers sharing GPU 0
  8. E1 + E2 on this machine's CPU only, for a same-machine comparison

Everything ends up in --out (default /kaggle/working/gpu_results) and in gpu_results.tar.gz next to it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

# The pinned versions from requirements.txt that the pipeline needs; numpy, pandas and matplotlib come
# with Kaggle and torch is Kaggle's CUDA build.
PACKAGES = ["grpcio==1.84.1", "grpcio-tools==1.84.1", "protobuf==7.36.2", "transformers==5.20.2",
            "tokenizers==0.23.3", "huggingface_hub==2.3.0", "safetensors==0.8.0", "pytest==9.1.1",
            "psutil==7.2.2"]
FALLBACK = ["grpcio", "grpcio-tools", "protobuf", "transformers", "pytest", "psutil"]


class Runner:
    def __init__(self, out: Path):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.steps: list[dict] = []

    def sh(self, name: str, cmd: list[str], env: dict | None = None, timeout: float | None = None) -> bool:
        """Run a command, streaming its output to stdout and to <out>/<name>.log. Returns True on success."""
        print(f"\n===== {name}: {' '.join(cmd)}", flush=True)
        t0 = time.monotonic()
        full_env = {**os.environ, **(env or {})}
        with open(self.out / f"{name}.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=full_env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = -9
        secs = time.monotonic() - t0
        self.steps.append({"step": name, "ok": code == 0, "exit_code": code, "seconds": round(secs, 1)})
        print(f"===== {name}: exit {code} after {secs:.0f} s", flush=True)
        self.save_status()
        return code == 0

    def save_status(self) -> None:
        (self.out / "steps.json").write_text(json.dumps(self.steps, indent=1) + "\n")

    def keep(self, label: str) -> None:
        """Copy the benchmark CSVs, graphs and logs of the last run into <out>/<label>/."""
        dest = self.out / label
        for sub in ["bench/results", "bench/figures", "logs"]:
            src = ROOT / sub
            if src.exists():
                shutil.copytree(src, dest / Path(sub).name, dirs_exist_ok=True)
        for sub in ["bench/results", "bench/figures", "logs"]:
            shutil.rmtree(ROOT / sub, ignore_errors=True)


def compare_references(cpu_file: Path, gpu_file: Path) -> dict:
    cpu, gpu = json.loads(cpu_file.read_text()), json.loads(gpu_file.read_text())
    rows = []
    for c, g in zip(cpu, gpu):
        a, b = c["output_ids"], g["output_ids"]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        rows.append({"prompt": c["prompt"], "identical": a == b, "first_different_step": first})
    return {"prompts": len(rows), "identical": sum(r["identical"] for r in rows), "rows": rows}


def environment(out: Path) -> None:
    lines = [f"python {sys.version.split()[0]}", f"cpu cores {os.cpu_count()}"]
    try:
        mem = [ln for ln in open("/proc/meminfo") if ln.startswith("MemTotal")][0].split()
        lines.append(f"ram {int(mem[1]) / 2**20:.1f} GB")
    except OSError:
        pass
    try:
        lines.append(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                                     "--format=csv"], capture_output=True, text=True).stdout)
    except FileNotFoundError:
        lines.append("nvidia-smi not found")
    try:
        lines.append(subprocess.run(["lscpu"], capture_output=True, text=True).stdout)
    except FileNotFoundError:
        pass
    (out / "environment.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short benchmarks and a few tests (smoke run)")
    ap.add_argument("--tests-only", action="store_true", help="steps 1-5 only: no benchmarks")
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/gpu_results"))
    args = ap.parse_args(argv)
    r = Runner(args.out)
    t0 = time.monotonic()

    environment(r.out)
    if not r.sh("install", [PY, "-m", "pip", "install", "-q", *PACKAGES]):
        r.sh("install_fallback", [PY, "-m", "pip", "install", "-q", *FALLBACK])
    r.sh("versions", [PY, "-c", "import torch, transformers, grpc; print('torch', torch.__version__, "
                      "'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count()); "
                      "print('transformers', transformers.__version__, 'grpcio', grpc.__version__)"])
    if not r.sh("download_model", [PY, "scripts/download_model.py"]):
        sys.exit("cannot continue without the model")

    two_gpus = {"PIPELINE_DEVICE": "cuda", "PIPELINE_GPUS": "0,1"}
    one_gpu = {"PIPELINE_DEVICE": "cuda", "PIPELINE_GPUS": "0,0"}
    cpu = {"PIPELINE_DEVICE": "cpu"}

    # Expected outputs: GPU float32 rounds differently from the CPU, so the GPU runs are checked against
    # outputs made by the single-process model on the GPU. How far CPU and GPU agree is saved too.
    ref = ROOT / "data" / "reference_outputs.json"
    cpu_ref, gpu_ref = ref.with_name("reference_outputs_cpu.json"), ref.with_name("reference_outputs_gpu.json")
    shutil.copy(ref, cpu_ref)
    r.sh("make_reference_gpu", [PY, "scripts/make_reference.py"], env=two_gpus)
    shutil.copy(ref, gpu_ref)
    cmp = compare_references(cpu_ref, gpu_ref)
    (r.out / "reference_cpu_vs_gpu.json").write_text(json.dumps(cmp, indent=1) + "\n")
    shutil.copy(cpu_ref, r.out / cpu_ref.name)
    shutil.copy(gpu_ref, r.out / gpu_ref.name)
    print(f"CPU vs GPU reference outputs: {cmp['identical']}/{cmp['prompts']} prompts identical", flush=True)

    quick = ["--quick"] if args.quick else []
    tests = (["tests/test_reference.py", "tests/test_stages.py", "tests/test_pipeline.py", "tests/test_crash.py"]
             if args.quick else ["tests"])
    r.sh("pytest_two_gpus", [PY, "-m", "pytest", "-q", "-rfE", "--junitxml", str(r.out / "pytest_two_gpus.xml"),
                             *tests], env=two_gpus)
    r.keep("pytest_two_gpus")
    if args.tests_only:
        finish(r, t0)
        return

    # nvidia-smi once a second while the two-GPU benchmarks run: shows both GPUs busy, one per worker.
    with open(r.out / "nvidia_smi_two_gpus.csv", "w") as smi_log:
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                "--format=csv", "-l", "1"], stdout=smi_log, stderr=subprocess.DEVNULL)
        r.sh("bench_two_gpus", [PY, "-m", "bench.run_all", *quick], env=two_gpus)
        smi.terminate()
        smi.wait()
    r.keep("two_gpus")

    reps = ["--repeats", "1" if args.quick else "5"]
    levels = ["--levels", "1", "4"] if args.quick else []
    r.sh("bench_one_gpu_e1", [PY, "-m", "bench.e1_baseline", *reps], env=one_gpu)
    r.sh("bench_one_gpu_e2", [PY, "-m", "bench.e2_concurrency", *reps, *levels], env=one_gpu)
    r.sh("plot_one_gpu", [PY, "-m", "bench.plot"], env=one_gpu)
    r.keep("one_gpu")

    # The CPU runs are checked against the CPU expected outputs.
    shutil.copy(cpu_ref, ref)
    r.sh("bench_cpu_e1", [PY, "-m", "bench.e1_baseline", *reps], env=cpu)
    r.sh("bench_cpu_e2", [PY, "-m", "bench.e2_concurrency", *reps, *levels], env=cpu)
    r.sh("plot_cpu", [PY, "-m", "bench.plot"], env=cpu)
    r.keep("cpu")
    shutil.copy(gpu_ref, ref)
    finish(r, t0)


def finish(r: Runner, t0: float) -> None:
    r.steps.append({"step": "total", "ok": all(s["ok"] for s in r.steps),
                    "seconds": round(time.monotonic() - t0, 1)})
    r.save_status()
    with tarfile.open(r.out.parent / f"{r.out.name}.tar.gz", "w:gz") as tar:
        tar.add(r.out, arcname=r.out.name)
    print(f"\nAll steps done in {(time.monotonic() - t0) / 60:.1f} min; results in {r.out}", flush=True)
    for s in r.steps:
        print(f"  {'ok  ' if s['ok'] else 'FAIL'} {s['step']} ({s['seconds']} s)")


if __name__ == "__main__":
    main()
