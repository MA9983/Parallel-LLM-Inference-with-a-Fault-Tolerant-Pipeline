"""Graph and tables for the Kaggle GPU run: CPU vs one GPU vs two GPUs on the same machine.

    python -m bench.plot_gpu

Reads bench/results_kaggle/gpu_results/{cpu,one_gpu,two_gpus}/results/*.csv (made on Kaggle by
scripts/kaggle_gpu_run.py) and nvidia_smi_two_gpus.csv. Writes bench/figures/gpu_comparison.png and
bench/results_kaggle/summary_gpu.md.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bench.plot import FIG_DIR, INK, INK_2, SERIES, p95, plt, save, table
from src import config

KAGGLE = config.PROJECT_ROOT / "bench" / "results_kaggle" / "gpu_results"
SETUPS = [("cpu", "CPU only"), ("one_gpu", "one GPU (shared)"), ("two_gpus", "two GPUs (A on 0, B on 1)")]
CONFIGS = [("single_process", "single process"), ("split_inprocess", "split, one process"),
           ("pipeline_local", "pipeline")]


def e1_summary() -> pd.DataFrame:
    rows = []
    for setup, label in SETUPS:
        req = pd.read_csv(KAGGLE / setup / "results" / "e1_requests.csv")
        tok = pd.read_csv(KAGGLE / setup / "results" / "e1_tokens.csv")
        dec = tok[tok.step > 0]
        for cfg, cfg_label in CONFIGS:
            r, d = req[req.config == cfg], dec[dec.config == cfg]
            rows.append({"setup": label, "config": cfg_label, "TTFT mean (ms)": r.ttft_ms.mean(),
                         "per-token mean (ms)": d.latency_ms.mean(), "per-token p95 (ms)": p95(d.latency_ms),
                         "correct": f"{int(r.correct.sum())}/{len(r)}"})
    return pd.DataFrame(rows)


def e2_summary() -> pd.DataFrame:
    rows = []
    for setup, label in SETUPS:
        runs = pd.read_csv(KAGGLE / setup / "results" / "e2_runs.csv")
        tok = pd.read_csv(KAGGLE / setup / "results" / "e2_tokens.csv")
        dec = tok[tok.step > 0].copy()
        dec["clients"] = dec.config.str[1:].astype(int)
        for n, g in runs.groupby("concurrency"):
            d = dec[dec.clients == n]
            rows.append({"setup": label, "clients": n, "throughput mean (tok/s)": g.throughput_tok_s.mean(),
                         "per-token mean (ms)": d.latency_ms.mean(), "stage A mean (ms)": d.stage_a_ms.mean(),
                         "stage B mean (ms)": d.stage_b_ms.mean(),
                         "all correct": f"{int(g.all_correct.sum())}/{len(g)}"})
    return pd.DataFrame(rows)


def gpu_usage() -> pd.DataFrame:
    smi = pd.read_csv(KAGGLE / "nvidia_smi_two_gpus.csv", skipinitialspace=True)
    smi.columns = ["timestamp", "gpu", "util", "mem"]
    smi["util"] = smi.util.str.split().str[0].astype(float)
    smi["mem"] = smi.mem.str.split().str[0].astype(float)
    rows = []
    for gpu, g in smi.groupby("gpu"):
        busy = g[g.util > 0]
        rows.append({"GPU": int(gpu), "worker": "A" if gpu == 0 else "B", "samples (1/s)": len(g),
                     "busy samples": len(busy), "mean util when busy (%)": busy.util.mean(),
                     "max util (%)": g.util.max(), "max memory (MiB)": g.mem.max()})
    return pd.DataFrame(rows)


def figure(e1: pd.DataFrame, e2: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    shown = [c for c in CONFIGS if c[0] != "split_inprocess"]   # same maths as single process
    x = np.arange(len(shown))
    w = 0.26
    for i, (_, label) in enumerate(SETUPS):
        vals = [e1[(e1.setup == label) & (e1.config == c)]["per-token mean (ms)"].iloc[0] for _, c in shown]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=SERIES[i], edgecolor="white", linewidth=2,
                      label=label)
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(x, [c for _, c in shown])
    ax.set_ylabel("ms per token")
    ax.set_title("E1: per-token latency, one request")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, e1["per-token mean (ms)"].max() * 1.15)

    ax = axes[1]
    for i, (_, label) in enumerate(SETUPS):
        s = e2[e2.setup == label]
        ax.plot(s.clients, s["throughput mean (tok/s)"], marker="o", color=SERIES[i], label=label)
        best = s.loc[s["throughput mean (tok/s)"].idxmax()]
        last = s.iloc[-1]
        ax.annotate(f"{last['throughput mean (tok/s)']:.0f}", (last.clients, last["throughput mean (tok/s)"]),
                    xytext=(7, {0: 0, 1: 7, 2: -8}[i]), textcoords="offset points", va="center", fontsize=8,
                    color=INK_2)
        if best.clients != last.clients:
            ax.annotate(f"{best['throughput mean (tok/s)']:.0f}", (best.clients, best["throughput mean (tok/s)"]),
                        xytext=(0, 7 if i == 2 else -13), textcoords="offset points", ha="center", fontsize=8,
                        color=INK_2)
    ax.set_xscale("log", base=2)
    clients = sorted(e2.clients.unique())
    ax.set_xticks(clients, [str(c) for c in clients])
    ax.minorticks_off()
    ax.set_xlabel("concurrent clients")
    ax.set_ylabel("tokens / s")
    ax.set_title("E2: throughput, all clients together")
    ax.set_ylim(0, e2["throughput mean (tok/s)"].max() * 1.2)
    ax.set_xlim(clients[0] / 1.3, clients[-1] * 1.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), labelcolor=INK)
    save(fig, "gpu_comparison")


def main() -> None:
    e1, e2, usage = e1_summary(), e2_summary(), gpu_usage()
    refs = json.loads((KAGGLE / "reference_cpu_vs_gpu.json").read_text())
    figure(e1, e2)
    out = ["# Kaggle GPU run (2x Tesla T4, 4 vCPUs)", "",
           "Generated by `python -m bench.plot_gpu` from the CSV files in gpu_results/.", "",
           f"CPU vs GPU reference outputs: {refs['identical']}/{refs['prompts']} prompts identical.", "",
           "## E1: one request at a time", "", table(e1), "",
           "## E2: concurrency", "", table(e2), "",
           "## GPU usage during the two-GPU benchmarks (nvidia-smi, once a second)", "", table(usage), ""]
    path = KAGGLE.parent / "summary_gpu.md"
    path.write_text("\n".join(out))
    print(f"  {path.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
