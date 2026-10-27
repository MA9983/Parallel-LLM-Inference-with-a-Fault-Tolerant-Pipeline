"""Make every graph and table of the report from the raw CSV files in bench/results/.

    python -m bench.plot

Writes bench/figures/*.png and bench/results/summary.md (mean and p95 of every measurement). An
experiment whose CSV files are missing is skipped.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bench.harness import RESULTS_DIR
from src import config

FIG_DIR = config.PROJECT_ROOT / "bench" / "figures"

# Categorical slots in fixed order (validated: adjacent CVD dE >= 9.1 on white). Text stays in ink colours;
# aqua and yellow are below 3:1 contrast, so every chart is direct-labelled and mirrored by a table.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})


def p95(x) -> float:
    return float(np.percentile(x, 95)) if len(x) else float("nan")


def load(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  bench/figures/{name}.png")


def table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, float) and not v.is_integer() else
                 str(int(v)) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---- E1 --------------------------------------------------------------------------------------------

def e1(out: list[str]) -> None:
    req, tok = load("e1_requests"), load("e1_tokens")
    if req is None:
        return
    for extra in RESULTS_DIR.glob("e1_*_requests.csv"):          # e.g. a two-machine run (--external)
        req = pd.concat([req, pd.read_csv(extra)])
        tok = pd.concat([tok, pd.read_csv(str(extra).replace("_requests", "_tokens"))])
    order = [c for c in ["single_process", "split_inprocess", "pipeline_local", "two_machines"]
             if c in set(req.config)] + sorted(set(req.config) - {"single_process", "split_inprocess",
                                                                    "pipeline_local", "two_machines"})
    dec = tok[tok.step > 0]
    rows = []
    for c in order:
        r, d = req[req.config == c], dec[dec.config == c]
        rows.append({"config": c, "TTFT mean (ms)": r.ttft_ms.mean(), "TTFT p95 (ms)": p95(r.ttft_ms),
                     "per-token mean (ms)": d.latency_ms.mean(), "per-token p95 (ms)": p95(d.latency_ms),
                     "requests": len(r), "correct": f"{int(r.correct.sum())}/{len(r)}"})
    s = pd.DataFrame(rows)
    out += ["## E1: baseline vs pipeline (one request at a time)", "", table(s), ""]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(order))
    for ax, (col, title) in zip(axes, [("TTFT", "Time to first token"), ("per-token", "Per-token latency (decode)")]):
        bars = ax.bar(x, s[f"{col} mean (ms)"], width=0.55, color=SERIES[0], edgecolor="white", linewidth=2)
        ax.scatter(x, s[f"{col} p95 (ms)"], marker="_", s=400, color=INK, linewidths=2, zorder=3, label="p95")
        for b in bars:   # value inside the bar, so it never collides with the p95 tick above
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, -12),
                        textcoords="offset points", ha="center", fontsize=8, color="white")
        ax.set_ylim(0, s[f"{col} p95 (ms)"].max() * 1.15)
        ax.set_xticks(x, [c.replace("_", "\n") for c in order])
        ax.set_ylabel("ms")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), axes[0].collections[0]],
               labels=["mean", "p95"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, "e1_latency")


# ---- E2 --------------------------------------------------------------------------------------------

def e2(out: list[str]) -> None:
    runs, tok = load("e2_runs"), load("e2_tokens")
    if runs is None:
        return
    dec = tok[tok.step > 0].copy()
    dec["concurrency"] = dec.config.str[1:].astype(int)
    rows = []
    for n, g in runs.groupby("concurrency"):
        d = dec[dec.concurrency == n]
        rows.append({"clients": n, "throughput mean (tok/s)": g.throughput_tok_s.mean(),
                     "throughput p95 (tok/s)": p95(g.throughput_tok_s),
                     "per-token mean (ms)": d.latency_ms.mean(), "per-token p95 (ms)": p95(d.latency_ms),
                     "stage A mean (ms)": d.stage_a_ms.mean(), "stage B mean (ms)": d.stage_b_ms.mean(),
                     "runs": len(g), "all correct": f"{int(g.all_correct.sum())}/{len(g)}"})
    s = pd.DataFrame(rows)
    out += ["## E2: concurrency scaling", "", table(s), ""]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axes[0]
    ax.plot(s.clients, s["throughput mean (tok/s)"], marker="o", color=SERIES[0])
    for xv, yv in zip(s.clients, s["throughput mean (tok/s)"]):
        ax.annotate(f"{yv:.1f}", (xv, yv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                    color=INK_2)
    ax.set_title("Throughput (all clients together)")
    ax.set_ylabel("tokens / s")
    ax.set_ylim(0, s["throughput mean (tok/s)"].max() * 1.25)
    ax = axes[1]
    ax.plot(s.clients, s["per-token mean (ms)"], marker="o", color=SERIES[0], label="mean")
    ax.plot(s.clients, s["per-token p95 (ms)"], marker="o", color=SERIES[1], label="p95")
    for col in ("per-token mean (ms)", "per-token p95 (ms)"):
        ax.annotate(f"{s[col].iloc[-1]:.0f}", (s.clients.iloc[-1], s[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK_2)
    ax.set_title("Per-token latency seen by each client")
    ax.set_ylabel("ms")
    ax.legend(loc="upper left")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(s.clients, [str(c) for c in s.clients])
        ax.minorticks_off()
        ax.set_xlabel("concurrent clients")
    save(fig, "e2_scaling")


# ---- E4 --------------------------------------------------------------------------------------------

def e4(out: list[str]) -> None:
    tok, req = load("e4_tokens"), load("e4_requests")
    if tok is None:
        return
    tok = tok.copy()
    tok["dtype"] = tok.config.str.split("_").str[0]
    rows = []
    for (dtype, n), g in tok.groupby(["dtype", "prompt_len"]):
        pre, dec = g[g.step == 0], g[g.step > 0]
        r = req[req.config == f"{dtype}_L{n}"]
        rows.append({"activations": dtype, "prompt tokens": n, "prefill bytes": int(pre.bytes_a_to_b.mean()),
                     "decode bytes / step": int(dec.bytes_a_to_b.mean()),
                     "prefill latency mean (ms)": pre.latency_ms.mean(),
                     "decode latency mean (ms)": dec.latency_ms.mean(),
                     "tokens match fp32 reference": f"{int(r.correct.sum())}/{len(r)}"})
    s = pd.DataFrame(rows).sort_values(["activations", "prompt tokens"], ascending=[False, True])
    out += ["## E4: communication cost (Worker A to Worker B)", "", table(s), ""]

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for i, dtype in enumerate(["float32", "float16"]):
        d = s[s.activations == dtype]
        if d.empty:
            continue
        ax.plot(d["prompt tokens"], d["prefill bytes"], marker="o", color=SERIES[i], label=f"prefill, {dtype}")
        ax.plot(d["prompt tokens"], d["decode bytes / step"], marker="s", linestyle="--", color=SERIES[i],
                label=f"one decode step, {dtype}")
        for col in ("prefill bytes", "decode bytes / step"):
            v = d[col].iloc[-1]
            ax.annotate(f"{v / 1024:,.0f} KiB" if v >= 10240 else f"{v / 1024:.1f} KiB", (d["prompt tokens"].iloc[-1], v),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(s["prompt tokens"].unique()), [str(n) for n in sorted(s["prompt tokens"].unique())])
    ax.minorticks_off()
    ax.set_xlim(None, s["prompt tokens"].max() * 2.2)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("bytes sent A to B (log scale)")
    ax.set_title("Bytes sent A to B per message")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    save(fig, "e4_bytes")


# ---- E5 --------------------------------------------------------------------------------------------

def e5(out: list[str]) -> None:
    runs = load("e5_runs")
    if runs is None:
        return
    parts = ["detection_ms", "restart_ms", "replay_ms", "other_ms"]
    rows = []
    for (stage, step), g in runs.groupby(["stage", "at_step"]):
        row = {"killed": stage, "before step": step, "replayed tokens": int(g.replayed_tokens.mean())}
        for p_ in parts:
            row[f"{p_[:-3]} mean (ms)"] = g[p_].mean()
        row["client gap mean (ms)"] = g.gap_ms.mean()
        row["client gap p95 (ms)"] = p95(g.gap_ms)
        row["normal token (ms)"] = g.normal_token_ms.mean()
        row["recoveries / kills"] = f"{int(g.recoveries.sum())}/{len(g)}"
        row["correct"] = f"{int(g.correct.sum())}/{len(g)}"
        rows.append(row)
    s = pd.DataFrame(rows)
    out += ["## E5: failure recovery", "", "detection = kill to failure declared; restart = new worker "
            "process up with weights loaded; replay = compute of the REPLAY step; other = backoff and RPC "
            "overhead; client gap = time between the last token before the kill and the next token.", "",
            table(s), ""]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [f"kill {r['killed']}  before step {r['before step']}\n({r['replayed tokens']} tokens replayed)"
              for _, r in s.iterrows()]
    y = np.arange(len(s))[::-1]
    left = np.zeros(len(s))
    names = ["detection", "restart (load weights)", "replay", "other"]
    for i, (p_, name) in enumerate(zip(parts, names)):
        vals = s[f"{p_[:-3]} mean (ms)"].to_numpy() / 1000
        ax.barh(y, vals, left=left, height=0.6, color=SERIES[i], edgecolor="white", linewidth=2, label=name)
        left += vals
    for yi, total in zip(y, left):
        ax.annotate(f"{total:.2f} s", (total, yi), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK_2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, left.max() * 1.15)
    ax.set_xlabel("seconds until the next token reaches the client")
    ax.set_title("Where recovery time goes (mean)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    save(fig, "e5_recovery")


# ---- E6 --------------------------------------------------------------------------------------------

def e6(out: list[str]) -> None:
    runs, tok = load("e6_runs"), load("e6_tokens")
    if runs is None:
        return
    dec = tok[tok.step > 0]
    rows = []
    for (q, rate), g in runs.groupby(["queue", "rate"]):
        d = dec[dec.config == f"q{q}_r{rate:g}"]
        rows.append({"queue": q, "arrivals / s": rate, "offered": int(g.offered.sum()),
                     "rejected %": 100 * g.rejected.sum() / g.offered.sum(), "failed": int(g.failed.sum()),
                     "wrong": int(g.wrong.sum()), "goodput (tok/s)": g.goodput_tok_s.mean(),
                     "per-token mean (ms)": d.latency_ms.mean(), "per-token p95 (ms)": p95(d.latency_ms),
                     "BUSY retries / run": g.retries.mean(),
                     "peak queue A": int(g.queue_a_peak.max()), "peak queue B": int(g.queue_b_peak.max()),
                     "RSS A growth (MB)": (g.rss_a_peak_mb - g.rss_a_start_mb).max(),
                     "RSS B growth (MB)": (g.rss_b_peak_mb - g.rss_b_start_mb).max(),
                     "recoveries": int(g.recoveries.sum())})
    s = pd.DataFrame(rows)
    out += ["## E6: overload (open-loop Poisson arrivals)", "", table(s), ""]

    queues = sorted(s.queue.unique())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panels = [("rejected %", "Requests rejected", "%"), ("per-token p95 (ms)", "p95 per-token latency", "ms"),
              ("BUSY retries / run", "BUSY retries per run", "retries")]
    for ax, (col, title, unit) in zip(axes, panels):
        for i, q in enumerate(queues):
            d = s[s.queue == q]
            ax.plot(d["arrivals / s"], d[col], marker="o", color=SERIES[i], label=f"queue {q}")
            ax.annotate(f"{d[col].iloc[-1]:.0f}", (d["arrivals / s"].iloc[-1], d[col].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK_2)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("arrivals per second")
        ax.set_xticks(sorted(s["arrivals / s"].unique()), [f"{r:g}" for r in sorted(s["arrivals / s"].unique())])
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "e6_overload")


# ---- split point -----------------------------------------------------------------------------------

def split(out: list[str]) -> None:
    tok, req = load("split_tokens"), load("split_requests")
    if tok is None:
        return
    dec = tok[tok.step > 0]
    rows = []
    for c, g in dec.groupby("config", sort=False):
        r = req[req.config == c]
        rows.append({"split A/B": c, "stage A mean (ms)": g.stage_a_ms.mean(), "stage B mean (ms)": g.stage_b_ms.mean(),
                     "per-token mean (ms)": g.latency_ms.mean(), "per-token p95 (ms)": p95(g.latency_ms),
                     "correct": f"{int(r.correct.sum())}/{len(r)}"})
    s = pd.DataFrame(rows)
    s = s.iloc[s["split A/B"].str.split("/").str[0].astype(int).argsort()]
    out += ["## Bonus: split point (blocks on Worker A / Worker B)", "", table(s, "{:.2f}"), ""]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(s))
    a, b = s["stage A mean (ms)"].to_numpy(), s["stage B mean (ms)"].to_numpy()
    ax.bar(x, a, width=0.55, color=SERIES[0], edgecolor="white", linewidth=2, label="Worker A")
    ax.bar(x, b, bottom=a, width=0.55, color=SERIES[1], edgecolor="white", linewidth=2,
           label="Worker B (incl. LM head)")
    for xi, av, bv in zip(x, a, b):
        ax.annotate(f"{av:.1f}", (xi, av / 2), ha="center", va="center", fontsize=8, color="white")
        ax.annotate(f"{bv:.1f}", (xi, av + bv / 2), ha="center", va="center", fontsize=8, color="white")
    ax.set_xticks(x, s["split A/B"])
    ax.set_xlabel("blocks on A / blocks on B")
    ax.set_ylabel("compute ms per decode step")
    ax.set_title("Per-stage compute time by split point")
    ax.set_ylim(0, (a + b).max() * 1.3)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    save(fig, "split_point")


def main() -> None:
    out = ["# Benchmark results", "",
           "Generated by `python -m bench.plot` from the CSV files in this folder. p95 = 95th percentile.", ""]
    for fn in (e1, e2, e4, e5, e6, split):
        fn(out)
    (RESULTS_DIR / "summary.md").write_text("\n".join(out))
    print("  bench/results/summary.md")


if __name__ == "__main__":
    main()
