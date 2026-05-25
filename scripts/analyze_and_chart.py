#!/usr/bin/env python3
"""
analyze_and_chart.py
====================
Reads the combined benchmark results CSV, prints a summary statistics
table, and saves a latency comparison chart to charts/.

Usage:
    python scripts/analyze_and_chart.py
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT     = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "runs" / "results_combined.csv"
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)


# ── Load ──────────────────────────────────────────────────────────────────────

def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path.name}")
    return df


# ── Summary statistics ────────────────────────────────────────────────────────

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, grp in df.groupby("model"):
        rows.append({
            "model":              model,
            "n":                  len(grp),
            "p50_total_ms":       grp["total_ms"].quantile(0.50),
            "p95_total_ms":       grp["total_ms"].quantile(0.95),
            "p99_total_ms":       grp["total_ms"].quantile(0.99),
            "p50_ttft_ms":        grp["ttft_ms"].quantile(0.50),
            "p95_ttft_ms":        grp["ttft_ms"].quantile(0.95),
            "p99_ttft_ms":        grp["ttft_ms"].quantile(0.99),
            "avg_tokens_per_sec": grp["tokens_per_sec"].mean(),
            "avg_output_tokens":  grp["output_tokens"].mean(),
            "avg_cost_usd":       grp["cost_per_task"].mean(),
            "total_cost_usd":     grp["cost_per_task"].sum(),
            "p95_p50_ratio":      grp["total_ms"].quantile(0.95)
                                  / grp["total_ms"].quantile(0.50),
        })
    return pd.DataFrame(rows)


def print_summary(summary: pd.DataFrame):
    print("\n" + "=" * 68)
    print("  BENCHMARK SUMMARY — MODULE 1")
    print("=" * 68)

    for _, row in summary.iterrows():
        print(f"\n  Model : {row['model']}  (n={int(row['n'])})")
        print(f"  {'─' * 54}")
        print(f"  {'Metric':<32} {'Value':>16}")
        print(f"  {'─' * 54}")
        metrics = [
            ("Total latency  p50",  f"{row['p50_total_ms']:.0f} ms"),
            ("Total latency  p95",  f"{row['p95_total_ms']:.0f} ms"),
            ("Total latency  p99",  f"{row['p99_total_ms']:.0f} ms"),
            ("TTFT           p50",  f"{row['p50_ttft_ms']:.0f} ms"),
            ("TTFT           p95",  f"{row['p95_ttft_ms']:.0f} ms"),
            ("TTFT           p99",  f"{row['p99_ttft_ms']:.0f} ms"),
            ("p95 / p50 ratio",     f"{row['p95_p50_ratio']:.2f}x"),
            ("Avg tokens / sec",    f"{row['avg_tokens_per_sec']:.1f}"),
            ("Avg output tokens",   f"{row['avg_output_tokens']:.0f}"),
            ("Avg cost / task",     f"${row['avg_cost_usd']:.6f}"),
            ("Total cost (15 calls)", f"${row['total_cost_usd']:.6f}"),
        ]
        for label, value in metrics:
            print(f"  {label:<32} {value:>16}")

    print("\n" + "=" * 68)

    # Head-to-head verdict
    models   = summary["model"].tolist()
    if len(models) == 2:
        a, b     = summary.iloc[0], summary.iloc[1]
        winner_ttft  = a["model"] if a["p95_ttft_ms"] < b["p95_ttft_ms"] else b["model"]
        winner_total = a["model"] if a["p95_total_ms"] < b["p95_total_ms"] else b["model"]
        winner_cost  = a["model"] if a["avg_cost_usd"] <= b["avg_cost_usd"] else b["model"]
        print(f"\n  Head-to-head")
        print(f"  {'─' * 54}")
        print(f"  TTFT p95 winner    : {winner_ttft}")
        print(f"  Total p95 winner   : {winner_total}")
        print(f"  Cost winner        : {winner_cost}")
        print()


# ── Chart ─────────────────────────────────────────────────────────────────────

COLORS = {
    "gpt-4o-mini":  "#4A90D9",
    "gpt-5.4-nano": "#E67E22",
}

def build_chart(df: pd.DataFrame, out_path: Path):
    models   = df["model"].unique()
    prompts  = df["prompt_id"].unique()
    n        = len(prompts)
    x        = np.arange(n)
    width    = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "LLM Benchmark — Module 1: gpt-4o-mini vs gpt-5.4-nano\n"
        "15 customer-support prompts · temperature=0 · non-streaming",
        fontsize=13, fontweight="bold", y=0.98
    )

    # ── Panel 1: total_ms per prompt ─────────────────────────────────────────
    ax = axes[0, 0]
    for i, model in enumerate(models):
        grp    = df[df["model"] == model].sort_values("prompt_id")
        offset = (i - 0.5) * width
        ax.bar(x + offset, grp["total_ms"], width,
               color=COLORS.get(model, "#888"), label=model,
               alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_title("Total latency per prompt", fontsize=11)
    ax.set_xlabel("Prompt ID")
    ax.set_ylabel("total_ms")
    ax.set_xticks(x)
    ax.set_xticklabels(prompts, fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Annotate worst cases
    for model in models:
        grp  = df[df["model"] == model].sort_values("prompt_id")
        worst_idx = grp["total_ms"].idxmax()
        worst_row = grp.loc[worst_idx]
        pid = list(prompts).index(worst_row["prompt_id"])
        offset = (list(models).index(model) - 0.5) * width
        ax.annotate(
            f"#{int(worst_row['prompt_id'])}",
            xy=(pid + offset, worst_row["total_ms"]),
            xytext=(0, 4), textcoords="offset points",
            ha="center", fontsize=7, color=COLORS.get(model, "#888")
        )

    # ── Panel 2: p50 / p95 / p99 grouped bar ─────────────────────────────────
    ax = axes[0, 1]
    percentiles = ["p50", "p95", "p99"]
    bar_width   = 0.13
    x2          = np.arange(len(percentiles))

    for i, model in enumerate(models):
        grp = df[df["model"] == model]
        vals = [
            grp["total_ms"].quantile(0.50),
            grp["total_ms"].quantile(0.95),
            grp["total_ms"].quantile(0.99),
        ]
        offset = (i - 0.5) * bar_width * 2
        bars = ax.bar(x2 + offset, vals, bar_width * 1.8,
                      color=COLORS.get(model, "#888"),
                      label=model, alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 40,
                    f"{val:.0f}", ha="center", va="bottom",
                    fontsize=8, fontweight="bold")

    ax.set_title("Latency percentiles — total_ms", fontsize=11)
    ax.set_xticks(x2)
    ax.set_xticklabels(percentiles)
    ax.set_ylabel("ms")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # ── Panel 3: output tokens vs total_ms scatter ───────────────────────────
    ax = axes[1, 0]
    for model in models:
        grp = df[df["model"] == model]
        ax.scatter(grp["output_tokens"], grp["total_ms"],
                   color=COLORS.get(model, "#888"),
                   label=model, alpha=0.75, s=60, edgecolors="white",
                   linewidths=0.5)
        # Trend line
        z = np.polyfit(grp["output_tokens"], grp["total_ms"], 1)
        p = np.poly1d(z)
        xs = np.linspace(grp["output_tokens"].min(),
                         grp["output_tokens"].max(), 100)
        ax.plot(xs, p(xs), color=COLORS.get(model, "#888"),
                linestyle="--", linewidth=1.2, alpha=0.6)

    ax.set_title("Output tokens vs total latency", fontsize=11)
    ax.set_xlabel("output_tokens")
    ax.set_ylabel("total_ms")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.annotate("Output length\ndrives latency",
                xy=(190, 5200), fontsize=8,
                color="#666", style="italic")

    # ── Panel 4: cost per task ────────────────────────────────────────────────
    ax = axes[1, 1]
    for i, model in enumerate(models):
        grp    = df[df["model"] == model].sort_values("prompt_id")
        offset = (i - 0.5) * width
        ax.bar(x + offset, grp["cost_per_task"] * 1_000_000,
               width, color=COLORS.get(model, "#888"),
               label=model, alpha=0.85,
               edgecolor="white", linewidth=0.5)

    ax.set_title("Cost per task (µUSD)", fontsize=11)
    ax.set_xlabel("Prompt ID")
    ax.set_ylabel("µUSD  (×10⁻⁶ USD)")
    ax.set_xticks(x)
    ax.set_xticklabels(prompts, fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not CSV_PATH.exists():
        sys.exit(f"Results CSV not found: {CSV_PATH}")

    df      = load(CSV_PATH)
    summary = summarize(df)
    print_summary(summary)

    chart_path = CHART_DIR / "latency_comparison.png"
    build_chart(df, chart_path)


if __name__ == "__main__":
    main()
