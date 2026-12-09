"""Summarize an Experiment 2 run (greedy vs deadline-aware picking) and plot it.

    .venv/bin/python experiments/analyze_exp2.py [run_dir]

run_dir defaults to the newest experiments/results/exp2_*. Writes plots.png
into the run dir and prints the summary table.
"""

import csv
import glob
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = {"greedy": ("o-", "#e07b24"), "deadline": ("s-", "#2a6ebd")}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def busy_time(pick):
    """Pick cycle time minus the time spent hovering, waiting for the part."""
    t = float(pick["t_end"]) - float(pick["t_start"])
    if pick["t_hover"]:
        t -= max(0.0, float(pick["t_pick"]) - float(pick["t_hover"]))
    return t


def load(run_dir):
    rows = read_csv(os.path.join(run_dir, "summary.csv"))
    picks = read_csv(os.path.join(run_dir, "picks.csv"))
    for r in rows:
        for k in ("gap_mean", "arrival_per_min", "throughput_per_min", "miss_rate", "parts", "sorted",
                  "missed", "wrong_bin", "dropped", "stuck"):
            r[k] = float(r[k])
        mine = [p for p in picks if p["condition"] == r["condition"]]
        r["picks"] = len(mine)
        r["failed_picks"] = sum(p["grabbed"] == "0" for p in mine)
    good = [busy_time(p) for p in picks if p["grabbed"] == "1"]
    cycle = statistics.fmean(good) if good else float("nan")
    return rows, cycle


def print_table(rows, cycle):
    print(f"mean busy pick cycle: {cycle:.2f} s -> ceiling {60 / cycle:.1f} parts/min\n")
    print(f"{'condition':16s} {'arr/min':>7s} {'sorted':>7s} {'missed':>7s} {'wrong':>6s} {'drop':>5s} "
          f"{'miss%':>6s} {'thru/min':>8s} {'picks':>6s} {'failed':>6s}")
    for r in rows:
        print(f"{r['condition']:16s} {r['arrival_per_min']:7.1f} {r['sorted']:7.0f} {r['missed']:7.0f} "
              f"{r['wrong_bin']:6.0f} {r['dropped']:5.0f} {r['miss_rate']:6.0%} {r['throughput_per_min']:8.1f} "
              f"{r['picks']:6d} {r['failed_picks']:6d}")


def plot(rows, cycle, run_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    top = max(r["arrival_per_min"] for r in rows) * 1.1
    for strategy, (marker, color) in STYLE.items():
        pts = sorted((r for r in rows if r["strategy"] == strategy), key=lambda r: r["arrival_per_min"])
        if not pts:
            continue
        x = [r["arrival_per_min"] for r in pts]
        axes[0].plot(x, [r["miss_rate"] * 100 for r in pts], marker, color=color, label=strategy)
        axes[1].plot(x, [r["throughput_per_min"] for r in pts], marker, color=color, label=strategy)
        axes[2].plot(x, [r["failed_picks"] for r in pts], marker, color=color, label=strategy)
    axes[1].plot([0, top], [0, top], ":", color="#888888", label="every part sorted")
    if cycle == cycle:
        axes[1].axhline(60 / cycle, ls="--", color="#c0392b", label=f"1 / pick cycle ({cycle:.1f} s)")
    for ax, ylabel in zip(axes, ("missed parts (%)", "throughput (sorted parts / min)",
                                 "failed picks (wasted cycles)")):
        ax.set_xlabel("arrival rate (parts / min)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, top)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(run_dir, "plots.png")
    fig.savefig(out, dpi=120)
    print(f"\nwrote {out}")


def main():
    if len(sys.argv) > 1:
        run_dir = sys.argv[1]
    else:
        runs = [r for r in sorted(glob.glob(os.path.join(HERE, "results", "exp2_*")))
                if os.path.exists(os.path.join(r, "summary.csv"))]
        if not runs:
            sys.exit("no finished exp2 run found in experiments/results/")
        run_dir = runs[-1]
    print(f"run: {run_dir}\n")
    rows, cycle = load(run_dir)
    print_table(rows, cycle)
    plot(rows, cycle, run_dir)


if __name__ == "__main__":
    main()
