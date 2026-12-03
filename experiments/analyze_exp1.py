"""Summarize an Experiment 1 run and plot each sweep against the baseline.

    .venv/bin/python experiments/analyze_exp1.py [run_dir]

run_dir defaults to the newest experiments/results/exp1_*. Writes
plots.png and frames.png into the run dir and prints the summary table.
"""

import csv
import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

HERE = os.path.dirname(os.path.abspath(__file__))

# Each sweep: (group name, x-axis column, x label, baseline x value, log x?)
SWEEPS = [
    ("img_noise", "img_noise", "image noise σ (fraction of full scale)", 0.0, False),
    ("light", "light", "light luminosity (1 = normal)", 1.0, True),
    ("pos_noise", "pos_noise", "detection position noise σ (m)", 0.0, False),
]


def load(run_dir):
    with open(os.path.join(run_dir, "summary.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("condition", "group"):
                r[k] = float(v)
    return rows


def sweep_rows(rows, group, xcol, base_x):
    pts = [r for r in rows if r["group"] == group]
    pts += [dict(r, **{xcol: base_x}) for r in rows if r["group"] == "baseline"]
    return sorted(pts, key=lambda r: r[xcol])


def print_table(rows):
    cols = [("condition", "{}", 11), ("frame_detection_rate", "{:.0%}", 7), ("part_detection_rate", "{:.0%}", 7),
            ("class_accuracy", "{:.0%}", 7), ("err_median_cm", "{:.1f}", 7), ("err_p90_cm", "{:.1f}", 7),
            ("false_pos_per_frame", "{:.2f}", 7), ("sort_accuracy", "{:.0%}", 7),
            ("wrong_bin", "{:.0f}", 6), ("missed", "{:.0f}", 6), ("dropped", "{:.0f}", 6)]
    heads = ["condition", "det/frm", "det/prt", "cls acc", "err50cm", "err90cm", "FP/frm", "sorted",
             "wrong", "missed", "drop"]
    print("  ".join(h.rjust(w) for h, (_, _, w) in zip(heads, cols)))
    for r in rows:
        cells = []
        for key, fmt, w in cols:
            v = r[key]
            cells.append(("—" if isinstance(v, float) and math.isnan(v) else fmt.format(v)).rjust(w))
        print("  ".join(cells))


def plot(rows, run_dir):
    fig, axes = plt.subplots(3, len(SWEEPS), figsize=(5 * len(SWEEPS), 10), squeeze=False)
    for j, (group, xcol, xlabel, base_x, logx) in enumerate(SWEEPS):
        pts = sweep_rows(rows, group, xcol, base_x)
        if not pts:
            continue
        x = [r[xcol] for r in pts]

        ax = axes[0][j]
        ax.plot(x, [r["frame_detection_rate"] * 100 for r in pts], "o-", label="detected (% of frames)")
        ax.plot(x, [r["class_accuracy"] * 100 for r in pts], "s-", label="class correct (% of detections)")
        ax.set_ylim(-5, 105)
        ax.set_ylabel("%")
        ax.set_title(group)

        ax = axes[1][j]
        ax.plot(x, [r["err_median_cm"] for r in pts], "o-", label="median")
        ax.plot(x, [r["err_p90_cm"] for r in pts], "^--", label="90th percentile")
        ax.set_ylabel("position error (cm)")
        ax.set_ylim(bottom=0)

        ax = axes[2][j]
        n = [r["parts"] for r in pts]
        bottom = [0.0] * len(pts)
        width = (max(x) - min(x)) / (len(x) * 2) if not logx and len(x) > 1 else None
        for key, color in (("sorted", "#2a9d5c"), ("wrong_bin", "#e07b24"), ("missed", "#888888"),
                           ("dropped", "#c0392b"), ("stuck", "#6c3483")):
            vals = [r[key] / k * 100 for r, k in zip(pts, n)]
            if logx:
                ax.bar(range(len(x)), vals, bottom=bottom, color=color, label=key)
            else:
                ax.bar(x, vals, width=width, bottom=bottom, color=color, label=key)
            bottom = [b + v for b, v in zip(bottom, vals)]
        if logx:
            ax.set_xticks(range(len(x)), [f"{v:g}" for v in x])
        ax.set_ylabel("% of parts")
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel)
        if logx:
            axes[0][j].set_xscale("log")
            axes[1][j].set_xscale("log")
        for a in (axes[0][j], axes[1][j]):
            a.grid(alpha=0.3)
    for i in range(3):
        axes[i][0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    out = os.path.join(run_dir, "plots.png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def contact_sheet(rows, run_dir):
    frames = [(r["condition"], os.path.join(run_dir, "frames", r["condition"] + "_yolo.png")) for r in rows]
    frames = [(c, p) for c, p in frames if os.path.exists(p)]
    if not frames:
        return
    cols = 5
    nrows = math.ceil(len(frames) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 3.2, nrows * 2.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (cond, path) in zip(axes.flat, frames):
        ax.imshow(mpimg.imread(path))
        ax.set_title(cond, fontsize=9)
    fig.tight_layout()
    out = os.path.join(run_dir, "frames.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def by_class(run_dir, rows):
    """Per-class detection rate and outcomes from parts.csv; edge misclassifications
    (a detection matched to a part but with the wrong label) from detections.csv.
    Writes summary_by_class.csv and prints a table."""
    with open(os.path.join(run_dir, "parts.csv")) as f:
        parts = list(csv.DictReader(f))
    with open(os.path.join(run_dir, "detections.csv")) as f:
        dets = list(csv.DictReader(f))
    classes = sorted({p["true_class"] for p in parts})
    out = []
    for r in rows:
        c = r["condition"]
        for k in classes:
            ps = [p for p in parts if p["condition"] == c and p["true_class"] == k]
            opp = sum(int(p["frames_in_view"]) for p in ps)
            hit = sum(int(p["frames_detected"]) for p in ps)
            out.append({
                "condition": c, "class": k, "parts": len(ps),
                "frame_detection_rate": round(hit / opp, 4) if opp else "",
                "sorted": sum(p["outcome"] == "sorted" for p in ps),
                "wrong_bin": sum(p["outcome"] == "wrong_bin" for p in ps),
                "missed": sum(p["outcome"] == "missed" for p in ps),
                "mislabeled_detections": sum(1 for d in dets if d["condition"] == c and d["true_class"] == k
                                             and d["pred_class"] != k),
            })
    with open(os.path.join(run_dir, "summary_by_class.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("detection rate (% of in-view frames) by class:")
    print("  condition   " + "".join(k.rjust(9) for k in classes) + "   sorted/n by class")
    for r in rows:
        cells = [o for o in out if o["condition"] == r["condition"]]
        rates = "".join((f"{o['frame_detection_rate']:.0%}" if o["frame_detection_rate"] != "" else "—").rjust(9) for o in cells)
        sorts = "  ".join(f"{o['class']} {o['sorted']}/{o['parts']}" for o in cells)
        print(f"  {r['condition']:11s} {rates}   {sorts}")
    print()


def main():
    if len(sys.argv) > 1:
        run_dir = sys.argv[1]
    else:
        runs = sorted(glob.glob(os.path.join(HERE, "results", "exp1_*")))
        runs = [r for r in runs if os.path.exists(os.path.join(r, "summary.csv"))]
        if not runs:
            sys.exit("no finished exp1 run found in experiments/results/")
        run_dir = runs[-1]
    print(f"run: {run_dir}\n")
    rows = load(run_dir)
    print_table(rows)
    print()
    by_class(run_dir, rows)
    plot(rows, run_dir)
    contact_sheet(rows, run_dir)


if __name__ == "__main__":
    main()
