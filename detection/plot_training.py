"""
plot_training.py

Overlay the per-epoch curves of one or more ultralytics runs.

ultralytics already writes results.csv (every loss + metric, one row per epoch)
and its own results.png per run, so this exists only for the thing that one
cannot do: put several runs on the SAME axes -- seeds, arms, single vs multi.
That comparison is the whole point here, because sigma(AP@0.50) across seeds is
0.018-0.056 and a single run's curve tells you nothing about whether a gap is
real.

A two-stage run (train_yolo.py) writes TWO dirs, <name>_frozen and <name>, and
they appear as two separate lines both starting at epoch 1. That is deliberate:
stage 2 reinitialises the optimiser and drops the LR, so splicing the curves
into one continuous line would imply a continuity that is not there.

Usage:
    python detection/plot_training.py detection/runs/*/ -o curves.png
    python detection/plot_training.py detection/runs/seed0 detection/runs/seed1

    python detection/plot_training.py --demo
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")           # cluster compute nodes have no display
import matplotlib.pyplot as plt
import pandas as pd


def panels_for(cols: list[str]) -> dict[str, list[str]]:
    """Group results.csv columns into one panel per metric family.

    ultralytics' column names carry the family as a prefix ('train/box_loss',
    'metrics/mAP50(B)'), so grouping on the prefix keeps working when a column
    is added or renamed between versions -- which it has been, repeatedly.
    'epoch' and 'time' are axes, not metrics.
    """
    out: dict[str, list[str]] = {}
    for c in cols:
        c = c.strip()
        if c in ("epoch", "time") or "/" not in c:
            continue
        out.setdefault(c.split("/", 1)[0], []).append(c)
    return out


def load(run_dir: str) -> pd.DataFrame | None:
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run dirs, each holding a results.csv")
    ap.add_argument("-o", "--out", default="training_curves.png")
    ap.add_argument("--family", nargs="*", default=None,
                    help="only these column families, e.g. --family metrics val")
    args = ap.parse_args()

    loaded = {}
    for r in args.runs:
        df = load(r)
        if df is None:
            print(f"  skip {r}: no results.csv")
            continue
        loaded[os.path.basename(os.path.normpath(r))] = df
    if not loaded:
        raise SystemExit("no results.csv found in any run dir")

    fams = panels_for(sorted({c for df in loaded.values() for c in df.columns}))
    if args.family:
        fams = {k: v for k, v in fams.items() if k in args.family}
    cols = [c for v in fams.values() for c in sorted(v)]

    ncol = 3
    nrow = -(-len(cols) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.2 * nrow), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        for name, df in loaded.items():
            if col in df.columns:
                ax.plot(df["epoch"], df[col], marker="", lw=1.4, label=name)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    # one shared legend: per-axes legends would cover the curves on a 3-wide grid
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(loaded), 4), fontsize=8)
    fig.suptitle(f"{len(loaded)} run(s): " + ", ".join(loaded), fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}  ({len(cols)} panel(s), {len(loaded)} run(s))")
    for name, df in loaded.items():
        best = [c for c in df.columns if "mAP50(B)" in c]
        tail = f", best {best[0]}={df[best[0]].max():.4f}" if best else ""
        print(f"  {name:28s} {len(df)} epochs{tail}")


def demo():
    """Self-check on the one piece with real logic: column grouping."""
    cols = ["epoch", "time", "train/box_loss", "train/cls_loss",
            "metrics/mAP50(B)", "metrics/precision(B)", "val/box_loss", "lr/pg0"]
    p = panels_for(cols)
    assert set(p) == {"train", "metrics", "val", "lr"}, p
    assert p["train"] == ["train/box_loss", "train/cls_loss"], p["train"]
    assert "epoch" not in str(p) and "time" not in str(p), "axes leaked into panels"
    # a renamed/new column must land in its family, not crash
    assert panels_for(["metrics/mAP75(B)"]) == {"metrics": ["metrics/mAP75(B)"]}
    # a bare column with no family is skipped, not grouped under ''
    assert panels_for(["weird"]) == {}
    print("demo OK")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        main()
