"""
label_ceiling.py

Recompute the AP ceiling imposed by label timing error, for the boxes a given
YOLO dataset actually uses.

RESULTS.md section 2 derived a ceiling of AP@0.50 <= 0.485 from the reference
catalog's +40 s median timing error on Arecibo. Section 7's single-class
detector then scored 0.489 at IoU 0.50 and 0.213 at 0.75 -- above a bound that
is supposed to be unreachable. The bound was not wrong, it was stale: it
assumed every label came from the catalog, and most of this dataset's labels
are now hand-corrected.

Boxes span the full frequency height, so IoU is purely temporal: two intervals
of width w offset by d have IoU = (w-d)/(w+d), hence IoU >= 0.5 iff d <= w/3.

HOW THE CATALOG ERROR IS MEASURED (no simulation, no assumed distribution):
834 boxes have BOTH a catalog time (`event_start_time`/`event_end_time`, left
untouched by review) and a hand-corrected box. For each one, rebuild the label
the pipeline WOULD have written from the catalog times alone -- extract_windows
`_box_times`: a zero-width event becomes [start+10 s, start+45 s], otherwise
the event range is used as-is -- and score it against the corrected box. That
is a direct measurement of what using a catalog label costs.

The dataset ceiling is then the box-weighted mix: a hand-corrected box is
counted as a hit (its own residual error is the 88% human repeatability figure,
which is a separate and higher cap), a catalog-sourced box gets the measured
catalog hit rate.

    python detection/label_ceiling.py data/ecallisto/windows_merged/boxes.csv \
        --dataset data/yolo_single_assa

    python detection/label_ceiling.py --demo
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

ZERO_WIDTH_OFFSET_S = 10.0      # extract_windows.ZERO_WIDTH_OFFSET_S
ZERO_WIDTH_DURATION_S = 35.0    # extract_windows.ZERO_WIDTH_DURATION_S
THRESHOLDS = (0.30, 0.50, 0.75, 0.95)
HUMAN_REPEATABILITY = 0.88      # RESULTS.md section 2, 25 blind re-annotations


def secs(hhmmss: str) -> float:
    h, m, s = (int(x) for x in str(hhmmss).split(":"))
    return h * 3600 + m * 60 + s


def iou_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    """Temporal IoU of two intervals. Zero-width inputs give 0.0, not a crash."""
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, a0) - min(a0, a1) + max(b1, b0) - min(b0, b1) - inter
    return inter / union if union > 0 else 0.0


def catalog_box(ev_start: float, ev_end: float) -> tuple[float, float]:
    """The label extract_windows._box_times writes when no correction exists."""
    if ev_end <= ev_start:
        return ev_start + ZERO_WIDTH_OFFSET_S, ev_start + ZERO_WIDTH_OFFSET_S + ZERO_WIDTH_DURATION_S
    return ev_start, ev_end


def dataset_stems(dataset: str) -> dict[str, set[str]]:
    """{split: {window stem}} for an ultralytics dataset dir."""
    out = {}
    for split in ("train", "val", "test"):
        d = os.path.join(dataset, "images", split)
        if os.path.isdir(d):
            out[split] = {os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".png")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boxes_csv")
    ap.add_argument("--gap-boxes", default="data/ecallisto/windows_merged/gap_boxes.csv",
                    help="catalog-gap boxes, merged in at build time by "
                         "build_yolo_dataset.py --gap-boxes. These have no catalog "
                         "entry at all (that is the point of them), so the catalog "
                         "error does not apply: time_source gap_manual/gap_model are "
                         "both human-confirmed. '' to skip.")
    ap.add_argument("--dataset", default=None,
                    help="YOLO dataset dir; restricts the mix to the boxes it uses")
    args = ap.parse_args()

    b = pd.read_csv(args.boxes_csv)
    if args.gap_boxes and os.path.exists(args.gap_boxes):
        g = pd.read_csv(args.gap_boxes)
        print(f"+ {len(g)} gap boxes from {args.gap_boxes}")
        b = pd.concat([b, g], ignore_index=True)
    b["stem"] = b.file_name.str.replace(r"\.npy$", "", regex=True)

    # --- the measurement: catalog label vs hand-corrected truth ---
    m = b[b.time_source == "manual"].copy()
    hits = {t: 0 for t in THRESHOLDS}
    ious = []
    for _, r in m.iterrows():
        c0, c1 = catalog_box(secs(r.event_start_time), secs(r.event_end_time))
        v = iou_1d(c0, c1, secs(r.box_start_time), secs(r.box_end_time))
        ious.append(v)
        for t in THRESHOLDS:
            hits[t] += v >= t
    m["iou"] = ious
    n = len(m)
    print(f"catalog-vs-corrected on {n} hand-corrected boxes "
          f"(median IoU {m.iou.median():.3f})")
    for t in THRESHOLDS:
        print(f"  IoU >= {t:.2f}   {hits[t] / n:6.1%}")
    print("  by type:")
    for ty, g in m.groupby("type"):
        print(f"    {ty:4s} n={len(g):4d}  median IoU {g.iou.median():.3f}  "
              f"IoU>=0.50 {(g.iou >= 0.50).mean():6.1%}")

    # --- the mix: what this dataset's labels are actually made of ---
    if args.dataset:
        splits = dataset_stems(args.dataset)
        if not splits:
            raise SystemExit(f"no images/{{train,val,test}} under {args.dataset}")
    else:
        splits = {"all": set(b.stem)}

    print("\nceiling for the labels actually used:")
    rate50 = hits[0.50] / n
    for split, stems in sorted(splits.items()):
        used = b[b.stem.isin(stems)]
        if used.empty:
            continue
        man = used.time_source.isin(["manual"]).sum() + \
            used.time_source.str.startswith("gap_").sum()
        cat = len(used) - man
        # a corrected box is a hit; a catalog box is a hit at the measured rate
        ceil = (man + cat * rate50) / len(used)
        print(f"  {split:6s} {len(used):5d} boxes  {man / len(used):5.1%} hand-corrected"
              f"  -> AP@0.50 ceiling {ceil:.3f}  (x{HUMAN_REPEATABILITY:.2f} human "
              f"repeatability = {ceil * HUMAN_REPEATABILITY:.3f})")


def demo():
    assert iou_1d(0, 10, 0, 10) == 1.0
    assert iou_1d(0, 10, 20, 30) == 0.0
    # IoU >= 0.5 iff offset <= w/3: w=30 -> d=10 is exactly 0.5
    assert abs(iou_1d(0, 30, 10, 40) - 0.5) < 1e-9
    assert iou_1d(0, 30, 11, 41) < 0.5
    assert iou_1d(5, 5, 0, 10) == 0.0, "zero-width must not divide by zero"
    # a zero-width catalog event becomes the +10/+45 default box
    assert catalog_box(100.0, 100.0) == (110.0, 145.0)
    assert catalog_box(100.0, 90.0) == (110.0, 145.0), "end<=start is zero-width"
    assert catalog_box(100.0, 160.0) == (100.0, 160.0)
    assert secs("01:02:03") == 3723
    print("demo OK")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        main()
