"""
export_crops.py

build_yolo_dataset.py output + the window arrays -> an ultralytics
CLASSIFICATION dataset of per-box crops:

    <out>/{train,val}/{II,III,V}/<stem>_<n>.png

Why crops and not just the 3-class detector: detection is not data-limited
(641 training boxes for "is there a burst"), classification is -- Type V has
29 clean boxes TOTAL. A classifier on crops can use boxes the detector build
throws away (unreviewed times are useless for localisation but the TYPE label
is still the catalog's, and a classifier only needs the type), can oversample
the rare classes, and can run at a higher crop resolution than 640x640/5.6.

The split is INHERITED from an already-built detection dataset's image dirs,
not recomputed. Two boxes can share a window, so a per-box random split would
put the same pixels in train and val. Station-day isolation only holds if we
reuse the split that already has it.

Crops are sliced out of the FULL-WINDOW render, not rendered per-crop:
render_png clips to the window's own 1/99.5 percentiles, so re-rendering a
narrow slice would normalise it against a different noise floor than the
detector ever sees.

Usage:
    python detection/export_crops.py data/ecallisto/windows_build \
        data/yolo_multi data/crops [--context 0.25] [--size 224]

    python detection/export_crops.py --demo      # self-check, no data needed
"""

from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd

from build_yolo_dataset import CLASSES, render_png

# Fabricated geometry: a zero-width catalog entry gets a fitted 35s box at
# +10s. That is good enough to point a detector at, but the crop may simply
# not contain the burst, which is a mislabelled sample rather than a loose box.
DROP_TIME_SOURCES = ("zero_width_default",)


def crop_box(img: np.ndarray, x0_frac: float, x1_frac: float,
             context: float, size: int) -> np.ndarray | None:
    """Slice [x0_frac, x1_frac] (plus `context` of the box width on each side)
    out of a rendered window and square it off to size x size."""
    w = img.shape[1]
    pad = (x1_frac - x0_frac) * context
    x0 = max(0, int(round((x0_frac - pad) * w)))
    x1 = min(w, int(round((x1_frac + pad) * w)))
    if x1 - x0 < 2:
        return None
    return cv2.resize(img[:, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def split_stems(dataset_dir: str) -> dict[str, str]:
    """{window stem: 'train'|'val'} from a built detection dataset."""
    out = {}
    for split in ("train", "val"):
        for p in glob.glob(os.path.join(dataset_dir, "images", split, "*.png")):
            out[os.path.basename(p)[:-4]] = split
    if not out:
        raise SystemExit(f"no images under {dataset_dir}/images -- build the "
                         "detection dataset first, the split comes from it")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window_dir", help="dir with win-*.npy + boxes.csv (+ gap_boxes.csv)")
    ap.add_argument("dataset_dir", help="built detection dataset -- supplies the split")
    ap.add_argument("out_dir")
    ap.add_argument("--context", type=float, default=0.25,
                    help="extra box-widths of context kept on each side. A bare box is a "
                         "few pixels wide for a short burst, and drift SLOPE is the class "
                         "cue -- too tight a crop throws the cue away.")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--img-size", nargs=2, type=int, default=[640, 640], metavar=("H", "W"),
                    help="window render size -- match the detection build so crops are "
                         "photometrically identical to what the detector sees")
    ap.add_argument("--reviewed-only", action="store_true",
                    help="keep only review_status=='usable'. Default keeps unreviewed boxes "
                         "too: their TIMES are catalog-grade but their TYPE is the catalog's "
                         "either way, which is all a classifier consumes.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    split_of = split_stems(args.dataset_dir)

    boxes = pd.read_csv(os.path.join(args.window_dir, "boxes.csv"), dtype={"date": str})
    gap = os.path.join(args.window_dir, "gap_boxes.csv")
    if os.path.exists(gap):
        boxes = pd.concat([boxes, pd.read_csv(gap, dtype={"date": str})], ignore_index=True)
    windows = pd.read_csv(os.path.join(args.window_dir, "windows.csv"), dtype={"date": str})
    n_cols = dict(zip(windows.file_name, windows.n_cols))

    keep = boxes.review_status.fillna("") != "discard"
    if args.reviewed_only:
        keep &= boxes.review_status == "usable"
    keep &= ~boxes.time_source.isin(DROP_TIME_SOURCES)
    keep &= boxes.type.isin(CLASSES)
    boxes = boxes[keep]

    for split in ("train", "val"):
        for c in CLASSES:
            d = os.path.join(args.out_dir, split, c)
            if os.path.isdir(d) and os.listdir(d) and not args.overwrite:
                raise SystemExit(f"{d} is not empty -- pass --overwrite")
            os.makedirs(d, exist_ok=True)

    counts = {s: {c: 0 for c in CLASSES} for s in ("train", "val")}
    skipped_no_split = skipped_narrow = 0

    for stem, rows in boxes.groupby(boxes.file_name.str.replace(".npy", "", regex=False)):
        split = split_of.get(stem)
        if split is None:          # window the detection build dropped
            skipped_no_split += len(rows)
            continue
        arr = np.load(os.path.join(args.window_dir, stem + ".npy"))
        img = render_png(arr, tuple(args.img_size))
        ncol = n_cols[stem + ".npy"]
        for i, r in enumerate(rows.itertuples()):
            crop = crop_box(img, r.box_start_col / ncol, r.box_end_col / ncol,
                            args.context, args.size)
            if crop is None:
                skipped_narrow += 1
                continue
            cv2.imwrite(os.path.join(args.out_dir, split, r.type, f"{stem}_{i}.png"), crop)
            counts[split][r.type] += 1

    print(f"wrote {args.out_dir}")
    for split in ("train", "val"):
        tot = sum(counts[split].values())
        print(f"  {split:5s} {tot:5d} crops  " +
              "  ".join(f"{c} {counts[split][c]}" for c in CLASSES))
    if skipped_no_split:
        print(f"  skipped {skipped_no_split} box(es) on windows outside the "
              f"{os.path.basename(args.dataset_dir)} split")
    if skipped_narrow:
        print(f"  skipped {skipped_narrow} box(es) under 2px wide")


def demo():
    """Self-check on the one thing here with real logic: crop geometry."""
    img = np.tile(np.arange(100, dtype=np.uint8), (10, 1))   # 10x100, cols 0..99

    c = crop_box(img, 0.4, 0.6, context=0.0, size=8)
    assert c.shape == (8, 8), c.shape

    # context widens by `context` * box width on EACH side: 0.2 wide * 0.5 -> 0.1
    # so [0.4,0.6] becomes [0.3,0.7]. Check against an explicit slice.
    wide = crop_box(img, 0.4, 0.6, context=0.5, size=40)
    expect = cv2.resize(img[:, 30:70], (40, 40), interpolation=cv2.INTER_AREA)
    assert np.array_equal(wide, expect), "context padding is off"

    # clamped at the edges, not wrapped or negative
    assert crop_box(img, 0.0, 0.1, context=1.0, size=8).shape == (8, 8)
    assert crop_box(img, 0.95, 1.0, context=1.0, size=8).shape == (8, 8)

    # a degenerate (zero-width) box is dropped, not resized from nothing
    assert crop_box(img, 0.5, 0.5, context=0.0, size=8) is None

    print("demo OK")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        main()
