"""
choose_test_days.py

Carve a held-out TEST split out of an existing dataset's train split, by
station-day, without touching val.

WHY THIS EXISTS: the same val split has now scored six configurations
(RESULTS.md section 7), so it is doing model selection as well as reporting and
the numbers it produces are optimistic by an unknown amount. Nothing has been
tuned against a test set because there isn't one.

WHY IT CARVES FROM TRAIN AND NOT BY RE-SPLITTING: val has to stay byte-identical
or every number in RESULTS.md becomes incomparable overnight. So the val days
are read back off the existing dataset and excluded, and the test days are
chosen from what is left -- i.e. out of train. Train therefore SHRINKS, and a
new arm trained on it cannot be compared to section 7's numbers; re-run the
baseline on the reduced train set in the same batch.

Splitting is by whole station-day, same as the val split, for the same reason
(build_yolo_dataset.py decision 1): adjacent 15-minute windows of one day share
RFI conditions and one event can straddle two of them, so a window-level split
leaks near-duplicate context across the line.

THE RARE CLASSES CANNOT HAVE A USABLE TEST NUMBER. 67 Type V boxes exist in
total, 43 of them in train. A test budget large enough to measure Type V (say
20) would take half of them out of training -- and Type V is already the weak
class (50% detection, section 7). The default budget is deliberately Type
III-heavy: this test set validates the headline class-agnostic detection
numbers, and its per-class Type II / V figures are too small to read.

    python detection/choose_test_days.py data/ecallisto/windows_merged \
        --dataset data/yolo_single_assa data/yolo_multi_assa --apply

    python detection/choose_test_days.py --demo
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_yolo_dataset import CLASSES, choose_val_days  # noqa: E402


def stems(d: str) -> set[str]:
    return ({os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".png")}
            if os.path.isdir(d) else set())


def days_of(stems_: set[str], windows: pd.DataFrame) -> set[str]:
    """The station-days a set of window stems covers."""
    w = windows[windows.stem.isin(stems_)]
    return set(w.date.astype(str))


def move_split(dataset: str, keep: set[str], src: str, dst: str) -> int:
    """Move the named stems' image+label from <src> split to <dst> split."""
    n = 0
    for sub, ext in (("images", ".png"), ("labels", ".txt")):
        os.makedirs(os.path.join(dataset, sub, dst), exist_ok=True)
        for stem in keep:
            p = os.path.join(dataset, sub, src, stem + ext)
            if os.path.exists(p):
                shutil.move(p, os.path.join(dataset, sub, dst, stem + ext))
                n += ext == ".png"
    return n


def add_test_key(dataset: str) -> None:
    """Add `test: images/test` to data.yaml, idempotently."""
    p = os.path.join(dataset, "data.yaml")
    txt = open(p).read()
    if "\ntest:" in txt:
        return
    txt = txt.replace("val: images/val", "val: images/val\ntest: images/test", 1)
    open(p, "w").write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window_dir", help="holds windows.csv + boxes.csv")
    ap.add_argument("--dataset", nargs="+", required=True,
                    help="dataset dirs to carve; all get the SAME test days")
    ap.add_argument("--test-boxes", nargs=3, type=int, default=[0, 120, 0],
                    metavar=("II", "III", "V"), help="per-class box budget")
    ap.add_argument("--gap-boxes", default="data/ecallisto/windows_merged/gap_boxes.csv")
    ap.add_argument("--out", default="detection/test_stems.txt",
                    help="the chosen stems, one per line -- small enough to ship to "
                         "a cluster and apply there without moving any image data")
    ap.add_argument("--apply", action="store_true",
                    help="actually move the files; without it, only the list is written")
    args = ap.parse_args()

    windows = pd.read_csv(os.path.join(args.window_dir, "windows.csv"))
    boxes = pd.read_csv(os.path.join(args.window_dir, "boxes.csv"))
    if args.gap_boxes and os.path.exists(args.gap_boxes):
        boxes = pd.concat([boxes, pd.read_csv(args.gap_boxes)], ignore_index=True)
    for df in (windows, boxes):
        df["stem"] = df.file_name.str.replace(r"\.npy$", "", regex=True)

    # val days come off the existing dataset, so they are excluded by
    # construction -- val is never re-derived and never moved
    ref = args.dataset[0]
    val_stems = stems(os.path.join(ref, "images", "val"))
    train_stems = stems(os.path.join(ref, "images", "train"))
    if not val_stems or not train_stems:
        raise SystemExit(f"{ref} has no images/train + images/val")
    val_days = days_of(val_stems, windows)
    print(f"{ref}: {len(train_stems)} train / {len(val_stems)} val windows, "
          f"val spans {len(val_days)} station-day(s) -- excluded")

    pool_w = windows[~windows.date.astype(str).isin(val_days) &
                     windows.stem.isin(train_stems)]
    pool_b = boxes[boxes.stem.isin(set(pool_w.stem))]
    test_days = choose_val_days(pool_w, pool_b, dict(zip(CLASSES, args.test_boxes)))
    assert not (test_days & val_days), "test day also in val -- would leak"

    test_stems = set(pool_w[pool_w.date.astype(str).isin(map(str, test_days))].stem)
    kept_b = pool_b[pool_b.stem.isin(test_stems)]
    left_b = pool_b[~pool_b.stem.isin(test_stems)]
    print(f"\ntest: {len(test_stems)} windows, {len(kept_b)} boxes "
          f"({dict(kept_b.type.value_counts())})")
    print(f"train after: {len(pool_w) - len(test_stems)} windows, {len(left_b)} boxes "
          f"({dict(left_b.type.value_counts())})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(sorted(test_stems)) + "\n")
    print(f"wrote {args.out}")

    if not args.apply:
        print("(dry run -- pass --apply to move the files)")
        return
    for d in args.dataset:
        n = move_split(d, test_stems, "train", "test")
        add_test_key(d)
        print(f"  {d}: moved {n} windows to test")


def demo():
    """The two pieces that can silently corrupt a split."""
    w = pd.DataFrame({"stem": ["a1", "a2", "b1"], "date": [20210101, 20210101, 20210102]})
    assert days_of({"a1"}, w) == {"20210101"}
    assert days_of({"a1", "b1"}, w) == {"20210101", "20210102"}
    # a stem not in the table contributes no day, rather than a NaN day
    assert days_of({"zz"}, w) == set()
    # dates compare as strings everywhere, or an int day never matches a str day
    assert days_of({"a2"}, w) == {"20210101"} and "20210101" in days_of({"a2"}, w)

    import tempfile
    with tempfile.TemporaryDirectory() as t:
        for sub, ext in (("images", ".png"), ("labels", ".txt")):
            os.makedirs(os.path.join(t, sub, "train"))
            for s in ("x", "y"):
                open(os.path.join(t, sub, "train", s + ext), "w").close()
        assert move_split(t, {"x"}, "train", "test") == 1
        assert os.path.exists(os.path.join(t, "images", "test", "x.png"))
        assert os.path.exists(os.path.join(t, "labels", "test", "x.txt")), \
            "label must follow its image or the box is silently lost"
        assert not os.path.exists(os.path.join(t, "images", "train", "x.png"))
        assert os.path.exists(os.path.join(t, "images", "train", "y.png"))
        # a stem with no file is skipped, not an error
        assert move_split(t, {"nope"}, "train", "test") == 0

        open(os.path.join(t, "data.yaml"), "w").write(
            "path: /x\ntrain: images/train\nval: images/val\n")
        add_test_key(t)
        add_test_key(t)   # idempotent
        assert open(os.path.join(t, "data.yaml")).read().count("test:") == 1
    print("demo OK")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        main()
