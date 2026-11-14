"""
oversample_rare.py

Duplicate the training windows that carry a rare class, to even out class
frequency. Hardlinks, so it costs no disk.

WHY: the 3-class detector's Type V errors are almost all V->III (7, 2, 7 across
seeds, RESULTS.md section 7) against 462 Type III training boxes vs 42 Type V.
That is an imbalance signature, not a hard-example signature -- the model is
paying almost no loss for calling a V a III. ultralytics exposes no per-class
loss weight, so the lever available is sampling frequency.

HOW MUCH: a window is duplicated to bring its rarest class up towards the
commonest, capped by --max-factor. Full balance for Type V would need ~11x,
which means seeing the same ~40 windows eleven times an epoch; that trades
class bias for memorisation of those specific windows. The cap is the knob,
and 4 is a starting point, not a derived optimum -- it is worth sweeping.

ONLY THE TRAIN SPLIT IS TOUCHED. Duplicating val or test windows would reweight
the metric itself, which is a different (and wrong) thing to do.

    python detection/oversample_rare.py /tmp/data/yolo_multi_assa --max-factor 4

    python detection/oversample_rare.py --demo
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter


def box_classes(label_path: str) -> list[int]:
    """One entry per BOX, not per class -- the imbalance that matters is in the
    loss, which is summed over boxes, so a window holding five Type III boxes
    contributes five."""
    with open(label_path) as fh:
        return [int(line.split()[0]) for line in fh if line.strip()]


def plan(dataset: str, max_factor: int) -> tuple[dict[str, int], Counter]:
    """{stem: extra copies} plus the class box counts it was computed from."""
    ldir = os.path.join(dataset, "labels", "train")
    per_stem, counts = {}, Counter()
    for f in sorted(os.listdir(ldir)):
        # skip copies a previous run made, or their boxes count twice and the
        # factors shrink on every re-run
        if not f.endswith(".txt") or "__dup" in f:
            continue
        cls = box_classes(os.path.join(ldir, f))
        if cls:
            per_stem[os.path.splitext(f)[0]] = set(cls)
            counts.update(cls)
    if not counts:
        return {}, counts
    top = max(counts.values())
    # factor for a window = what its RAREST class needs, capped
    factor = {c: min(max_factor, max(1, round(top / n))) for c, n in counts.items()}
    extra = {}
    for stem, cls in per_stem.items():
        f = max(factor[c] for c in cls)
        if f > 1:
            extra[stem] = f - 1
    return extra, counts


def apply(dataset: str, extra: dict[str, int]) -> int:
    n = 0
    for stem, k in extra.items():
        for i in range(1, k + 1):
            for sub, ext in (("images", ".png"), ("labels", ".txt")):
                src = os.path.join(dataset, sub, "train", stem + ext)
                dst = os.path.join(dataset, sub, "train", f"{stem}__dup{i}{ext}")
                if os.path.exists(src) and not os.path.exists(dst):
                    os.link(src, dst)
                    n += ext == ".png"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--max-factor", type=int, default=4)
    args = ap.parse_args()

    extra, counts = plan(args.dataset, args.max_factor)
    print(f"train boxes per class: {dict(sorted(counts.items()))}")
    print(f"{len(extra)} window(s) duplicated, {sum(extra.values())} extra copies "
          f"(cap {args.max_factor}x)")
    n = apply(args.dataset, extra)
    print(f"linked {n} extra images")
    after = Counter()
    ldir = os.path.join(args.dataset, "labels", "train")
    for f in os.listdir(ldir):
        if f.endswith(".txt"):
            after.update(box_classes(os.path.join(ldir, f)))
    print(f"train boxes per class after: {dict(sorted(after.items()))}")


def demo():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(t, sub, "train"))

        def write(stem, classes):
            open(os.path.join(t, "images", "train", stem + ".png"), "w").close()
            with open(os.path.join(t, "labels", "train", stem + ".txt"), "w") as fh:
                for c in classes:
                    fh.write(f"{c} 0.5 0.5 0.1 1.0\n")

        for i in range(8):
            write(f"common{i}", [1])          # 8 boxes of class 1
        write("rare", [2])                    # 1 box of class 2 -> needs 8x
        write("mixed", [1, 2])
        write("empty", [])                    # a negative: never duplicated

        write("many3", [1, 1, 1])      # boxes, not windows: this is 3 of class 1
        extra, counts = plan(t, max_factor=4)
        assert counts == Counter({1: 12, 2: 2}), counts
        assert "empty" not in extra, "negatives must not be oversampled"
        assert extra["rare"] == 3, extra          # capped at 4x -> 3 extra
        assert extra["mixed"] == 3, extra         # rarest class in the window wins
        assert all(not k.startswith("common") for k in extra), extra
        assert "many3" not in extra, extra

        assert apply(t, extra) == 6
        got = sorted(os.listdir(os.path.join(t, "images", "train")))
        assert "rare__dup3.png" in got and "rare__dup4.png" not in got, got
        # the label must be linked too, or the duplicate trains as a negative
        assert os.path.exists(os.path.join(t, "labels", "train", "rare__dup1.txt"))
        assert apply(t, extra) == 0, "re-running must not pile up more copies"
        # and a re-plan must ignore those copies rather than count them as data
        assert plan(t, max_factor=4)[1] == counts, "dup files leaked into the counts"
        # max_factor=1 disables it entirely
        assert plan(t, max_factor=1)[0] == {}
    print("demo OK")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        main()
