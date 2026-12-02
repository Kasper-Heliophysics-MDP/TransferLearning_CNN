"""
evaluate.py

Report a trained detector two ways at once:

  (1) STANDARD CV METRICS -- AP@0.50 and AP@0.50:0.95, the numbers every
      detection paper prints, so results stay comparable and explainable.
      AP@0.30 is added alongside because our labels carry a known ~40s median
      timing error and the boxes are full-height, which makes IoU purely
      temporal: two equal-width intervals offset by d have IoU=(w-d)/(w+d), so
      IoU>=0.5 demands d <= w/3 -- only 10s for the 25th-percentile 30s burst.
      A ceiling analysis (see TRAINING_PLAN.md) puts the best achievable AP@0.50
      on this label set at ~0.485 and AP@0.95 at exactly 0.0.

  (2) OPERATIONAL METRICS -- what a burst-alert user actually needs, and what
      AP hides. AP collapses "missed the burst entirely" and "found it, 21s
      off" into the same zero. These separate them:
        detection rate  : fraction of true bursts with ANY sufficiently
                          overlapping prediction  -> how much is missed
        timing error    : for those, |predicted centre - true centre| in
                          seconds -> how precisely it is located
        false alarms/h  : predictions matching no cataloged burst -> how often
                          the user is bothered
      Note the false-alarm figure is an UPPER bound on real error: the Monstein
      catalog demonstrably omits real bursts (TRAINING_PLAN.md open question
      #8), so some "false alarms" are correct detections of unlisted events.

Usage:
    python detection/evaluate.py <weights> <data.yaml> [--imgsz 640] [--rect]
        [--conf 0.001] [--min-overlap 0.1]
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from ultralytics import YOLO

CLASSES = ["II", "III", "V"]


def load_gt(labels_dir: str) -> dict[str, list[tuple[int, float, float]]]:
    """{image stem: [(class, x0, x1), ...]} in normalized coords. Only the time
    axis is kept -- every box is full height, so y carries no information."""
    gt = {}
    for p in sorted(glob.glob(os.path.join(labels_dir, "*.txt"))):
        rows = []
        for line in open(p):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            cx, w = float(cx), float(w)
            rows.append((int(c), cx - w / 2, cx + w / 2))
        gt[os.path.basename(p)[:-4]] = rows
    return gt


def iou_1d(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def maxconf_collapse(rows: list[tuple], min_overlap: float = 0.1) -> list[tuple]:
    """Collapse each cluster of mutually-overlapping predictions to its single
    highest-confidence member.

    The detector's precision problem is not spurious bursts, it is ONE burst cut
    into several boxes at different offsets: 84% of predictions land on a real
    burst, each truth is touched by 3.2 predictions on average, and NMS will not
    merge them because the fragments overlap the truth from different sides
    rather than overlapping each other past its threshold. A confidence/NMS grid
    sweep only moved AP50 0.361 -> 0.390, which is what ruled out the duplicate
    hypothesis.

    Measured on v5_single (see the post-processing table earlier in
    PHASE1_RESULTS.md), against the alternatives on the same clusters:

        raw     818 boxes  recall 72%  precision 20%  F1 0.311
        union   232 boxes  recall 44%  precision 42%  F1 0.430
        wbf     232 boxes  recall 46%  precision 45%  F1 0.456
        maxconf 232 boxes  recall 53%  precision 51%  F1 0.522   <-- this

    The ordering carries the reason: union and weighted averaging both fold the
    badly-placed fragments INTO the answer, while maxconf discards them. One box
    per cluster is usually well placed; the rest are noise and should not get a
    vote.

    Note the raw 72% recall is "a cluster of three counted as a hit if any one
    matched". maxconf's 53% is the honest single-answer number, so switching
    this on makes recall look worse while making the system better.

    Clustering is single-linkage on IoU >= `min_overlap`: A and C join the same
    cluster through B even if they do not touch each other.
    """
    if not rows:
        return rows
    order = sorted(range(len(rows)), key=lambda i: -rows[i][1])   # conf desc
    kept: list[tuple] = []
    claimed: list[list[int]] = []            # index groups already represented
    assigned: dict[int, int] = {}
    for i in order:
        _, _, p0, p1 = rows[i]
        target = None
        for ci, members in enumerate(claimed):
            if any(iou_1d(p0, p1, rows[m][2], rows[m][3]) >= min_overlap for m in members):
                target = ci
                break
        if target is None:
            claimed.append([i])
            assigned[i] = len(claimed) - 1
            kept.append(rows[i])             # first seen in a cluster = highest conf
        else:
            claimed[target].append(i)
    return kept


def average_precision(matched: list[int], confs: list[float], n_gt: int) -> float:
    """All-point-interpolated AP (the COCO/VOC2010 convention ultralytics uses)."""
    if n_gt == 0 or not confs:
        return float("nan") if n_gt == 0 else 0.0
    order = np.argsort(-np.asarray(confs))
    tp = np.asarray(matched, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    # make precision monotonically decreasing, then integrate over recall
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rec = np.concatenate(([0.0], rec))
    prec = np.concatenate(([prec[0] if len(prec) else 1.0], prec))
    return float(np.sum(np.diff(rec) * prec[1:]))


def confusion(gt: dict, preds: dict, min_overlap: float, n_classes: int):
    """Class confusion over boxes matched WITHOUT regard to class.

    Detection and classification have to be scored separately or they mask each
    other: a burst that was found but typed wrong is a classification error, and
    counting it as a miss would make a 3-class model look worse at detection
    than a 1-class one trained on the same boxes. So the match here ignores
    class entirely (highest-confidence prediction claims the best-overlapping
    unused truth at IoU >= min_overlap), and only then is (true, predicted)
    tallied.

    Returns (matrix, missed) where matrix[t][p] counts truths of class t that a
    prediction of class p claimed, and missed[t] counts truths nothing claimed.
    missed is kept out of the matrix on purpose -- mixing "never found" into a
    classification table is what makes such tables unreadable.
    """
    mat = [[0] * n_classes for _ in range(n_classes)]
    missed = [0] * n_classes
    for stem, g_rows in gt.items():
        p_rows = sorted(preds.get(stem, []), key=lambda r: -r[1])
        used = set()
        for pc, _, p0, p1 in p_rows:
            best, bi = 0.0, -1
            for k, (gc, x0, x1) in enumerate(g_rows):
                if k in used:
                    continue
                v = iou_1d(p0, p1, x0, x1)
                if v > best:
                    best, bi = v, k
            if best >= min_overlap and bi >= 0:
                used.add(bi)
                mat[g_rows[bi][0]][pc] += 1
        for k, (gc, _, _) in enumerate(g_rows):
            if k not in used:
                missed[gc] += 1
    return mat, missed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("data")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--rect", action="store_true")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=None,
                    help="NMS IoU threshold. Default None leaves ultralytics' own "
                         "predict default (0.5 as of 8.4.x) untouched, so previously "
                         "reported AP numbers stay reproducible -- do not hard-code a "
                         "value here. Bursts rarely overlap in time (36 of 43 "
                         "within-window label pairs in val do not overlap at all), so "
                         "a lower value such as 0.3 suppresses the duplicate boxes the "
                         "model emits on a single burst. See detection/INFERENCE.md.")
    ap.add_argument("--min-overlap", type=float, default=0.1,
                    help="minimum IoU for the operational 'detected' test -- not the AP "
                         "threshold. Guards against a box that merely grazes the truth.")
    ap.add_argument("--class-agnostic", action="store_true",
                    help="score DETECTION+LOCALIZATION only: collapse II/III/V into one 'burst' "
                         "class so a correctly found burst is not penalised for getting the type "
                         "wrong. This is the primary objective -- Arecibo has 1614 Type III but "
                         "only 53 II and 27 V, so classification is data-limited in a way "
                         "detection is not, and mixing the two hides how well the detector "
                         "actually finds bursts. Per-class numbers are still reported separately.")
    ap.add_argument("--maxconf", action="store_true",
                    help="collapse each overlapping cluster of predictions to its highest-"
                         "confidence box before scoring (see maxconf_collapse). This is the "
                         "deployable read: F1 0.311 -> 0.522 on v5_single. OFF by default so "
                         "every number recorded before 2026-08-14 stays comparable -- when "
                         "quoting a maxconf figure, say so, the two are far apart.")
    ap.add_argument("--confusion", action="store_true",
                    help="print a true-class x predicted-class matrix over boxes matched "
                         "class-agnostically at IoU >= --min-overlap, plus per-class "
                         "classification recall and macro accuracy. This is THE metric that "
                         "decides a 3-class detector (Option 1) against a separate crop "
                         "classifier (Option 2), because it separates 'found the burst' from "
                         "'got the type right'. Meaningless with --class-agnostic, which "
                         "throws the types away.")
    ap.add_argument("--split", default="val",
                    help="which split to score. 'val' is the tuning split and has "
                         "now scored many configurations, so it reports optimistically; "
                         "'test' is the held-out split (detection/choose_test_days.py) "
                         "and should be read ONCE, at the end.")
    ap.add_argument("--window-s", type=float, default=900.0,
                    help="physical duration of one window, for converting normalized "
                         "offsets to seconds and counting false alarms per hour")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(args.data))
    gt = load_gt(os.path.join(root, "labels", args.split))
    classes = CLASSES
    if args.class_agnostic:
        classes = ["burst"]
        gt = {k: [(0, a, b) for _, a, b in v] for k, v in gt.items()}
    images = sorted(glob.glob(os.path.join(root, "images", args.split, "*.png")))
    if not images:
        raise SystemExit(f"no images under {root}/images/{args.split}")
    print(f"{len(images)} {args.split} images, "
          f"{sum(len(v) for v in gt.values())} ground-truth boxes")

    model = YOLO(args.weights)
    # only pass iou when asked, so the library default is preserved exactly
    nms_kw = {} if args.nms_iou is None else {"iou": args.nms_iou}
    preds = {}
    for i in range(0, len(images), 32):
        batch = images[i:i + 32]
        for path, res in zip(batch, model.predict(batch, conf=args.conf, imgsz=args.imgsz,
                                                   rect=args.rect, verbose=False,
                                                   **nms_kw)):
            rows = []
            for b in res.boxes:
                x1, _, x2, _ = b.xyxyn[0].tolist()
                rows.append((0 if args.class_agnostic else int(b.cls), float(b.conf), x1, x2))
            preds[os.path.basename(path)[:-4]] = rows

    n_raw = sum(len(v) for v in preds.values())
    if args.maxconf:
        preds = {k: maxconf_collapse(v, args.min_overlap) for k, v in preds.items()}
        n_kept = sum(len(v) for v in preds.values())
        print(f"maxconf ON: {n_raw} raw predictions -> {n_kept} after collapsing clusters")
    else:
        print(f"maxconf off: {n_raw} raw predictions (pass --maxconf for the deployable read)")

    # ---- standard AP at several thresholds -------------------------------
    print(f"\n{'class':6s} {'n_gt':>5s} | {'AP@0.30':>8s} {'AP@0.50':>8s} {'AP@0.75':>8s}")
    for ci, cname in enumerate(classes):
        n_gt = sum(1 for v in gt.values() for c, *_ in v if c == ci)
        line = f"{cname:6s} {n_gt:5d} |"
        for thr in (0.30, 0.50, 0.75):
            matched, confs = [], []
            for stem, rows in preds.items():
                g = [(x0, x1) for c, x0, x1 in gt.get(stem, []) if c == ci]
                used = set()
                for c, cf, p0, p1 in sorted([r for r in rows if r[0] == ci], key=lambda r: -r[1]):
                    best, bi = 0.0, -1
                    for k, (x0, x1) in enumerate(g):
                        if k in used:
                            continue
                        v = iou_1d(p0, p1, x0, x1)
                        if v > best:
                            best, bi = v, k
                    hit = best >= thr
                    if hit:
                        used.add(bi)
                    matched.append(int(hit)); confs.append(cf)
            line += f" {average_precision(matched, confs, n_gt):8.3f}"
        print(line)

    # ---- precision / recall / F1 at IoU>=0.5 -----------------------------
    # AP integrates over the confidence sweep and so hides what maxconf does:
    # it trades recall for precision at a FIXED operating point. Without this
    # block the whole point of --maxconf is invisible in the output.
    print(f"\nsingle operating point (conf>={args.conf}, greedy match at IoU>=0.50):")
    print(f"{'class':6s} {'n_gt':>5s} {'n_pred':>7s} {'recall':>7s} {'prec':>7s} {'F1':>7s}")
    for ci, cname in enumerate(classes):
        n_gt = tp = n_pred = 0
        for stem, g_rows in gt.items():
            g = [(x0, x1) for c, x0, x1 in g_rows if c == ci]
            p = sorted([r for r in preds.get(stem, []) if r[0] == ci], key=lambda r: -r[1])
            n_gt += len(g); n_pred += len(p)
            used = set()
            for _, _, p0, p1 in p:
                best, bi = 0.0, -1
                for k, (x0, x1) in enumerate(g):
                    if k in used:
                        continue
                    v = iou_1d(p0, p1, x0, x1)
                    if v > best:
                        best, bi = v, k
                if best >= 0.50:
                    used.add(bi); tp += 1
        rec = tp / max(n_gt, 1); prec = tp / max(n_pred, 1)
        f1 = 2 * rec * prec / max(rec + prec, 1e-12)
        print(f"{cname:6s} {n_gt:5d} {n_pred:7d} {rec*100:6.0f}% {prec*100:6.0f}% {f1:7.3f}")

    # ---- operational metrics --------------------------------------------
    print(f"\noperational view (conf>={args.conf}, 'detected' = IoU >= {args.min_overlap}):")
    print(f"{'class':6s} {'n_gt':>5s} {'detected':>9s} {'|Δt| median':>12s} {'|Δt| p80':>9s}")
    total_fa = 0
    for ci, cname in enumerate(classes):
        n_gt = det = 0; offs = []
        for stem, g_rows in gt.items():
            g = [(x0, x1) for c, x0, x1 in g_rows if c == ci]
            p = sorted([r for r in preds.get(stem, []) if r[0] == ci], key=lambda r: -r[1])
            n_gt += len(g)
            for x0, x1 in g:
                best, bp = 0.0, None
                for c, cf, p0, p1 in p:
                    v = iou_1d(p0, p1, x0, x1)
                    if v > best:
                        best, bp = v, (p0, p1)
                if best >= args.min_overlap:
                    det += 1
                    offs.append(abs((bp[0] + bp[1]) / 2 - (x0 + x1) / 2) * args.window_s)
        offs = np.array(offs) if offs else np.array([np.nan])
        print(f"{cname:6s} {n_gt:5d} {det/max(n_gt,1)*100:8.0f}% "
              f"{np.nanmedian(offs):11.1f}s {np.nanpercentile(offs,80):8.1f}s")

    for stem, rows in preds.items():
        g_all = gt.get(stem, [])
        for c, cf, p0, p1 in rows:
            if not any(iou_1d(p0, p1, x0, x1) >= args.min_overlap for cc, x0, x1 in g_all if cc == c):
                total_fa += 1
    hours = len(images) * args.window_s / 3600.0
    print(f"\nfalse alarms: {total_fa} over {hours:.1f} h of {args.split} data = {total_fa/hours:.2f}/h")
    print("  (upper bound -- the catalog omits real bursts, so some are correct detections)")

    # ---- class confusion -------------------------------------------------
    if args.confusion:
        if args.class_agnostic:
            print("\n--confusion ignored: --class-agnostic already discarded the types")
        else:
            mat, missed = confusion(gt, preds, args.min_overlap, len(classes))
            print(f"\nclass confusion (matched class-agnostically at IoU >= {args.min_overlap}):")
            hdr = "true\\pred"
            print(f"{hdr:>10s} " + " ".join(f"{c:>6s}" for c in classes)
                  + f" {'missed':>7s} {'cls-rec':>8s}")
            accs = []
            for ti, tname in enumerate(classes):
                row_matched = sum(mat[ti])
                correct = mat[ti][ti]
                # recall among FOUND boxes: the classifier is not charged for
                # what the detector never located
                acc = correct / row_matched if row_matched else float("nan")
                accs.append(acc)
                print(f"{tname:>10s} " + " ".join(f"{mat[ti][p]:6d}" for p in range(len(classes)))
                      + f" {missed[ti]:7d} "
                      + (f"{acc*100:7.0f}%" if row_matched else "      --"))
            valid = [a for a in accs if a == a]
            tot_m = sum(sum(r) for r in mat)
            tot_c = sum(mat[i][i] for i in range(len(classes)))
            print(f"  macro class accuracy (over found boxes): "
                  f"{sum(valid)/len(valid)*100:.1f}%" if valid else "  macro: n/a")
            print(f"  micro: {tot_c}/{tot_m} = {tot_c/max(tot_m,1)*100:.1f}%  "
                  f"| {sum(missed)} truth box(es) never found")


def demo():
    """Self-check on confusion(), the only new logic here."""
    # ground truth fed back in as perfect predictions -> diagonal, nothing missed
    gt = {"a": [(0, 0.1, 0.2), (1, 0.5, 0.7)], "b": [(2, 0.3, 0.4)]}
    preds = {k: [(c, 0.9, x0, x1) for c, x0, x1 in v] for k, v in gt.items()}
    mat, missed = confusion(gt, preds, 0.1, 3)
    assert mat == [[1, 0, 0], [0, 1, 0], [0, 0, 1]], mat
    assert missed == [0, 0, 0], missed

    # a found-but-mistyped box is confusion, NOT a miss -- the distinction the
    # whole flag exists for
    preds = {"a": [(1, 0.9, 0.1, 0.2)], "b": []}
    mat, missed = confusion({"a": [(0, 0.1, 0.2)], "b": []}, preds, 0.1, 3)
    assert mat[0][1] == 1 and sum(missed) == 0, (mat, missed)

    # a box that does not overlap is a miss, not a misclassification
    mat, missed = confusion({"a": [(0, 0.1, 0.2)]}, {"a": [(0, 0.9, 0.8, 0.9)]}, 0.1, 3)
    assert mat == [[0] * 3] * 3 and missed == [1, 0, 0], (mat, missed)

    # two predictions, one truth: the higher-confidence one claims it, the
    # other must not double-count against a second (nonexistent) truth
    mat, missed = confusion({"a": [(1, 0.4, 0.6)]},
                            {"a": [(1, 0.9, 0.4, 0.6), (2, 0.5, 0.41, 0.59)]}, 0.1, 3)
    assert mat[1][1] == 1 and mat[1][2] == 0 and missed == [0, 0, 0], (mat, missed)

    print("demo OK")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        main()
