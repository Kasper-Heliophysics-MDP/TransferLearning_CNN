# Running the model on images

How to get a prediction out of a trained checkpoint: what the model will and
will not accept as input, what the output means, and how to look at it.

Nothing here needs a GPU or Great Lakes. Inference is ~0.3 s/image on a laptop
CPU. Only training needs the cluster.

---

## 1. Setup (once)

    python3 -m venv .venv
    .venv/bin/pip install ultralytics

`.venv/` is gitignored. Do **not** use `detection/requirements-greatlakes.txt`
for this -- those are `+cu132` CUDA pins that will not resolve off the cluster.

Get a checkpoint. They are not in the repo (`*.pt` is gitignored). The archive
of record is on turbo:

    /nfs/turbo/coe-akhavant/sunrise/models/runs/<run>/weights/best.pt

Copy one down, e.g.

    scp greatlakes:/nfs/turbo/coe-akhavant/sunrise/models/runs/yolo_multi_assa_s0/weights/best.pt \
        checkpoints/yolo_multi_assa_s0_best.pt

`yolo_multi_assa_s0` is the 3-class detector (II / III / V). `yolo_single_assa_*`
is the 1-class detector that only answers "is a burst present".

---

## 2. One image

    .venv/bin/yolo predict model=checkpoints/yolo_multi_assa_s0_best.pt \
      source=detection/sample_windows/V/win-Arecibo-Observatory-20220415-130001.png \
      conf=0.05 iou=0.3 save=True

Prints something like `2 Vs, 2 IIIs` or `(no detections)`, and writes an
annotated copy under `runs/detect/predict/`.

Nine ready-made example windows, three per burst type, live in
`detection/sample_windows/` with their labels and a README.

In Python:

    from ultralytics import YOLO
    m = YOLO("checkpoints/yolo_multi_assa_s0_best.pt")
    r = m.predict("path/to/window.png", conf=0.05, iou=0.3)[0]
    for c, cf, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xywhn):
        cx, w = float(b[0]), float(b[2])
        print(m.names[int(c)], f"{float(cf):.2f}",
              f"{(cx - w/2) * 900:.0f}s - {(cx + w/2) * 900:.0f}s into the window")

Class indices `{0: II, 1: III, 2: V}` are baked into the checkpoint, so
predictions come back as type names.

---

## 3. What the input must look like

The model was trained on 15-minute windows rendered by
`build_yolo_dataset.render_png`, and it is **not** robust to departures from
that. Measured on three windows re-rendered eight ways:

| rendering | II | III | V |
|---|---|---|---|
| correct pipeline, 640 grey | 0.99 | 0.40 | 0.85 |
| colormap applied | nothing | nothing | nothing |
| inverted (dark burst on light) | 0.37 | nothing | nothing |
| no per-row median subtraction | 0.99 | 0.46 | 0.10 |
| no percentile clipping | 0.99 | 0.42 | mistyped III |
| rendered at 320 / 1280 square | 0.98 / 0.99 | 0.43 / 0.38 | 0.85 / 0.86 |
| native 200x3600 shape, no resize | nothing | nothing | nothing |

Three hard requirements:

* **Grayscale.** Any colormap drops the model to zero detections.
* **Bright burst on a dark background.** Inverting destroys III and V entirely.
* **A square-ish reshape.** The native window is 200 freq x 3600 time (18:1).
  Fed at that shape, ultralytics letterboxes it and the burst collapses into a
  ~35 px band between two slabs of padding -- zero detections. Any square size
  works (320/640/1280 score the same; ultralytics rescales to 640 internally).

Two softer ones: per-row median subtraction and percentile clipping barely
matter for II and III, but Type V falls apart without them. Run the full
pipeline if you care about V.

**Wrong preprocessing returns no detections, never an error.** It looks exactly
like a clean sky. If a batch comes back suspiciously empty, check the rendering
before concluding anything about the data.

To go from a raw window array to a valid input:

    import numpy as np, cv2
    from detection.build_yolo_dataset import render_png
    img = render_png(np.load("win-....npy"), (640, 640))   # uint8 HxW, grayscale
    r = m.predict(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), conf=0.05, iou=0.3)[0]

---

## 4. Reading the output

Every box is **full frequency height by design** -- bursts span the whole band,
so the model only ever decides *when*, not *where*. A box is really a time
interval. Convert a normalised box to seconds from the window start:

    onset  = (cx - w/2) * 900
    offset = (cx + w/2) * 900

and to wall-clock by adding that to the timestamp in the filename
(`win-<station>-<YYYYMMDD>-<HHMMSS>`).

### Two thresholds, and what they do

`conf=0.05` is the operating point every number in `RESULTS.md` uses, **not**
ultralytics' 0.25 default. Quote 0.05 or say which you used.

`iou=0.3` is the NMS threshold. ultralytics defaults to **0.5 for predict**
(0.7 is the `val` default -- see `ultralytics/cfg/default.yaml`), which leaves
several boxes on a single burst. One real window produced four Type II boxes
(0.99, 0.81, 0.72, 0.36) for one labelled burst at the 0.5 default, eight at
0.7, and three at 0.3.

Real bursts are separated in time -- of 43 within-window ground-truth box pairs
in val, 36 do not overlap at all, and the 3 overlapping at IoU >= 0.5 are
cross-class II+V co-occurrences that class-aware NMS keeps regardless. That
makes hard suppression *plausible*, but it is not free. Measured over all 783
val windows (249 GT boxes, `conf=0.05`, class-correct match at IoU >= 0.5):

| NMS iou | boxes | boxes/GT | recall | precision | F1 |
|---|---|---|---|---|---|
| 0.70 | 851 | 3.42 | 73.5% | 21.5% | 0.333 |
| 0.50 (predict default) | 564 | 2.27 | 73.1% | 32.3% | 0.448 |
| **0.30 (used here)** | 434 | 1.74 | **69.1%** | 39.6% | 0.504 |
| 0.20 | 376 | 1.51 | 65.5% | 43.4% | 0.522 |
| 0.10 | 319 | 1.28 | 62.7% | 48.9% | 0.549 |

So 0.3 roughly halves the box count (2.27 -> 1.74 per true burst) and nearly
doubles precision, but **costs 4 points of recall** against the 0.5 default.
The lost detections are cases where a worse-localised box outscored the good
one and suppressed it -- NMS keeps the highest-confidence box, not the most
accurate, and those are often not the same (see below).

Pick by what you are doing. For eyeballing predictions, 0.3 is the better
trade. For building a burst catalogue, where a missed burst costs more than a
spurious box, stay at the default or go higher. F1 keeps rising all the way to
0.1, but that is an artefact of the very low `conf=0.05`; do not read it as
"lower is better" without choosing `conf` jointly.

The number of windows with a false alarm is 15 at every threshold -- NMS only
removes extra boxes inside windows already flagged, never silences a window.


`evaluate.py` deliberately passes no `iou` at all unless you give it
`--nms-iou`, so the library default is preserved exactly and previously
reported AP numbers stay reproducible. Hard-coding a value there would silently
move every published number.

### Confidence is not accuracy

In the four-box example above, the **0.36** box had the most accurate onset
(1 s error) and the **0.99** box was the sloppiest (147 s early). The model is
scored on overlap, and an over-wide box still clears IoU 0.5, so nothing pushes
it to tighten edges. NMS picks the highest-confidence box and discards the
rest; it does not merge or shrink them. Do not read high confidence as precise
timing.

---

## 5. Looking at predictions

The annotated JPG from `yolo predict` is close to useless on this data: every
box is full height, so several predictions nest inside each other and cannot be
told apart. Use instead:

    .venv/bin/python detection/show_spans.py detection/sample_windows/II/win-Arecibo-Observatory-20220331-182959.png

It writes `detection/runs/demo/spans_<stem>.png`: the spectrogram on top, and
below it one labelled horizontal bar per box with wall-clock times, so you can
check each predicted span against where the bright streaks actually are. Ground
truth is drawn in green if a `.txt` sits beside the `.png`.

Other viewers in this directory:

* `inspect_predictions.py` -- grid of GT vs prediction overlays across a split
* `inspect_false_positives.py` -- highest-confidence detections on empty windows

---

## 6. Scoring a whole split

    .venv/bin/python detection/evaluate.py \
      checkpoints/yolo_multi_assa_s0_best.pt data/yolo_multi_assa \
      --split val --conf 0.05 --class-agnostic

`--class-agnostic` collapses II/III/V to one class, which separates detection
skill from typing skill.

Two traps:

* **Only `_ts_` runs have a real test set.** Runs without `_ts` were trained
  before `detection/test_stems.txt` existed, so all 561 test windows were in
  their training data. Scoring those on `--split test` measures memorisation.
* **The test split has never been read.** It is worth exactly one honest
  number. Spend it once, at the end.
