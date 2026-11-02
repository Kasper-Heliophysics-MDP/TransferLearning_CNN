# Add burst-type classification (two ways) + fine-tune the existing detector

## Context

The pipeline today is a **single-class** YOLOv8 detector: `build_yolo_dataset.py --single-class`
collapses II/III/V into one `burst` class and `evaluate.py --class-agnostic` scores it that way.
That was the right call at 237 boxes, but the project now has 1,894 Arecibo + 2,442 ASSA +
126 gap boxes, and `PHASE1_RESULTS.md:360-369` already recorded that at 570 training boxes the
3-class model matched single-class on detection (92% vs 88%) and localisation (6.2s vs 7.8s)
while also giving a usable Type III classifier. Its own conclusion was "主线走 multi".

Goal: get per-box burst type (II/III/V) two ways and compare them head to head —
**Option 1** a 3-class detector (classification inside the detector), **Option 2** a separate
`yolov8-cls` classifier on box crops, initialised from the detector's backbone — and fine-tune
the existing weights, first on e-Callisto (better/more labels) then onto the own station.

Decisions already made: per-box burst type (not per-window, no FP class); fine-tune e-Callisto
first then own station; must run on both a Mac (no CUDA) and a GPU.

## Phase 0 — restore the inputs (blocking)

Nothing can run until this is done. `data/` is currently 4.3 MB of CSVs only; there is no
`.npy` array and no `.pt` weight file anywhere under `Sem3/MDP`.

1. Copy from the external drive:
   - `data/ecallisto/windows/win-*.npy` (6,609 windows), `data/ecallisto/windows_assa/win-*.npy`
     (8,687), `data/burst_data/own_windows/win-*.npy` (62). ~4.5 GB total per `.gitignore`.
   - the trained weights (`best.pt` for the `v5_single` run, and `v5_multi` if it survived).
     Put them somewhere stable, e.g. `weights/v5_single.pt`, `weights/v5_multi.pt`.
2. Verify before trusting anything:
   ```bash
   ls data/ecallisto/windows/win-*.npy | wc -l          # expect 6609
   python -c "import numpy as np; a=np.load('data/ecallisto/windows/<one>.npy'); print(a.shape, a.dtype)"
   # expect ~(200, 3600) uint8
   python detection/evaluate.py weights/v5_single.pt <old data.yaml> \
       --imgsz 640 --conf 0.05 --class-agnostic --maxconf      # no --rect
   ```
   The last command must reproduce the recorded baseline (AP@0.50 ≈ 0.36–0.42, detection 88–93%,
   F1 0.52–0.57 with `--maxconf`). **If it does not reproduce, stop and fix that first** — every
   comparison below is against these numbers.

   **Fix the eval protocol now and never vary it:** `--imgsz 640 --conf 0.05`, no `--rect`. That
   is what the overnight batch used, and `--rect` alone moves AP@0.50 from 0.176 to 0.203 on
   identical weights. Also note the yolo8 val split (243 val boxes / 648 train) is not comparable
   to the v5 split (570 train) — pick one val set for the whole comparison.
3. If the weights are gone, the single-class detector has to be retrained from COCO first
   (`detection/train_yolo.py <data.yaml> --model yolov8s.pt`), which makes Phase 0 a GPU job.

## Device handling (Mac and GPU from one command)

`train_yolo.py` hardcodes `--device 0` (`detection/train_yolo.py:43`) and `evaluate.py` takes no
device at all. Change the default to auto-detect rather than passing `--device` by hand everywhere:

```python
# detection/train_yolo.py — replace default="0"
ap.add_argument("--device", default=None,
                help="None = auto: cuda if available, else mps on Apple silicon, else cpu")
...
if args.device is None:
    import torch
    args.device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
```

Mac profile for every command below: `--model yolov8n.pt --batch 8 --imgsz 416 --workers 2`
and a tenth of the epochs. **Mac runs are smoke tests only** — they prove the path runs, never
that a change helps. `σ(AP@0.50) = 0.018` across seeds (`RESULTS.md:40-47`), so any arm you
intend to believe needs ≥3 seeds on the GPU.

## Phase 1 — Option 1: the 3-class detector

### 1a. Build the 3-class dataset

`CLASSES = ["II", "III", "V"]` already exists (`detection/build_yolo_dataset.py:46`) and the
builder writes 3-class `data.yaml` when `--single-class` is omitted
(`build_yolo_dataset.py:507-512`). No code change needed for the base build:

```bash
python detection/build_yolo_dataset.py data/ecallisto/windows data/yolo_multi \
    --val-boxes 20 180 20 --train-source clean --drop-contaminated-negatives \
    --contaminated-negatives-scope train --gap-boxes data/ecallisto/windows/gap_boxes.csv
```

The rare classes are the whole problem, so the build must pull in ASSA, which holds most of the
clean II and V (102 usable II, 45 usable V, vs Arecibo's 82 and 30):

- Merge Arecibo + ASSA window dirs with the existing `detection/merge_window_dirs.py`, then
  build from the merged dir with `--stations` (`build_yolo_dataset.py:392`) as needed.
- Keep ASSA's 2,265 unreviewed Type III **out of train** (`--train-source clean` handles this;
  `RESULTS.md:310` flags them as unreviewed). Otherwise Type III noise swamps the gain.
- Clean-box budget after merging: **II 185, III 831, V 75**. That is 3.5× the 237 boxes the
  original unstable 3-class run used, and the reason to retry it.

### 1b. Fine-tune, don't restart

Two arms, both via the existing two-stage script:

```bash
# arm A: fine-tune from the single-class detector (cls head reinitialises, nc 1 -> 3)
python detection/train_yolo.py data/yolo_multi/data.yaml --name multi_ft \
    --model weights/v5_single.pt --optimizer AdamW \
    --freeze-epochs 10 --lr0-stage1 1e-3 --lr0-stage2 1e-5 --epochs 40 --patience 10

# arm B: control, straight from COCO
python detection/train_yolo.py data/yolo_multi/data.yaml --name multi_coco \
    --model yolov8s.pt --optimizer AdamW --epochs 40 --patience 10
```

Two traps, both already documented in the repo:
- **`--optimizer AdamW` is mandatory.** With `auto`, ultralytics overrides `lr0` and your LR
  flags do nothing — this silently invalidated the 2026-08-14 batch (`train_yolo.py:60-66`).
  The script prints a warning; do not ignore it.
- Fine-tuning a 1-class checkpoint on 3 classes **discards the class-output layer** (shape
  mismatch) and reinitialises it. Backbone and neck still transfer. That is fine and is the
  point of arm A, but it means stage 1 (frozen backbone) genuinely matters here.
- Keep `fliplr/flipud/mosaic = 0` as the script already does (`train_yolo.py:97-99`).

### 1c. Make `evaluate.py` able to score classification

`evaluate.py` reports per-class AP, recall/precision/F1 and the operational view, and
`--class-agnostic` collapses the classes — but there is **no way to see II↔III↔V confusion**,
which is exactly what Option 1 vs Option 2 turns on. Add one flag that reuses the greedy
matching already in `main()` (`evaluate.py:222-245`):

```
--confusion   print a 3x3 true-class x predicted-class matrix over boxes matched
              class-agnostically at IoU >= --min-overlap, plus per-class
              classification recall and macro-averaged accuracy.
```

Roughly 25 lines: run the match with classes collapsed, then tally `(gt_cls, pred_cls)` on the
matched pairs. This keeps detection and classification separable — a burst found but mislabelled
shows up as confusion, not as a miss. **This same `--confusion` output is the metric Option 2 is
judged on**, so build it before Phase 2.

## Phase 2 — Option 2: crop classifier on top of the single-class detector

### 2a. Export crops (new script, ~70 lines)

New `detection/export_crops.py`, reusing the existing rendering so crops and detector input are
photometrically identical:

- Reuse **`render_png(arr, size_hw)`** (`build_yolo_dataset.py:169`): per-row median subtraction,
  1st/99.5th-percentile clip, uint8, `cv2.INTER_AREA` resize. Import it, do not reimplement it.
- Reuse **`choose_val_days()`** (`build_yolo_dataset.py:245`) and `clean_positive_windows()` (line 237) — or simply read the val
  stems out of the already-built `data/yolo_multi/images/val/`. **Crops must inherit the
  detector's station-day split.** A random crop split leaks: two boxes from one window would land
  on both sides.
- Crop geometry: every box is full height, so a crop is `arr[:, box_start_col:box_end_col]`
  (labels are written as `cls cx 0.5 bw 1.0`, `build_yolo_dataset.py:496-499`). Add ±25% time
  context on each side so narrow bursts are not a few pixels wide, and resize to 224×224.
- Filter rows: drop `review_status == 'discard'` (267 Arecibo rows are still in `boxes.csv`),
  drop `time_source == 'zero_width_default'` (381 rows — a zero-width box is not a crop), and
  include `gap_boxes.csv`.
- Output: `data/crops/{train,val}/{II,III,V}/<stem>_<n>.png` — ultralytics' classification
  folder layout, no YAML needed.

Expected crop counts: **train ≈ II 150 / III 650 / V 60, val ≈ II 35 / III 180 / V 15.**

### 2b. Train, initialised from the detector's backbone

```python
from ultralytics import YOLO
m = YOLO("yolov8s-cls.yaml").load("weights/v5_single.pt")   # copies matching backbone layers
m.train(data="data/crops", imgsz=224, epochs=60, optimizer="AdamW", lr0=1e-4,
        fliplr=0.0, flipud=0.0, erasing=0.0, device=DEV)
```

- `yolov8-cls` shares backbone layers 0–8 with the detector, so `.load()` transfers
  spectrogram-trained features (it copies every name+shape match and skips the rest).
- Run a **control with `yolov8s-cls.pt`** (ImageNet init) in the same command shape. If the
  detector-initialised arm does not beat it, Option 2's whole premise is dead and you stop here.
- Keep flips off for the same reason as the detector: flipping reverses drift direction, which
  *is* the II/III/V cue.
- Handle the 11:1 imbalance by class-weighted loss or oversampling II/V, not by discarding III.

### 2c. Wire it in for the end-to-end read

`detection/inspect_predictions.py` already renders detector predictions — extend it (or a small
`--classifier <cls.pt>` flag on `evaluate.py`) to crop each predicted box and relabel it with the
classifier, then run the **same `--confusion`** report. This is the only number that compares the
two options fairly: same val windows, same detector boxes, same metric.

## Phase 3 — fine-tune onto the own station

Only after Phase 1/2 pick a winner on e-Callisto.

```bash
python detection/build_yolo_dataset.py data/burst_data/own_windows data/yolo_own \
    --single-class --val-boxes 0 15 0        # 3-class val is impossible here: 9 II, 2 V
python detection/train_yolo.py data/yolo_own/data.yaml --name own_ft \
    --model weights/<phase1-winner>.pt --optimizer AdamW \
    --freeze-epochs 10 --lr0-stage1 1e-4 --lr0-stage2 1e-5 --epochs 30 --patience 10
```

- `own_windows/boxes.csv` has a **different, smaller schema** (`file_name,source_event,type,
  box_start_col,box_end_col,clipped`): no `time_source`, no `review_status`, no time columns.
  `build_yolo_dataset.py` reads those columns, so expect to either add the missing columns as
  constants in a small adapter or guard the reads. Budget time for this; it is not a one-liner.
- **Mix in e-Callisto windows** (roughly 3:1) or the 65 boxes will overwrite everything learned.
- **Render raw, never denoised.** Denoising cut transfer from 77% to 40% (`RESULTS.md:243-250`).
- Keep the full-height frequency stretch. The physically correct rendering scores 14% vs 77%
  (`RESULTS.md:185-193`).
- Classification is **not** fine-tunable here (9 II, 2 V). Report own-station results as Type III
  detection only, and say so explicitly.

## Metrics and the baselines to beat

Report all of these every time; AP alone hides the operational behaviour.

| Metric | Source | Baseline to beat |
|---|---|---|
| AP@0.30 / 0.50 / 0.75, per class | `evaluate.py` | single-class `v5_single` 0.459 / **0.361** / — ; class-agnostic AP@0.50 0.402 (σ 0.018), best seed 0.417 |
| Detection rate (IoU ≥ `--min-overlap`) | `evaluate.py` operational view | **92%** Type III (4-seed mean), 88% on the fair 570-box comparison |
| Median \|Δt\| | same | **5.0 s** (`v5_single`), 7.8 s on the fair comparison |
| F1 at the `--maxconf` operating point | `evaluate.py --maxconf` | **0.566** (0.335 without maxconf) |
| False alarms/h | same | 0.51/h with maxconf, 1.43/h without (upper bound — catalog omits ~36% of real bursts) |
| **3x3 class confusion + macro class accuracy** | new `--confusion` | no baseline exists; the old 3-class run is the reference: Type III usable, Type II localisation off by 118 s, Type V failed |
| Prior fair 3-class result | `PHASE1_RESULTS.md:360` | `v5_multi` class-agnostic: AP@0.50 0.304, detection **92%**, \|Δt\| **6.2 s** |
| Prior 3-class **per class** (val 183 III / 21 II / 20 V) | `PHASE1_RESULTS.md` | III AP@0.50 0.296, 91%, 4.8 s · II 0.173, 62%, **118 s** · V 0.048, **15%**, 12.4 s. **Option 1 must beat Type II localisation and Type V detection — that is the whole point of the rebuild** |
| Cluster post-processing (pick one, keep it fixed) | `PHASE1_RESULTS.md` | raw F1 0.311 · union 0.430 · wbf 0.456 · **maxconf 0.522** |
| Own-station transfer | `transfer/zero_shot_transfer.py` | **77%** (50/65) detection, **7.5 s** \|Δt\|, zero-shot. Permutation null: mean 25%, 95th pct 32% |
| Type V after adding ASSA | `RESULTS.md:115-135` | detection 4% → **55%**, AP@0.50 0.006 → 0.208 |

Ceilings — do not chase past them: the +40 s median catalog timing error caps **AP@0.50 at
≈0.485** and **AP@0.95 at exactly 0.0** (`RESULTS.md:55-70`). A model at AP 0.42 is already at
~87% of the achievable ceiling. **Label quality, not architecture, is the binding constraint.**

## Additional data worth collecting (ranked by payoff)

1. **Review ASSA's 2,265 unreviewed Type III boxes** with the existing `event_review` tool. This
   is the single biggest lever: it roughly triples clean Type III and is the only thing that moves
   the label ceiling.
2. **More Type II and V, from any station.** 185 II and 75 V clean boxes is the reason Type V
   "works" only in the 48–70% band. Both options are capped here; no architecture fixes it.
3. **Re-run gap mining** (`detection/mine_catalog_gaps.py`) with the Phase 1 winner. It produced
   126 confirmed boxes last time, and a better detector finds more.
4. **Hand-correct catalog times** for high-value boxes (`time_source == catalog`, 810 Arecibo rows).
   Manual times are what lift the AP ceiling; the automatic-correction experiments all lost to
   doing nothing (`RESULTS.md:218`).
5. **More own-station windows.** 62 windows / 65 boxes means one box ≈ 7 percentage points of
   detection rate. Any Phase 3 claim is fragile until this grows.

## Further techniques, in the order worth trying

1. **Class-balanced sampling / weighted loss** for the rare classes — cheap, directly targets the
   known failure.
2. **Test-time ensembling of seeds** (the YOLOv5 CALLISTO paper cited in `TRAINING_PLAN.md:511`
   used ensembles). Cheap given you already run multiple seeds.
3. **Mild time-axis augmentation only**: random time crop/shift, gain and additive-noise jitter,
   narrow-band RFI stripe injection. Never flips, never mosaic.
4. **Score fusion** rather than hard relabelling: multiply detector confidence by classifier
   probability instead of letting the classifier overrule the box.
5. **Model size sweep** (`yolov8n/s/m`) — last on the list. Seed noise is the same magnitude as
   most model-side effects at this data scale (`PHASE1_RESULTS.md:515`), so this is unmeasurable
   until the label work in the previous section is done.
6. Explicitly **not** worth retrying: higher time resolution (640×1280 was actively harmful),
   frequency alignment (not needed), automatic time correction (lost to doing nothing),
   own-station denoising (77% → 40%).

## Files touched

| File | Change |
|---|---|
| `detection/train_yolo.py` | `--device` default to auto (cuda/mps/cpu) |
| `detection/evaluate.py` | new `--confusion` flag, reusing the existing greedy match |
| `detection/export_crops.py` | **new**, ~70 lines, imports `render_png` from the builder |
| `detection/inspect_predictions.py` | optional `--classifier` for the end-to-end two-stage read |
| `detection/build_yolo_dataset.py` | only if own-station's narrower `boxes.csv` schema needs guarding |
| `RESULTS.md` / `PHASE1_RESULTS.md` | record each arm as it lands |

## Verification

1. **Phase 0 gate:** re-evaluating `v5_single` reproduces AP@0.50 0.36–0.42 and detection 88–93%.
   Nothing proceeds until it does.
2. **Mac smoke test** (proves the path, not the science), each step runnable in minutes:
   `--model yolov8n.pt --imgsz 416 --batch 8 --freeze-epochs 1 --epochs 2`, plus
   `export_crops.py` on a handful of windows and a 2-epoch `yolov8n-cls` run.
3. **`--confusion` self-check:** feeding the ground-truth labels in as predictions must give a
   perfectly diagonal matrix and macro accuracy 1.0. Ship this as the `assert` in a
   `demo()`/`__main__` block.
4. **Crop-split leakage check:** assert no window stem appears in both `data/crops/train` and
   `data/crops/val`, and that the crop val stems are a subset of `data/yolo_multi/images/val`.
5. **GPU runs:** 3 seeds per arm, report mean ± σ against the baseline table. Treat anything
   under ~0.02 AP as noise.
6. **Head-to-head:** Option 1 and Option 2 scored with the same `--confusion` report on the same
   val windows, on top of the same detector boxes for Option 2.
7. **Phase 3:** own-station detection rate and |Δt| against 77% / 7.5 s on the same 62 windows,
   and confirm that a classifier trained on crops is not being credited with Type II/V skill it
   cannot have at 9 and 2 samples.
