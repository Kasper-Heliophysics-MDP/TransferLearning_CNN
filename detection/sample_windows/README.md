# Sample windows

Nine 15-minute spectrogram windows, three per burst type, in exactly the form
the detector consumes. They exist so someone can run the model, or see what the
input looks like, without rebuilding the 2 GB dataset or getting a Great Lakes
account.

Each `.png` has its `.txt` label beside it.

## What these are

Copied verbatim from `data/yolo_multi_assa/images/val` — **the validation
split, not the test split.** Two reasons: the test split holds only 3 Type II
and 1 Type V boxes (see RESULTS.md section 8), too few to sample from; and
these are illustrations, not a benchmark. Do not score a model on them and
call it a held-out result — every one of these windows was seen during model
selection.

Only windows whose boxes are all one class were eligible, so each file is an
uncluttered example of its type. All nine happen to be Arecibo; ASSA's val
windows are mostly mixed-class.

## Input format

Produced by `render_png()` in `detection/build_yolo_dataset.py`. Every step
matters — the model has only ever seen images normalised this exact way, and
feeding it a raw FITS or a colormapped quicklook degrades it silently:

1. `(freq, time)` uint8 array — 200x3600 at Arecibo, 400x1800 at ASSA
2. per-row median subtraction (`x -= median(x, axis=1)`), the standard
   e-Callisto quicklook step; without it per-channel DC offsets swamp the signal
3. clip to the 1.0 / 99.5 percentiles, scale to 0-255 — not min/max, or one
   saturated RFI pixel compresses the real signal into a few levels
4. `cv2.resize` to 640x640, `INTER_AREA`

The 15-minute duration is load-bearing. At 640 px wide the time axis is
compressed ~5.6x and a median 35 s burst is ~25 px; that uniformity is what
makes a given drift rate map to a given pixel slope in every window.

## Label format

Standard YOLO `cls cx cy w h`, normalised. **`cy` is always 0.5 and `h` always
1.0**: boxes span the full frequency height, because the frequency extent is
deliberately not labelled. So a box is really a time interval, and IoU is
purely temporal.

Classes: `0: II`, `1: III`, `2: V`.

To get wall-clock times, the filename carries the window start
(`win-<station>-<YYYYMMDD>-<HHMMSS>`) and one window is 900 s:

    onset = start + (cx - w/2) * 900
    end   = start + (cx + w/2) * 900

| Type | File | Window start | Burst | Duration |
|---|---|---|---|---|
| II | `win-Arecibo-Observatory-20220331-182959.png` | 2022-03-31 18:29:59 | 18:34:00 – 18:44:59 | 659 s |
| II | `win-Arecibo-Observatory-20220511-183000.png` | 2022-05-11 18:30:00 | 18:39:00 – 18:45:00 | 360 s |
| II | `win-Arecibo-Observatory-20220923-140001.png` | 2022-09-23 14:00:01 | 14:02:31 – 14:05:29 | 177 s |
| III | `win-Arecibo-Observatory-20220130-141500.png` | 2022-01-30 14:15:00 | 14:21:09 – 14:21:29 | 20 s |
| III | `win-Arecibo-Observatory-20220131-131501.png` | 2022-01-31 13:15:01 | 13:26:19 – 13:26:44 | 25 s |
| III | `win-Arecibo-Observatory-20220205-163000.png` | 2022-02-05 16:30:00 | 16:31:09 – 16:31:39 | 30 s |
| V | `win-Arecibo-Observatory-20220112-143001.png` | 2022-01-12 14:30:01 | 14:32:09 – 14:32:29 | 20 s |
| V | `win-Arecibo-Observatory-20220203-203000.png` | 2022-02-03 20:30:00 | 20:41:39 – 20:42:40 | 60 s |
| V | `win-Arecibo-Observatory-20220415-130001.png` | 2022-04-15 13:00:01 | 13:10:00 – 13:15:01 | 301 s |
The durations show why the classes behave so differently: Type III bursts here
are 20-30 s, Type II are 3-11 minutes. A wide box tolerates far more timing
error (IoU >= 0.5 needs only `d <= w/3`), which is why Type II scores well on
IoU despite a 69 s median localisation error.

## Running the model on one

    module load python/3.11.5 cuda && source ~/venvs/yolo/bin/activate
    python detection/inspect_predictions.py \
        /scratch/engin_root/engin1/<user>/mdp/runs/yolo_multi_assa_s1/weights/best.pt \
        <dataset_dir> out.png --split val --n 1 --only-positive --conf 0.05

Or directly, on any one of these files:

    from ultralytics import YOLO
    r = YOLO("best.pt")("detection/sample_windows/III/<file>.png", conf=0.05)[0]
    for b in r.boxes:
        cx, _, w, _ = b.xywhn[0].tolist()
        print(r.names[int(b.cls)], float(b.conf),
              (cx - w / 2) * 900, (cx + w / 2) * 900)   # seconds into the window

Use `conf=0.05`, not ultralytics' 0.25 default — 0.05 is the operating point
every number in RESULTS.md is reported at.

The weights are not in this repo (`*.pt` is gitignored); they live on Great
Lakes under `/scratch/.../mdp/runs/`. `detection/requirements-greatlakes.txt`
records the environment they were trained in.
