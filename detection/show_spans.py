import sys, os, cv2, numpy as np
from datetime import datetime, timedelta
from ultralytics import YOLO
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("MDP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Bursts almost never overlap in time (36 of 43 within-window label pairs in val do
# not overlap at all), so suppressing aggressively costs little and removes the
# duplicate boxes the model emits on a single burst.
NMS_IOU = 0.3
png = sys.argv[1]
stem = os.path.basename(png)[:-4]
t0 = datetime.strptime(stem[-15:], "%Y%m%d-%H%M%S")
W = 900.0
img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)

gt = []
lp = png.replace(".png", ".txt")
if os.path.exists(lp):
    for ln in open(lp):
        f = ln.split()
        if f: gt.append((int(f[0]), float(f[1]), float(f[3])))

m = YOLO(f"{R}/checkpoints/yolo_multi_assa_s0_best.pt")
r = m.predict(png, conf=0.05, iou=NMS_IOU, verbose=False)[0]
pred = sorted(((float(c), m.names[int(k)], float(b[0]), float(b[2]))
               for k, c, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xywhn)), reverse=True)

fig, (ax, bx) = plt.subplots(2, 1, figsize=(13, 7), height_ratios=[3, 1.6], sharex=True)
ax.imshow(img, cmap="gray", aspect="auto", extent=[0, 640, 200, 0])
ax.set_ylabel("frequency channel")
ax.set_title(f"{stem}   (window {t0:%H:%M:%S} - {t0+timedelta(seconds=W):%H:%M:%S} UT)")
for _, cx, w in gt:
    ax.axvspan((cx-w/2)*640, (cx+w/2)*640, color="lime", alpha=0.18)
    ax.axvline((cx-w/2)*640, color="lime", lw=2)
    ax.axvline((cx+w/2)*640, color="lime", lw=2)

y = 0
lab = lambda cx, w: (f"{t0+timedelta(seconds=(cx-w/2)*W):%H:%M:%S}"
                     f" - {t0+timedelta(seconds=(cx+w/2)*W):%H:%M:%S}"
                     f"  ({(w*W):.0f}s)")
for cls, cx, w in gt:
    bx.barh(y, w*640, left=(cx-w/2)*640, height=.62, color="lime", edgecolor="k")
    bx.text(645, y, f"TRUTH {m.names[cls]}   {lab(cx,w)}", va="center", fontsize=9)
    y -= 1
for cf, n, cx, w in pred:
    col = plt.cm.viridis(cf)
    bx.barh(y, w*640, left=(cx-w/2)*640, height=.62, color=col, edgecolor="k")
    bx.text(645, y, f"{n} {cf:.2f}      {lab(cx,w)}", va="center", fontsize=9)
    y -= 1
bx.set_xlim(0, 640); bx.set_ylim(y+.5, 1)
bx.set_yticks([]); bx.set_xlabel("time -> (pixels; 640 px = 15 min)")
bx.grid(axis="x", alpha=.3)
out = f"{R}/detection/runs/demo/spans_{stem}.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.tight_layout(); plt.savefig(out, dpi=110, bbox_inches="tight")
print(out)
