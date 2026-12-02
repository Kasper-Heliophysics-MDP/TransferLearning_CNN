"""Measure the recall/precision cost of lowering the NMS IoU threshold.

Duplicate boxes on one burst are suppressed by lowering `iou` at predict
time, but suppression also deletes a well-localised box whenever a worse
one outscored it. This prints the trade-off so the threshold is chosen from
a number rather than from one eyeballed image. Results are in
detection/INFERENCE.md.

Usage:  python detection/nms_sweep.py
"""
import glob, os
from ultralytics import YOLO
R=os.environ.get("MDP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
m=YOLO(f"{R}/checkpoints/yolo_multi_assa_s0_best.pt")
imgs=sorted(glob.glob(f"{R}/data/yolo_multi_assa/images/val/*.png"))
GT={}
for p in imgs:
    lp=p.replace("/images/","/labels/").replace(".png",".txt"); g=[]
    if os.path.exists(lp):
        for ln in open(lp):
            f=ln.split()
            if f: g.append((int(f[0]),float(f[1]),float(f[3])))
    GT[p]=g
ngt=sum(len(g) for g in GT.values())
def iou1d(cx,w,px,pw):
    inter=max(0.0,min(cx+w/2,px+pw/2)-max(cx-w/2,px-pw/2)); u=w+pw-inter
    return inter/u if u>0 else 0.0
print(f"val: {len(imgs)} windows ({sum(1 for g in GT.values() if g)} with bursts), {ngt} GT boxes\n")
print(f"{'NMS iou':>7} {'boxes':>6} {'box/GT':>7} {'recall':>7} {'precis':>7} {'F1':>6} {'FAwin':>6}")
for thr in (0.7,0.5,0.3,0.2,0.1):
    tot=hit=fa=npred=0
    for p in imgs:
        r=m.predict(p,conf=0.05,iou=thr,verbose=False)[0]
        pb=[(int(c),float(b[0]),float(b[2])) for c,b in zip(r.boxes.cls,r.boxes.xywhn)]
        npred+=len(pb); g=GT[p]
        if not g:
            fa += len(pb)>0; continue
        used=set()
        for c,cx,w in g:
            tot+=1
            for i,(pc,px,pw) in enumerate(pb):
                if i in used or pc!=c: continue
                if iou1d(cx,w,px,pw)>=0.5: hit+=1; used.add(i); break
    rec=hit/max(tot,1); pre=hit/max(npred,1); f1=2*rec*pre/max(rec+pre,1e-9)
    print(f"{thr:7.2f} {npred:6d} {npred/max(tot,1):7.2f} {rec:7.1%} {pre:7.1%} {f1:6.3f} {fa:6d}")
