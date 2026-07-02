# Soccer Ball Tracking — YOLO Experiment Result

Fine-tuned **YOLO11** for soccer-ball detection and compared against the heatmap
model, on the **same split** (train: Nantes/Bayern/Augsburg · val: Middlesbrough)
and the **same F1@tolerance center metric** (original 1280×720 space).

Everything lives on the server under `~/kito/ball_track_yolo/`.

---

## Best result — YOLO11s (freeze-backbone) → **F1@10 = 0.815**

| tol (px)   | 0     | 4     | 8     | **10**    | 15    | 20    |
| ---------- | ----- | ----- | ----- | --------- | ----- | ----- |
| **F1**     | 0.000 | 0.777 | 0.811 | **0.815** | 0.818 | 0.819 |
| Precision  | –     | 0.659 | 0.706 | 0.712     | 0.716 | 0.718 |
| **Recall** | –     | 0.948 | 0.952 | **0.952** | 0.952 | 0.953 |

Model: `~/kito/ball_track_yolo/best_ball_yolo.pt` · operating confidence ≈ 0.05.

### Comparison

| model                                    | input size | F1@10     | recall   | precision |
| ---------------------------------------- | ---------- | --------- | -------- | --------- |
| **YOLO11s freeze-backbone**              | 1280×736¹  | **0.815** | **0.95** | 0.71      |
| YOLO11s full-finetune (early stop)       | 1280×736¹  | 0.759     | 0.74     | 0.78      |
| Heatmap (heavy-aug @448 + EMA + Viterbi) | 448×448²   | 0.743     | 0.76     | 0.71      |

¹ YOLO `imgsz=1280` = **longest side**; frames are native **1280×720** (not upscaled),
letterboxed (aspect preserved) → model tensor **1280×736** at inference (720 padded to
the stride-32 multiple 736); training pads to a square 1280×1280 (extra area is gray
padding). Effective image-content resolution = native 1280×720.
² Heatmap resizes the 1280×720 frame to a **448×448 square** (aspect-distorted).

YOLO wins by **+0.07 F1@10**, driven by much higher **recall (0.95 vs 0.76)** — it
finds the ball in 95% of frames. Precision (0.71) is now the limiter (false
positives on no-ball frames).

---

## Method

**Data → YOLO format.** Our labels are center-only `(x, y)`; YOLO needs boxes, so
each ball center is given a **fixed 20 px square box** (`class 0 = ball`). Frames
with no ball get an **empty label** (background negatives). Images are symlinked,
not copied. `build_yolo_dataset.py` produces:

```
ball_track_yolo/dataset/images/{train,val}/<game>_<frame>.jpg   (symlinks)
ball_track_yolo/dataset/labels/{train,val}/<game>_<frame>.txt   (YOLO boxes)
ball_track_yolo/data.yaml
```

Counts: **train 9,408 images** (6,899 ball / 2,509 background) · **val 3,055**
(2,238 / 817).

**Fine-tuning.** Start from COCO-pretrained `yolo11s.pt` (COCO already has a
"sports ball" class). Final recipe:

```
yolo detect train data=data.yaml model=yolo11s.pt imgsz=1280 epochs=16 batch=16
     lr0=0.001 cos_lr=True freeze=10 patience=10 save_period=2
     mosaic=0.0 scale=0.0 erasing=0.0 translate=0.05 fliplr=0.5 hsv_s=0.7 hsv_v=0.4
```

- **imgsz=1280** (native res — critical for the tiny ball).
- **freeze=10** (freeze the backbone; train only neck+head) — the key fix.
- **mosaic/scale off** — they resize the ball and break the fixed-box-size target.

**Evaluation.** Ultralytics **mAP is misleading here**: our fixed 20 px boxes don't
match the model's size predictions, so IoU-based mAP oscillates wildly. We instead
evaluate with the **center-distance F1@tolerance** metric (`yolo_f1_eval.py`):
highest-confidence detection per frame → center → sweep confidence for best F1@10.

---

## Architecture — YOLO11s

Standard Ultralytics **YOLO11-small** single-stage detector: CSP/C3k2 backbone +
PAN-FPN neck + decoupled detection head with **DFL** box regression, anchor-free,
~9 M params. Fine-tuned to 1 class (`ball`) from COCO weights. Backbone frozen;
only neck + head adapt.

---

## Key findings

1. **YOLO beats the heatmap** on our metric (0.815 vs 0.743), mainly via recall.
2. **mAP ≠ our goal.** Fixed synthetic boxes make IoU-based mAP noisy/misleading;
   the _center_ localization is excellent (F1@4 = 0.78, flat to F1@20).
3. **Full fine-tuning overfits fast** — center F1 peaks at epoch ~2 (0.759) then
   degrades (small 3-game dataset erodes generalizable COCO features).
4. **Freezing the backbone fixes it** — training only the head is stable and
   reaches **0.815**.
5. Still data-limited: precision (0.71 — false positives on no-ball frames) and the
   0.9 target both point to **more training games** as the next lever.

### Reproduce / reuse

```bash
cd ~/kito/ball_track_yolo && . venv/bin/activate
# infer + score:
python yolo_f1_eval.py best_ball_yolo.pt 1280
```
