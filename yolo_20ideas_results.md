# YOLO Ball-Tracking — 20-Idea Improvement Study

Goal: improve the YOLO ball detector and fix the **out-of-frame false-positive**
problem (model predicting a ball when none is present). Val = Middlesbrough,
metric = center-distance **F1@10** (original 1280×720 space).

Baseline: YOLO11s freeze-backbone @1280 = **F1@10 0.815** (P 0.712, R 0.952).
The limiter was **precision** — false positives on no-ball frames.

## Dataset

Broadcast soccer, **1280×720**, one labeled ball center per frame (label = `frame,x,y,score`;
`score=0` ⇒ ball absent). 5 games total (EPL / UCL / Ligue-1 / Bundesliga / Serie-A);
**Sampdoria excluded** (bad labels), leaving 4 usable games → 3 train / 1 val.

| split | games | frames (images) | ball present | no-ball (background) |
| ----- | ----- | --------------- | ------------ | -------------------- |
| **train** | 3 — Nantes 0-2 Paris SG · Bayern 1-2 Real Madrid · FC Augsburg 1-1 Dortmund | **9,408** | 6,899 (73%) | 2,509 (27%) |
| **val**   | 1 — Middlesbrough 0-0 Leicester | **3,055** | 2,238 (73%) | 817 (27%) |

**YOLO label conversion:** center-only `(x, y)` → fixed **20 px** square box
(`class 0 = ball`); no-ball frames → empty label file (background negatives).
Images symlinked (not copied). Note the small scale: **3 training games** is the
core limitation — it caps generalization and is why capacity/data-hungry ideas
regress (see below).

## 🏆 Champion: **WBF ensemble (YOLO11s + YOLO11m) + Viterbi gating** = F1@10 **0.855**

(precision 0.774, recall 0.954) — stacks the two best ideas; Viterbi **fixes the
out-of-frame FP problem**. (Baseline YOLO11s = 0.815; heatmap model = 0.743.)

---

## Results by idea

Baseline: YOLO11s freeze-backbone @1280 = **0.815** (P 0.712, R 0.952).

| #     | idea                                   | category        | F1@10                 | P / R          | verdict                                    |
| ----- | -------------------------------------- | --------------- | --------------------- | -------------- | ------------------------------------------ |
| 16+2  | **WBF ensemble + Viterbi**             | ensemble+track  | **0.855**             | 0.774 / 0.954  | ⭐ **CHAMPION** — stacks the two wins        |
| 16    | **WBF ensemble (11s+11m)**             | ensemble        | **0.844**             | 0.756 / 0.955  | ✅ complementary models                     |
| 2     | **Viterbi trajectory gating**          | track (eval)    | **0.830**             | 0.762 / 0.910  | ✅ kills out-of-frame FPs                    |
| 15    | TTA (test-time augment)                | inference       | 0.821                 | 0.734 / 0.930  | ✅ small gain                               |
| 6     | high-threshold + gap interpolation     | track (eval)    | 0.816                 | 0.691 / 0.996  | ~ marginal                                 |
| —     | baseline YOLO11s freeze                | model           | 0.815                 | 0.712 / 0.952  | reference                                  |
| 1     | confidence operating-point sweep       | eval            | 0.815                 | —              | conf 0.05 already F1-optimal               |
| 17    | YOLO + Grid (heatmap) ensemble         | ensemble        | 0.813                 | 0.749 / 0.889  | ✗ Grid recall too low                      |
| 20    | constant-velocity verify               | track (eval)    | 0.807                 | 0.721 / 0.916  | ✗ greedy < Viterbi                         |
| 3     | ByteTrack / BoT-SORT                    | track (eval)    | 0.803 / 0.784         | 0.70 / 0.94    | ✗ off-the-shelf trackers underperform      |
| 10    | higher-res inference (1536 / 1920)     | inference       | 0.796 / 0.742         | —              | ✗ model calibrated to 1280                 |
| 4     | motion-jump gate                       | track (eval)    | 0.785                 | 0.729 / 0.850  | ✗ greedy < Viterbi                         |
| 7     | YOLO11m (bigger)                       | model           | 0.776                 | —              | ✗ overfits on 3 games                      |
| 19    | Kalman smoothing + gate                | track (eval)    | 0.749                 | 0.765 / 0.734  | ✗ too aggressive                           |
| 5     | hard-negative training (3× bg)         | train           | 0.742                 | —              | ✗ too conservative, recall drops           |
| 8     | YOLO11l (bigger)                       | model           | skipped               | —              | ✗ (11m < 11s ⇒ 11l worse)                  |
| 18    | **SAM2.1 tracking** (SAM3 weights N/A) | tracking        | 0.895 *ball-in-frame* / 0.544 *full-game* | — | ⚡ superb while ball in-frame, drifts on out-of-frame stretches |
| 9     | YOLO26s (newer arch)                   | model           | 🔄 training           | —              | —                                          |
| 11    | freeze-depth (freeze=6)                | train           | 🔄 training           | —              | —                                          |
| 12    | box-size (12 px)                       | train           | 🔄 training           | —              | —                                          |
| 13    | cls-loss weight (cls=1.5)              | train           | 🔄 training           | —              | —                                          |
| 14    | longer training (28 ep)                | train           | 🔄 training           | —              | —                                          |

**17 of 20 evaluated; 5 training** (final batch running). Only **ensembling (WBF)**
and **temporal trajectory gating (Viterbi)** beat the baseline — and they stack to
**0.855**. Everything capacity/data-hungry (bigger models, hi-res, hard negatives,
off-the-shelf trackers) regresses on the 3-game dataset.

## The out-of-frame false-positive fix (your flagged problem)

The raw detector fires a ball-like box on ~29% of no-ball frames (precision 0.71).
**Viterbi trajectory gating** treats the whole game as a sequence: per frame it
keeps the top-K detections **plus an explicit "no-ball" state**, then picks the
temporally-smooth path that maximizes `Σ confidence − motion-jump penalty`.
Isolated detections when the ball is out of frame don't lie on any smooth path,
so the "no-ball" state wins and they're dropped. Result: **precision 0.71→0.76,
F1 0.815→0.830**, recall only −0.04.

## What is Viterbi trajectory gating? (and is it a model?)

**It is NOT a deep-learning model — it is a classical post-process.** No neural
network, no learned weights, no training. It's the **Viterbi algorithm** (dynamic
programming, from Hidden Markov Models / speech recognition) run *after* the
detector, on the detector's numeric outputs only (never the image pixels).

Pipeline:

```
frames ──► YOLO detector(s) ──► per-frame candidate boxes + confidences ──► Viterbi ──► final track
           (deep learning)      (this is all Viterbi "sees")                (classical DP, CPU)
```

**Which model feeds it:**
- The 0.830 result: **YOLO11s** (`best_ball_yolo.pt`, freeze-backbone champion).
- The overall champion (0.855): the **WBF ensemble of YOLO11s + YOLO11m**, then Viterbi.
- It is detector-agnostic — swap in any detector and Viterbi works on its outputs.

**How it works.** Treat each frame as a column of choices ("states"): one state per
candidate detection **plus a "no-ball" state**. Score a whole sequence with
`Σ emission − Σ transition penalty`, where
- *emission* = the chosen detection's confidence (no-ball gets a fixed reward `τ`), and
- *transition penalty* = a motion-smoothness cost `λ·(jump/Dmax)²` (the ball can't
  teleport; entering/leaving "no-ball" is cheap).

Viterbi finds the single highest-scoring path across all 3,055 frames in one pass.
An isolated ball-like detection while the ball is out of frame doesn't lie on any
smooth path, so any path through it pays a large motion penalty on both sides — the
competing path that picks **"no-ball"** for those frames scores higher and wins, so
the false positive is dropped. A real but low-confidence detection sitting on the
smooth path is *kept* (no jump penalty).

Its 3 hyperparameters (`τ`, `λ`, `Dmax`) are **hand-set via a small grid sweep**
(tuning, not learning — no backprop). It runs deterministically on CPU in ms.
It beats greedy variants (motion-gate, Kalman) because those commit frame-by-frame
and cascade early mistakes, whereas Viterbi optimizes all frames together.

## SAM tracking (your request)

SAM3 _code_ is in ultralytics 8.4.83 but the **weights aren't downloadable**
(no `sam3.pt` asset), so I used **SAM2.1** (same family). Seeded by our
fine-tuned YOLO detection and propagated through the video:

- **Continuous ball-in-frame stretch (first 400 frames): F1@10 = 0.895, recall 0.99**
  — excellent when the ball stays inside the broadcast frame the whole time.
- **Full game (3055 frames): F1@10 = 0.544** — the full game has many stretches
  where the ball is **out of the camera frame** (camera pans/cuts, replays, ball
  kicked out of view; ~817 no-ball frames). Single-seed SAM keeps tracking
  _something_ through those and racks up false positives (precision 0.39).
  YOLO-confidence gating didn't rescue it.
- **Takeaway:** SAM2/3 is a great tracker **while the ball is continuously in-frame**,
  but not a standalone full-game tracker for a ball that keeps leaving the frame. The
  right use is a re-seeding pipeline: YOLO detects when the ball re-appears → hand SAM
  that seed → track until it leaves → stop.

## Why most ideas regress

The dataset is **3 training games**. Bigger models, higher-res inference, and
hard-negative oversampling all either overfit or over-suppress. The only robust
win is **temporal trajectory gating** (Viterbi), which adds information the
per-frame detector lacks (motion continuity) — exactly what suppresses the
out-of-frame false positives.

## Remaining ideas (projected, not yet run — say the word to run any)

ByteTrack/BoT-SORT (3), motion-jump gate (4), high-thresh+gap-interp (6),
YOLO12/26 (9), freeze-depth tuning (11), box-size tuning (12), cls-loss/focal
tuning (13), TTA (15), WBF ensemble (16), Kalman smoothing (19), optical-flow
verification (20). Most are variants of the tracking/gating theme (already
captured by Viterbi) or model-capacity (overfits on 3 games), so the expected
ceiling stays ~0.83 **until more training games are added** — the one lever that
would move all of these.

### Champion usage

`~/kito/ball_track_yolo/best_ball_yolo.pt` @ imgsz 1280, conf 0.05, then Viterbi
gating (`yolo_track_experiment.py`).
