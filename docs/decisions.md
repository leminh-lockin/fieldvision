# Decisions log

Newest last. Each entry: what we decided, why, and what would change it.

## 2026-11-15 — First implementation of the spec

**Repo layout.** The spec's `head-impact/` tree lives inside the existing `fieldvision` repo:
the NFL detector work (`src/fv`, `scripts/`) is the detector training box from the spec.
`training/train.py` wraps `scripts/train_detector.py`.

**Python prototype = reference; C++ = port.** `prototype/headimpact` is the reference
implementation. `runtime/` ports it module by module with the same configs and output files
(`poses.csv`, `smoothed.csv`, `run.json`, `events.sqlite`), so `tools/eval.py` grades both. The
C++ ByteTrack assigns greedily by IoU instead of using the Hungarian solver.

**Thresholds start empty.** `configs/thresholds.yaml` ships with null trigger thresholds, as
the spec says. Null means the trigger is off, and the pipeline warns at start-up. Synthetic tests
use `tests/sessions/thresholds_synthetic.yaml`, which is not for real use. Spec-given windows
(100 ms, 30 ms, 300 ms, 500 ms, 50 ms, 1.2 widths) are filled in.

**Low level.** The spec does not say what produces a "low" event. We log as low (1) a contact
onset (proximity) with no kinematic trigger, and (2) a single-trigger candidate that the
classifier downgrades. Lost orientation during contact is always medium and is never
downgraded.

**Smoother tuning.** The angular-acceleration PSD is 1e3 rad²/s³ with manoeuvre inflation
(NIS > 16 → Q × 400 for that step). On synthetic impacts this gave a median ω error of 3.4 %
of peak, against 9 % with PSD 4e4. Re-tune on bench data.

**Orientation unknown, never a guess.** Gaps longer than 25 ms are unknown, not interpolated;
gaps longer than 250 ms restart the filter. A smoothed |ω| above 120 rad/s is treated as
unknown.

**Single-tag IPPE ambiguity.** With one tag and no recent previous pose, the two IPPE
solutions are mirror images. For small tags the correct one fits only about 1.4× better. We
accept the better one only if the other fits at least `ippe_ambiguity_ratio` (1.3) times worse;
otherwise the frame is unknown. The previous pose is used to pick between the two solutions,
and for the jump gate, only if it is at most 100 ms old, so one wrong pose cannot lock out
correct ones. (This came from a false high found by the C++/Python cross-check; the replay
regression caught that a ratio of 3 was too strict.)

**Clips.** On the laptop, ffmpeg re-encodes for frame-accurate cuts. On the Jetson the C++
runtime uses a stream copy of whole segments, so the clip may start up to 1 s early; a sidecar
`.frames.csv` maps clip frames to capture times. This avoids a CPU re-encode on the device.

**Tag-seeded detector.** `--detector tags` makes boxes from full-frame AprilTag detection, for
the bench and for tests without a trained model. Limits: it loses fully occluded helmets, so
the pileup "lost orientation during contact" case needs the real detector; its boxes jump when
tags appear or disappear, which can raise linear-Δv triggers; full-frame detection takes 35–85 ms per frame on the laptop CPU, so in threaded 120 fps
mode it runs on about 1 frame in 16. Boxes in between are then Kalman predictions, and the
box-based linear-Δv trigger fires falsely (seen in C++ threaded replay). The linear trigger
assumes the detector runs every frame or every 2nd frame, as the spec plans for the TensorRT
detector.

**Tracker snapshots.** In threaded mode the detector can be ahead of the pose path. The
tracker keeps snapshots after each update, and the pose path predicts boxes from the latest
snapshot at or before its own frame time, never backwards. Without this, threaded replay lost
the tags around an impact.

**Impact classifier.** (2+1)D ResNet-18 from scratch on NFL Impact Detection clips
(9×96×96, split by game, negatives oversampled near impacts and contacts). It only confirms
or downgrades candidates. The NFL data rules apply (non-commercial / competition use).
First run (`runs/impact/`, 12 epochs, about 6000 training and 1476 validation clips, 25 %
positive): best validation AP is 0.69 on 10 held-out games, so it is a weak second opinion,
not a detector. On synthetic renders it scores about 0.14 (domain gap). Leave
`classifier.T_negative` low or null until it is validated on your own footage.

## Open (Phase 0)

The spec's open decisions are unchanged. Sport and coverage area; markers on game helmets or
practice only; camera, lens and mount; acceptance targets; detector licence (Ultralytics is
AGPL-3.0); who receives alerts.
