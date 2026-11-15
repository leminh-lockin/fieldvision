# Head Impact Detection on Jetson Orin Nano — Implementation Spec

Nov 14, 2026 · @Le Minh Loc

## Overview and scope

The system flags high-risk head impacts from high-fps video within about 3 seconds and sends a clip to a human for review. It estimates helmet rotation from fiducial markers on the helmet, so it needs no self-made training dataset. It does not diagnose concussion.

**In scope**

- 1–2 fixed, high-fps, global-shutter cameras covering a known area of the field.
- Helmets fitted with 3–4 AprilTag markers at known positions.
- Per-impact event: time, helmet track ID, estimated peak angular velocity, change in angular velocity (Δω), confidence, video clip.
- Alert to a sideline device, plus a stored event log for later review.

**Out of scope**

- Diagnosis or return-to-play decisions. Those stay with medical staff.
- Broadcast footage, moving cameras, face or player identification.

**Proposed acceptance targets** (confirm or change these in Phase 0; they are design targets, not measured results)

| Metric | Target | Measured against |
| --- | --- | --- |
| Recall on high-severity impacts | ≥ 95% | IMU ground truth (bench and scrimmage) |
| False alerts | ≤ agreed number per session | Human review of every alert |
| Static orientation error | ≤ 3° | IMU / known angles on the bench |
| Angular velocity error in fast motion | ≤ 15% of peak | IMU gyro on the bench |
| Impact-to-alert latency | ≤ 3 s | Timestamps in the event log |
| Sustained throughput | 120 fps per camera, no dropped frames | Pipeline counters during a full session |

## System architecture

Every frame takes one path from camera to impact score on the Jetson. The hardware encoder runs alongside it, so building the clip never delays the alert.

&#91;embedded content: runtime pipeline · 7 stages, 3 outputs\]

The alert goes out as soon as scoring decides (about 0.7 s); the clip follows once its 2 s post-roll is encoded.

## Hardware

The camera decides whether this works more than any model choice. It must be global shutter and at least 120 fps, because a head impact lasts roughly 10–20 ms and a 30 fps camera sees one frame every 33 ms.

| Item | Qty | Spec / example | Purpose |
| --- | --- | --- | --- |
| Jetson Orin Nano 8 GB Developer Kit | 1 per site | Run in Super (MAXN SUPER) power mode, active cooling | All runtime processing |
| NVMe SSD | 1 | ≥ 256 GB | Clips, event log, recorded sessions for replay |
| Global-shutter camera | 1–2 | ≥ 120 fps at ≥ 1280×800. Short range: OV9281-class 1 MP MIPI CSI module. Longer range: USB3 machine-vision camera (Basler ace 2 / Teledyne FLIR Blackfly S class). Check the exact module's Jetson driver before buying. | Video input |
| Lens | 1 per camera | Chosen so a helmet is ≥ 80 px wide and each tag ≥ 30 px across at the farthest point you cover | Enough pixels for tag decoding |
| Lighting (if indoor or evening) | as needed | Bright, flicker-free | Short exposure (≤ 1 ms) without noise |
| AprilTag markers | 3–4 per helmet | Family tag36h11, 4–5 cm, matte print on small flat rigid plates (left, right, back, top) | Helmet orientation |
| Ground-truth IMU (test helmets only) | 2–3 | Gyro ≥ ±4000 °/s if possible (±2000 °/s ≈ 35 rad/s can saturate on hard hits), logged at ≥ 1 kHz, rigidly mounted inside the helmet. A smartphone is fine for the first bench tests. | Validation only, not needed in production |
| Sync source | 1 | LED that flashes in view of the camera, or a shared hardware trigger | Aligning video and IMU clocks |
| Network | 1 | Wi-Fi or Ethernet to a sideline tablet or laptop | Alerts and clip delivery |

Camera placement: mount it high and fixed, with the coverage area filling the frame. Two cameras at roughly 90° to each other cut the time when every tag on a helmet is hidden.

## Software stack

Prototype everything in Python on recorded video, then move the per-frame hot path to C++ on the Jetson. Python pipelines on the Orin Nano tend to bottleneck in pre- and post-processing, not in the model.

| Layer | Choice | Notes | License |
| --- | --- | --- | --- |
| OS / BSP | JetPack 7.2.x (current: 7.2.1, Jetson Linux 39.2.1) | JetPack 7.2 brought Orin onto the JetPack 7 line. Stay on JetPack 6.2.x only if your camera driver requires it. | NVIDIA |
| Inference | TensorRT (ships with JetPack) | Build engines on the Jetson itself; engines are device-specific. FP16 first, INT8 later. | NVIDIA |
| Helmet detector | Ultralytics YOLO26n or YOLO26s | NMS-free, has TensorRT export and a DeepStream guide for Jetson. | **AGPL-3.0** unless you buy an Ultralytics Enterprise license |
| Detector alternative (permissive) | D-FINE, RT-DETR or YOLOX | Use if AGPL is a problem for a closed product. | Apache-2.0 |
| Capture | GStreamer + `nvarguscamerasrc` (MIPI) or the vendor SDK (USB3) | Keep frames in NVMM/GPU memory, avoid CPU copies. | — |
| Video pipeline option | DeepStream SDK | Fastest route for capture + detection + tracking; add the pose and kinematics code as a custom probe or plugin. | NVIDIA |
| Tracker | ByteTrack (C++ port) or DeepStream NvDCF | One stable ID per helmet across frames. | MIT / NVIDIA |
| Marker detection | AprilTag 3 C library (AprilRobotics) | CPU, run only inside helmet crops. GPU option if too slow: NVIDIA cuAprilTags (Isaac ROS). | BSD-2 |
| Pose solve | OpenCV `solvePnP` (SQPNP / IPPE\_SQUARE) | Plus OpenCV camera calibration. | Apache-2.0 |
| Math | Eigen (C++), NumPy / SciPy (Python) | Quaternions, filters. | MPL-2.0 / BSD |
| Clips | NVENC H.264 (`nvv4l2h264enc`) into 1 s rolling segments | Hardware encode, low CPU. | — |
| Events and alerts | SQLite event log + MQTT (Mosquitto) to the sideline app | Small, reliable, easy to replay. | Public domain / EPL |
| Packaging | Docker with the NVIDIA container runtime, `l4t` base image matching your JetPack | One image per JetPack version. | — |
| Training box | Workstation or cloud GPU, PyTorch + Ultralytics | Training never runs on the Jetson. | — |
| Prototype | Python 3.10+, OpenCV, `pupil-apriltags`, NumPy, SciPy, Matplotlib | Offline analysis of recorded sessions. | various |

## Data and models

Two learned models use public NFL data: a helmet detector (required) and an impact classifier (optional, a second opinion on candidates). Orientation uses no learned model at all.

**Public datasets**

| Dataset | What it contains | Used for |
| --- | --- | --- |
| [NFL 1st and Future – Impact Detection](https://www.kaggle.com/c/nfl-impact-detection) (Kaggle) | 9,947 labeled helmet images; 60 sideline + endzone video pairs with per-frame helmet boxes and impact labels | Detector training; impact classifier |
| [NFL Health & Safety – Helmet Assignment](https://www.kaggle.com/c/nfl-health-and-safety-helmet-assignment) (Kaggle) | More plays with helmet boxes and baseline detections | Extra detector data |
| [NFL Player Contact Detection](https://www.kaggle.com/competitions/nfl-player-contact-detection) (Kaggle) | Video plus player sensor data with contact labels | Contact gating, classifier negatives |
| [Roboflow Universe helmet sets](https://universe.roboflow.com) | Several football helmet detection sets, YOLO format | Extra variety |

Read each competition's data rules before you start. Competition data is often limited to non-commercial or competition use.

**Model 1: helmet detector**

1. Convert all labels to YOLO format with a single class, `helmet`.
2. Split train / val / test **by play or video**, never by frame. Neighbouring frames are near-duplicates and leak.
3. Train YOLO26n and YOLO26s at `imgsz=640`; also try 960 if your helmets are small in frame. Run about 100–150 epochs with motion-blur, scale and brightness augmentation.
4. Export on the Jetson: `yolo export model=best.pt format=engine half=True imgsz=640`. For INT8 add `int8=True data=helmet.yaml` so it calibrates on real images.
5. Accept it when helmet recall is high on held-out plays **and** on a few minutes of your own camera footage. Expect a drop on your footage, since NFL video looks different.
6. Optional, no labeling effort: run the model on your own recordings, keep only high-confidence boxes, spot-check them, and fine-tune on them (pseudo-labeling).

**Model 2: impact classifier (optional)**

1. From the impact videos, cut short clips of each helmet track: about 9 frames centred on the frame being classified, cropped to the helmet box enlarged 1.5× and resized to 96×96.
2. Positives = labeled impacts. Negatives = random non-impact windows, oversampled near contacts so the model learns the hard cases.
3. Train a small temporal model, for example a (2+1)D ResNet-18 or a 2D CNN with a temporal shift module. Export to TensorRT FP16.
4. Use it only to confirm or downgrade candidates from the kinematic trigger (see Impact detection), never as the only trigger.

## Orientation module

This is the tech lead's rotation detection. Each helmet's 3D orientation comes from the AprilTag corners via a pose solve, then a smoother, then angular velocity. Because a few seconds of delay is allowed, use a fixed-lag smoother. It looks a little into the future and is much more accurate than a live filter.

**One-time setup**

1. **Camera calibration.** Calibrate intrinsics (K, distortion) with a ChArUco board at the exact resolution and focus used in production. Target RMS reprojection error under 0.5 px. Save to `configs/camera.yaml`.
2. **Helmet frame.** Define one right-handed frame for every helmet: origin at the helmet centre, x forward, y left, z up.
3. **Tag map.** Mount the tags on flat rigid plates. For each tag, measure the 3D positions of its 4 corners in the helmet frame, either from the helmet's CAD model or by photographing the tagged helmet from 30+ angles and solving a small bundle adjustment. Save to `configs/helmet_tags.yaml` as tag ID → 4 corner points in metres.
4. **ID plan.** Give each helmet its own block of tag IDs (for example helmet 7 = IDs 28–31), so a tag ID alone identifies the helmet.

**Per frame, per helmet track**

1. Crop the helmet box enlarged by 20%. Run the AprilTag detector on the crop only. Tune `decimate` (1 for small tags) and `quad_sigma` (slight blur helps noisy images).
2. Reject detections with low decision margin. Refine corners to sub-pixel.
3. **Two or more tags visible:** stack all their corners into one `solvePnP` (SQPNP) for the helmet pose.
4. **One tag visible:** use `SOLVEPNP_IPPE_SQUARE`. It returns two candidate poses; keep the one closest to the previous frame's orientation.
5. **Quality gate:** drop the pose if reprojection error exceeds about 2 px or if it implies an impossible jump. Mark the frame `orientation_unknown`; never fill it with a guess.
6. Store `(t_capture_ns, track_id, quaternion, reproj_err, n_tags)`.

**Smoothing and angular velocity**

1. Represent orientation as a unit quaternion (w, x, y, z), Hamilton convention.
2. Run an error-state Kalman filter with a constant-angular-velocity model, followed by a fixed-lag RTS smoother over about 250 ms. Measurement noise comes from the reprojection error and the number of tags.
3. Compute body-frame angular velocity between consecutive smoothed orientations:

```latex
\omega_t \approx \frac{2}{\Delta t}\,\operatorname{Log}\left(q_t^{-1} \otimes q_{t+1}\right)
```

4. Report per event: peak |ω| and Δω = mean ω in the 30 ms after contact minus mean ω in the 30 ms before, both in rad/s.

**Why pixels and smoothing matter:** at 120 fps, Δt = 8.3 ms. A pose error of just 1° between two frames becomes about 2.1 rad/s of fake angular velocity (0.0175 rad / 0.0083 s). Bigger tags, sharper frames and smoothing are what make the ω numbers believable.

## Impact detection and risk scoring

An event fires on a kinematic spike, with or without visible contact, so hits against the ground also count. Contact and the classifier only adjust confidence. Tune thresholds for recall first: a missed hit costs far more than a false alert a human dismisses.

**Candidate triggers** (any one opens a candidate window)

1. **Rotation spike:** smoothed |ω| above `T_omega`, or Δω above `T_domega`, inside a 100 ms window.
2. **Linear spike:** sudden change in the helmet centre's image velocity, normalised by helmet width (a unitless proxy for head speed).
3. **Contact:** two helmet boxes overlap, or their centres come within 1.2 helmet widths, during a velocity change.
4. **Lost orientation during contact:** tags hidden in a pileup at the moment of contact. Never silently drop these; send them to review at medium level.

**Scoring**

| Level | Rule (initial; thresholds set from Phase 1 bench data) | Action |
| --- | --- | --- |
| High | Rotation spike above `T_high`, or rotation + contact + classifier positive | Immediate alert with clip |
| Medium | Any single trigger, or lost orientation during contact | Review queue, no push alert |
| Low | Below thresholds | Logged only |

All thresholds live in `configs/thresholds.yaml`, never in code. They start empty and are set from bench data; do not copy numbers from papers.

**De-duplication:** one event per track per 500 ms. Merge events from two cameras when the same tag IDs are involved within 50 ms.

**Event record (SQLite row and MQTT payload)**

```json
{
  "event_id": "2026-11-14T19:03:22.481Z-07",
  "t_impact_ns": 1731611002481000000,
  "helmet_id": 7,
  "track_id": 412,
  "level": "high",
  "peak_omega_rad_s": null,
  "delta_omega_rad_s": null,
  "orientation_quality": "2_tags",
  "contact": true,
  "classifier_score": 0.91,
  "clip_path": "/data/clips/2026-11-14T19-03-22-07.mp4",
  "config_version": "thresholds@v3"
}
```

Clips run from 2 s before to 2 s after the impact, built from the rolling NVENC segments. Publish alerts to MQTT topic `impact/alerts`; the clip path follows on `impact/clips` once the post-roll is written.

## Runtime and latency on the Orin Nano

At 120 fps each frame has an 8.3 ms budget per camera. The detector does not have to run on every frame, but tag detection and the pose solve do. Measure everything on the real device in Phase 2; the numbers below are budgets, not benchmarks.

**Process layout** (one process, threads joined by bounded lock-free queues; drop frames only for the detector, never for pose)

1. **Capture thread:** camera → NVMM buffers, stamped with the capture timestamp (`CLOCK_MONOTONIC`, ns). Frames go to the pipeline and to the NVENC encoder, which writes 1 s rolling H.264 segments and keeps the last 10 s.
2. **Detector thread:** TensorRT helmet detector at 640 px. Run every frame if it fits in about 6 ms; otherwise every 2nd frame, with the tracker predicting boxes in between.
3. **Tracker:** ByteTrack update per detector frame; Kalman-predicted boxes on skipped frames.
4. **Pose worker pool:** 3–4 of the 6 CPU cores. Tag detection + `solvePnP` per helmet crop.
5. **Kinematics thread:** filter + 250 ms fixed-lag smoother + triggers.
6. **Event thread:** scoring, SQLite write, MQTT publish, clip assembly from segments.

**Latency budget, impact → alert**

| Stage | Budget |
| --- | --- |
| Capture + queueing | ≤ 20 ms |
| Detection + tracking | ≤ 2 frames (17 ms) |
| Tag detection + pose | ≤ 1 frame behind |
| Fixed-lag smoother | 250 ms (by design) |
| Post-impact decision window | 300 ms |
| Scoring + MQTT publish | ≤ 50 ms |
| **Alert on the sideline** | **≈ 0.7 s, well inside 3 s** |
| Clip available (2 s post-roll + muxing) | ≈ 2.5–3 s |

**Device settings**

- Power mode: MAXN SUPER (`sudo nvpmodel -q` lists the mode IDs), then `sudo jetson_clocks`.
- Monitor with `tegrastats` or `jtop`; log GPU, CPU and temperature every second during each session.
- Memory (8 GB, shared CPU/GPU): keep raw frames only in a short queue. A 4 s raw buffer at 1280×800 NV12 and 120 fps would take about 740 MB, which is why clips come from encoded segments instead.
- If one camera at 120 fps does not fit: first switch the detector to every 2nd frame, then try INT8, then a smaller input size. Lower the camera fps last.

## Validation plan

The Phase 1 bench test settles the video-vs-sensor question with data. A rigidly mounted IMU gives the true angular velocity, and the video estimate is graded against it. Every recorded session is kept and becomes a replay test.

**Bench setup**

- Tagged test helmet with the ground-truth IMU fixed inside, on a headform or mannequin head.
- Production camera, lens and lighting, at the real working distance.
- Sync: flash the LED and tap the helmet at the start and end of every recording. Align the two clocks on those events.

**Bench tests**

1. **Static angles:** helmet at known yaw, pitch and roll steps → orientation error.
2. **Hand-driven rotations:** twists and nods at increasing speed → ω error vs the gyro, as a function of speed.
3. **Controlled impacts:** pendulum or drop of the helmeted headform onto padding → peak |ω| and Δω error, trigger recall.
4. **Stress cases:** motion blur, partial tag occlusion, a second helmet in front, farthest distance, low light.

**Metrics and gates**

| Metric | Definition | Gate |
| --- | --- | --- |
| Orientation error | Angle between video and IMU orientation, static | ≤ 3° median |
| ω error | Absolute difference between video and gyro angular speed, divided by the gyro peak, during fast motion | ≤ 15% median |
| Tag coverage | % of frames with a valid pose while the helmet is in view | Report it; drives camera and tag decisions |
| Trigger recall | Impacts detected / impacts performed | ≥ 95% |
| False triggers | Triggers with no impact, per hour of motion | Report it; tune in Phase 3 |

**Gate A decision rule:** if the ω error stays above target after trying bigger tags, a closer camera and more fps, video alone cannot provide the kinematics. Then the IMU becomes the kinematics source and video keeps detection, context and clips.

**Field validation (Phase 5):** scrimmages with 4–6 players wearing IMU helmets or instrumented mouthguards. Two reviewers label every alert and every IMU spike above the sensor's threshold. Report recall, false alerts per session and latency.

**Regression suite:** `tools/replay.py` feeds recorded sessions through the full pipeline. CI fails if any metric drops versus the last release.

## Project plan

The plan runs about 13–16 weeks for a team of 2–3 engineers (an estimate, not a commitment). Gate A comes before any model training, so the video-vs-IMU question is settled with data in the first month.

&#91;embedded content: roadmap · 6 phases, 4 gates\]

If Gate A fails, P2–P5 still run; only the kinematics source in the Orientation module changes from video to IMU.

## Repo structure and conventions

One repo, with configs separate from code, so every result can be reproduced from a recorded session plus a config version.

```text
head-impact/
  configs/          camera.yaml, helmet_tags.yaml, thresholds.yaml, pipeline.yaml
  calibration/      ChArUco intrinsics, tag-map solver
  training/         dataset converters, train.py, export.py, impact classifier
  prototype/        Python pipeline for offline work on recordings
  runtime/          C++17 production pipeline
    capture/  detect/  track/  pose/  kinematics/  events/  clips/
  tools/            record.py, sync_imu.py, replay.py, eval.py
  tests/            unit tests + replay regression sessions
  docker/           Dockerfiles per JetPack version
  docs/             this spec, decisions log
```

**Conventions**

- **Time:** every timestamp is the capture time in ns from `CLOCK_MONOTONIC`, plus one wall-clock anchor per session.
- **Units:** SI everywhere (m, s, rad, rad/s). Degrees only in UI and reports.
- **Frames:** helmet frame x forward, y left, z up; camera frame as in OpenCV.
- **Quaternions:** (w, x, y, z), Hamilton, unit-norm, checked at every module boundary.
- **Config:** thresholds and tunables only in YAML, versioned; each event stores the config version it ran with.
- **Recording:** a `--record` flag saves raw video, IMU logs and pipeline outputs, so any session can be replayed.
- **Tests:** unit tests for the pose and quaternion math against synthetic poses; replay regression in CI.

## Risks and open decisions

The biggest technical risk is tags being hidden during the hits that matter most, in pileups. The biggest non-technical risks are licensing and how the product is described.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| All tags hidden during contact | No orientation for exactly the worst hits | 3–4 tags per helmet, a second camera, “lost orientation during contact” always goes to review |
| Video ω too noisy in fast motion | Kinematics not trustworthy | Gate A: bigger tags, closer camera, more fps; fallback is IMU kinematics |
| Orin Nano cannot sustain 120 fps | Missed frames during impacts | Detector every 2nd frame, INT8, smaller input; one camera per Jetson |
| Domain gap from NFL footage | Lower helmet recall on your camera | Pseudo-label your own recordings; measure recall on your footage |
| Markers not allowed by league equipment rules | Approach blocked in games | Check the rules in Phase 0; practice-only use is still valuable |
| Kaggle data terms | No commercial use of trained models | Read the rules first; swap to permissive data if needed |
| Ultralytics AGPL-3.0 | Source-disclosure duty for a closed product | Enterprise license, or a permissive detector (D-FINE, RT-DETR, YOLOX) |
| Described as “concussion detection” | Can be treated as a medical device; liability if trusted as a diagnosis | Position it as an impact-flagging tool with human review; get regulatory advice before selling |

**Open decisions for Phase 0**

- [ ] Sport, level and coverage area (one end zone, full field, practice drill area)
- [ ] Markers on game helmets allowed, or practice only
- [ ] Camera model, lens and mounting positions
- [ ] Acceptance targets confirmed (Overview table)
- [ ] Detector license path: AGPL, Ultralytics Enterprise, or permissive model
- [ ] Who receives alerts on the sideline, and what they do with them

## Sources

- [JetPack 7.2.1 released – JetsonHacks](https://jetsonhacks.com/2026/08/12/jetpack-7-2-1-released/)
- [What's new in NVIDIA JetPack 7.2 – Premio](https://premioinc.com/blogs/blog/whats-new-in-nvidia-jetpack-7-2)
- [Ultralytics YOLO26 on NVIDIA Jetson with DeepStream](https://docs.ultralytics.com/guides/deepstream-nvidia-jetson)
- [YOLO26: key architectural enhancements and benchmarking (arXiv 2509.25164)](https://arxiv.org/abs/2509.25164)
- [YOLOv8 vs YOLO26 on Jetson Orin Nano in C++ / TensorRT – Hackster](https://www.hackster.io/qwe018931/pushing-limits-yolov8-vs-v26-on-jetson-orin-nano-b89267)
- [NFL 1st and Future – Impact Detection (Kaggle)](https://www.kaggle.com/c/nfl-impact-detection)
- [Kaggle NFL Impact Detection summary – Speaker Deck](https://speakerdeck.com/kzykmyzw/kaggle-nfl-1st-and-future-impact-detection)
- [Kuo et al. 2018, Comparison of video-based and sensor-based head impact exposure, PLoS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC6007917)
