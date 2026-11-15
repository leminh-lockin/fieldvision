# Head impact detection (Jetson Orin Nano)

Flags high-risk head impacts from high-fps video within ~1 s and sends a clip to a human for
review. Helmet rotation comes from AprilTag markers (no self-made training set). **It does
not diagnose concussion**; it is an impact-flagging tool with human review.

Spec: [`docs/spec.md`](docs/spec.md). Decisions and deviations: [`docs/decisions.md`](docs/decisions.md).

## Layout

```text
configs/      camera.yaml, helmet_tags.yaml, thresholds.yaml (starts EMPTY), pipeline.yaml
calibration/  charuco_calibrate.py, make_tag_map.py (nominal map + print sheets), tag_map_solver.py
training/     train.py + export.py (helmet detector), impact_classifier.py (optional Model 2)
prototype/    headimpact/: the Python pipeline (reference for the C++ runtime)
runtime/      C++17 production pipeline: capture/ detect/ track/ pose/ kinematics/ events/ clips/
tools/        run.py, record.py, sync_imu.py, replay.py, eval.py, tune_thresholds.py, sideline.py
tests/        unit tests + replay regression suite (tests/sessions/)
docker/       Dockerfile.jp72 (JetPack 7.2), Dockerfile.jp62, Dockerfile.dev (x86 / CI)
src/fv/, scripts/   earlier NFL work: dataset conversion, detector training / evaluation
```

## Pipeline

capture (CLOCK_MONOTONIC stamps) → detector (latest frame only; may drop) → ByteTrack (boxes
predicted for every frame) → pose pool (AprilTag in the helmet crop + solvePnP, every frame,
never dropped) → fixed-lag ESKF/RTS smoother (250 ms) → ω, Δω, linear Δv, contact → candidate
(300 ms decision window) → scoring (high / medium / low) → de-dup (500 ms per track),
two-camera merge (50 ms) → SQLite event log + MQTT `impact/alerts`; the clip (2 s pre / 2 s post,
cut from rolling 1 s H.264 segments) follows on `impact/clips`.

## Quick start (laptop)

```bash
make install                         # Python env (uv), incl. scipy, pupil-apriltags, paho-mqtt
make test                            # unit tests (Python)
make runtime-test                    # build the C++ runtime (fetches Eigen, AprilTag, yaml-cpp...) + tests
make replay                          # render the synthetic suite, run it, compare with the baseline
```

Run on a recorded session (directory layout in `prototype/headimpact/session.py`):

```bash
.venv/bin/python tools/run.py --session data/sessions/bench_01 --detector tags -v
runtime/build/head_impact --session data/sessions/bench_01 --detector tags --out data/runs/bench_01
.venv/bin/python tools/eval.py data/sessions/bench_01 --outputs data/runs/bench_01
```

## Phase 1 bench workflow

1. `calibration/charuco_calibrate.py --make-board board.png`, print, film it at the production
   resolution and focus; `--video calib.mkv` writes `configs/camera.yaml` (RMS must be < 0.5 px).
2. `calibration/make_tag_map.py --print-sheets out/` prints tag36h11 sheets (helmet h = IDs
   4h..4h+3: left, right, back, top). Mount them on flat rigid plates.
3. Photograph each helmet from 30+ angles; `calibration/tag_map_solver.py --helmet 7 --images
   'photos/*.png' --update configs/helmet_tags.yaml` measures its tag map.
4. Record with the IMU helmet: `tools/record.py --camera 0 --out data/sessions/bench_01
   --imu imu.csv:7`; flash the LED and tap the helmet at start and end.
5. `tools/sync_imu.py data/sessions/bench_01` aligns the IMU clock (then `--align-rotation`
   after one pipeline run to estimate the IMU→helmet rotation).
6. Run the pipeline, then `tools/eval.py` (orientation error, ω error, coverage, recall, latency
   against the spec's gates).
7. `tools/tune_thresholds.py data/sessions/bench_* --recall 0.95 --high-ref <rad/s> --write
   configs/thresholds.yaml --version thresholds@v1`. Until then every numeric trigger is OFF
   (null), and only lost-orientation-during-contact and proximity events are produced.
8. Add each session to `tests/sessions/suite.yaml`; `make replay-baseline` on a release.

## On the Jetson

```bash
docker build -f docker/Dockerfile.jp72 -t head-impact:jp72 .
# engines are device-specific: build them on the Jetson
docker run --rm --runtime nvidia -v /data:/data head-impact:jp72 \
  python3 training/export.py --weights /data/models/best.pt          # FP16 (add --int8 --data ...)
docker run --rm -it --runtime nvidia --network host --privileged \
  -v /tmp/argus_socket:/tmp/argus_socket -v /data:/data head-impact:jp72 \
  head_impact --csi 0 --detector trt --engine /data/models/best.engine --mqtt --out /data/runs/live
```

The entrypoint sets MAXN SUPER and `jetson_clocks`. `tools/run.py` logs `tegrastats` every
second when it is available. Sideline: `tools/sideline.py listen --host <jetson>`; review queue:
`tools/sideline.py queue|label`.

## Status (what is verified, what is not)

Verified on this laptop (no Jetson, no camera, no IMU yet):

- 70 Python tests and the C++ unit tests pass. The Python and C++ pipelines agree on the
  synthetic impact and collision sessions.
- Synthetic replay suite (rendered tagged helmets at 2 m, 1280×800, 120 fps, 30 px tags):
  static orientation error 0.6–1.4° median (gate ≤ 3°), ω error 3–9 % of peak in fast motion
  (gate ≤ 15 %), trigger recall 100 % on 6 impacts with 0 false triggers, impact→decision
  latency ≈ 0.6 s (budget ≈ 0.7 s). See `reports/replay.json`.
- These are synthetic results. They check the code, not the method: Gate A needs the real
  bench (real tags, blur, lighting, IMU).

Not verified, because it needs the hardware: GStreamer/NVMM capture, NVENC segments, the
TensorRT detector path, the 120 fps throughput on the Orin Nano, MQTT against a broker, and
anything that needs real bench data (thresholds, the IMU sync on real recordings).
