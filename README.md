# fieldvision

Head impact detection from high fps video, meant to run on a Jetson Orin Nano. Helmets get
AprilTags, we solve the helmet pose every frame, smooth it, and flag big rotations / hits so
someone on the sideline can look at the clip. Not a concussion detector, just flags hits for review.

Spec is in `docs/spec.md`, my notes on stuff that changed from the spec are in `docs/notes.md`.

## what's where

- `src/fv`, `scripts/` - older NFL dataset work (detector training, eval, tracking experiments)
- `prototype/headimpact` - python version of the pipeline, easier to debug
- `runtime/` - C++ port for the Jetson (same configs and output files as the python one)
- `calibration/` - charuco camera calib, tag map + printable tag sheets
- `training/` - detector training/export, small impact classifier
- `tools/` - run / record / replay / eval / threshold tuning / sideline listener
- `configs/` - camera, tag map, thresholds (empty until we have bench data), pipeline settings
- `docker/` - images for JetPack 7.2 / 6.2 and a dev one

Rough flow: capture -> detector -> bytetrack -> apriltag + solvePnP per helmet -> ESKF +
fixed lag smoother -> triggers (omega, delta omega, linear dv, contact) -> score -> sqlite +
mqtt alert, then a 4s clip.

## running it

```bash
make install
make test
make runtime-test   # builds the C++ side + its tests
make replay         # synthetic sessions vs baseline
```

On a recorded session:

```bash
.venv/bin/python tools/run.py --session data/sessions/bench_01 --detector tags -v
runtime/build/head_impact --session data/sessions/bench_01 --detector tags --out data/runs/bench_01
.venv/bin/python tools/eval.py data/sessions/bench_01 --outputs data/runs/bench_01
```

## bench setup (todo once hardware arrives)

1. calibrate: `calibration/charuco_calibrate.py --make-board board.png`, film it, then
   `--video calib.mkv` (want RMS < 0.5px)
2. print tags with `calibration/make_tag_map.py --print-sheets out/` (helmet h = ids 4h..4h+3)
3. photo each helmet from lots of angles, `calibration/tag_map_solver.py --helmet 7 --images 'photos/*.png' --update configs/helmet_tags.yaml`
4. record with the IMU helmet (`tools/record.py ... --imu imu.csv:7`), flash LED + tap at start and end
5. `tools/sync_imu.py` to line up the clocks
6. run + `tools/eval.py`
7. `tools/tune_thresholds.py` to fill in `configs/thresholds.yaml`

## jetson

```bash
docker build -f docker/Dockerfile.jp72 -t head-impact:jp72 .
docker run --rm --runtime nvidia -v /data:/data head-impact:jp72 \
  python3 training/export.py --weights /data/models/best.pt
docker run --rm -it --runtime nvidia --network host --privileged \
  -v /tmp/argus_socket:/tmp/argus_socket -v /data:/data head-impact:jp72 \
  head_impact --csi 0 --detector trt --engine /data/models/best.engine --mqtt --out /data/runs/live
```

## status

Only tested on my laptop so far, no Jetson/camera/IMU yet. On the synthetic sessions orientation
error is ~1 deg, omega error 3-9% of peak, all 6 impacts caught with no false triggers, ~0.6s
latency. That's synthetic though so it mostly just shows the code works.

On real NFL clips (no tags, so only the box based triggers) it's pretty bad, ~half the labelled
impacts caught and lots of false flags. Which is kind of the point of using tags.

Still untested: gstreamer capture, NVENC, TensorRT path, real 120fps throughput, mqtt with a
real broker, thresholds from real data.
