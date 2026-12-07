# notes

stuff that differs from the spec or wasn't in it

- put everything inside the existing fieldvision repo, the NFL detector work is the detector part
- python prototype is the reference, C++ runtime is a port. both write the same poses.csv /
  smoothed.csv / run.json / events.sqlite so eval.py works on either. C++ bytetrack uses greedy
  IoU matching instead of hungarian (good enough)
- thresholds.yaml ships with nulls (spec says no made up numbers). null = trigger off.
  tests use tests/sessions/thresholds_synthetic.yaml - don't use that for real
- spec doesn't say what "low" is. I'm using: contact with no kinematic trigger, or a single
  trigger the classifier downgrades. lost orientation during contact is always medium
- smoother: accel psd 1e3 + bump Q x400 when NIS > 16. got ~3.4% omega error vs 9% with 4e4 on
  synthetic. needs retuning on bench data
- gaps > 25ms = unknown (no interpolation), > 250ms = reset filter, smoothed |w| > 120 rad/s = unknown
- single tag IPPE: the two solutions are mirror images and for small tags the right one only
  fits ~1.4x better. only accept if the other is >= 1.3x worse, else unknown. prev pose only used
  if < 100ms old so one bad pose can't lock everything out. (found from a false high in the
  C++ vs python comparison; ratio 3 broke the static session)
- clips: laptop re-encodes with ffmpeg, jetson just stream copies whole segments (clip can start
  up to 1s early, there's a .frames.csv next to it with the times)
- `--detector tags` = boxes from full frame apriltag, for bench/testing without a model.
  loses fully occluded helmets, boxes jump when tags appear/disappear, and it's slow (35-85ms/frame)
  so in threaded mode it only runs ~1/16 frames and the linear dv trigger goes off falsely.
  linear trigger assumes the detector runs every 1-2 frames
- tracker keeps snapshots so the pose thread never predicts boxes backwards in time (threaded
  replay was losing tags around impacts before this)
- impact classifier: (2+1)D resnet18 on NFL impact clips, 9x96x96, split by game. val AP 0.69
  on 10 held out games, so weak. ~0.14 on synthetic renders. keep T_negative null until it's
  checked on our own footage. NFL data is non-commercial only

## still open (phase 0)

sport/coverage, tags on game helmets or practice only, camera/lens/mount, acceptance targets,
detector license (ultralytics is AGPL), who gets the alerts
