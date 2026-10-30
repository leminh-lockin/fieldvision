"""Impact candidates on synthetic tracks in pixel space."""

import numpy as np

from fv.impact import build_states, find_candidates
from fv.metric import Camera
from fv.track import Track

FPS = 59.94
CAM = Camera(1280, 720)
W = 20.0  # px helmet width -> 1.4 cm per px across the ray


def make_track(tid, x0, vx_px, frames, kick_frame=None, kick_px=0.0, y=360.0, seed=0):
    """Helmet moving at vx_px px/frame; at kick_frame its velocity changes by kick_px."""
    rng = np.random.default_rng(seed)
    tr = Track(tid)
    x = x0
    for f in frames:
        v = vx_px + (kick_px if kick_frame is not None and f > kick_frame else 0.0)
        x += v
        cx, cy = x + rng.normal(0, 0.5), y + rng.normal(0, 0.5)
        tr.frames.append(f)
        tr.boxes.append(np.array([cx - W / 2, cy - W / 2, cx + W / 2, cy + W / 2]))
        tr.conf.append(0.9)
    return tr


def states(*tracks):
    return build_states({t.id: t for t in tracks}, FPS, CAM, 0.28)


FRAMES = list(range(1, 121))
# a starts at 400 and moves 2 px/frame, so at frame 60 it is at 520, one width from b (540).
# 0.28 m / 20 px = 1.4 cm/px; 2 px/frame = 1.68 m/s. A kick of -4 px/frame = 3.4 m/s.


def test_collision_of_two_close_helmets_fires():
    a = make_track(1, 400, 2.0, FRAMES, kick_frame=60, kick_px=-4.0, seed=1)
    b = make_track(2, 500 + 2 * W, 0.0, FRAMES, kick_frame=60, kick_px=2.0, y=365, seed=2)
    cands = find_candidates(states(a, b))
    assert any(abs(c.frame - 60) <= 2 and {c.track_a, c.track_b} == {1, 2} for c in cands)


def test_far_apart_velocity_change_does_not_fire():
    a = make_track(1, 100, 2.0, FRAMES, kick_frame=60, kick_px=-4.0, seed=1)
    b = make_track(2, 900, 0.0, FRAMES, seed=2)
    assert find_candidates(states(a, b)) == []


def test_close_but_steady_does_not_fire():
    a = make_track(1, 400, 1.0, FRAMES, seed=1)
    b = make_track(2, 400 + 1.5 * W, 1.0, FRAMES, seed=2)
    assert find_candidates(states(a, b)) == []


def test_one_candidate_per_event_not_per_frame():
    a = make_track(1, 400, 2.0, FRAMES, kick_frame=60, kick_px=-4.0, seed=1)
    b = make_track(2, 500 + 2 * W, 0.0, FRAMES, kick_frame=60, kick_px=2.0, y=365, seed=2)
    near60 = [c for c in find_candidates(states(a, b)) if abs(c.frame - 60) <= 10]
    assert len(near60) == 1
    assert near60[0].n_frames_flagged >= 2


def test_partner_hidden_at_contact_still_counts():
    a = make_track(1, 400, 2.0, FRAMES, kick_frame=60, kick_px=-4.0, seed=1)
    b = make_track(2, 540, 0.0, [f for f in FRAMES if not 57 <= f <= 63], y=365, seed=2)
    cands = find_candidates(states(a, b))
    assert any(abs(c.frame - 60) <= 2 and {c.track_a, c.track_b} == {1, 2} for c in cands)


def test_long_flagged_run_keeps_the_impact_peak():
    # a second, larger velocity change 15 frames later on the same pair must not swallow
    # the first one
    tr = make_track(1, 400, 2.0, FRAMES, kick_frame=60, kick_px=-2.0, seed=1)
    for k, f in enumerate(tr.frames):
        if f > 75:
            tr.boxes[k] = tr.boxes[k] + np.array([1, 0, 1, 0]) * 6.0 * (f - 75)
    b = make_track(2, 540, 0.0, FRAMES, y=365, seed=2)
    frames = sorted(c.frame for c in find_candidates(states(tr, b)))
    assert any(abs(f - 60) <= 2 for f in frames), frames
    assert any(abs(f - 75) <= 2 for f in frames), frames
