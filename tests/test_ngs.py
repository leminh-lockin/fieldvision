import numpy as np
import pytest

from fv.ngs import (
    Rigid,
    decompose,
    facing_offset,
    kabsch,
    lift,
    link_tracks,
    video_frame_of_step,
)


def rot(yaw, tilt):
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    return Rz @ Rx


def test_step_to_frame():
    # snap at 5.000 s, 59.94 fps: step 0 -> frame 300.7, step 10 (1 s later) -> +59.94
    assert video_frame_of_step(0, 5.0, 59.94) == pytest.approx(5.0 * 59.94 + 1)
    assert video_frame_of_step(10, 5.0, 59.94) - video_frame_of_step(0, 5.0, 59.94) == (
        pytest.approx(59.94)
    )


def test_kabsch_recovers_rigid_transform_onto_field_plane():
    rng = np.random.default_rng(0)
    R, t = rot(0.7, -1.9), np.array([50.0, -12.0, 9.0])
    field = lift(rng.uniform([0, 0], [40, 25], (30, 2)))
    cam = (field - t) @ R  # inverse transform: camera-frame points
    tf = kabsch(cam, field)
    np.testing.assert_allclose(tf.R, R, atol=1e-9)
    assert tf.apply(cam) == pytest.approx(field, abs=1e-9)
    assert np.linalg.det(tf.R) == pytest.approx(1.0)


def test_kabsch_has_no_scale():
    rng = np.random.default_rng(1)
    field = lift(rng.uniform(0, 30, (20, 2)))
    R, t = rot(0.3, -2.0), np.array([10.0, 5.0, 8.0])
    cam = (field - t) @ R
    tf = kabsch(cam * 1.5, field)  # depth/scale error must show up as residual
    assert np.abs(tf.apply(cam * 1.5) - field).max() > 1.0


def test_decompose_along_and_across_the_ray():
    tf = Rigid(np.eye(3), np.zeros(3))  # camera frame == field frame
    p = np.array([[0.0, 10.0, 0.0]])  # ray points along +y on the field
    out = decompose(tf, p, np.array([[0.3, 10.5]]))
    assert out["along"][0] == pytest.approx(0.5)
    assert abs(out["across"][0]) == pytest.approx(0.3)


def test_facing_offset_separates_pad_offset_from_scatter():
    rng = np.random.default_rng(2)
    n = 400
    o = rng.uniform(0, 360, n)
    face = np.column_stack([np.sin(np.radians(o)), np.cos(np.radians(o))])
    true_offset = 0.25  # helmet 25 cm ahead of the pads
    resid = true_offset * face + rng.normal(0, 0.05, (n, 2))
    fit = facing_offset(resid, o)
    assert fit["offset_m"] == pytest.approx(true_offset, abs=0.02)
    assert fit["scatter"].std() == pytest.approx(0.05, abs=0.01)


def test_link_tracks_majority_vote():
    box = np.array([0, 0, 20, 20.0])
    other = np.array([100, 100, 120, 120.0])
    refs = {f: [("A", box), ("B", other)] for f in range(1, 31)}
    tracks = {
        1: {f: box + 1 for f in range(1, 31)},  # always A
        2: {f: (box if f <= 8 else other) for f in range(1, 31)},  # mostly B (22 of 30)
        3: {f: box + 1 for f in range(1, 5)},  # too few votes
        4: {f: (box if f % 2 else other) for f in range(1, 31)},  # 50/50: ambiguous
    }
    links = link_tracks(tracks, refs)
    assert links[1]["identity"] == "A"
    assert links[2]["identity"] == "B"
    assert 3 not in links and 4 not in links


def test_camera_from_homography_recovers_focal_pose_and_depth():
    from fv.ngs import camera_from_homography, project

    rng = np.random.default_rng(3)
    f, cx, cy = 2600.0, 640.0, 360.0  # a zoomed broadcast camera (~28 deg HFOV)
    # camera 60 m from the field plane centre, looking down 25 deg, panned
    yaw, pitch = np.radians(20), np.radians(-25)
    C = np.array([30.0, -55.0, 25.0])
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])  # field -> camera rows
    t = -R @ C
    xy = rng.uniform([20, 0], [60, 30], (40, 2))
    P = np.column_stack([xy, np.zeros(len(xy))]) @ R.T + t
    uv = np.column_stack([cx + f * P[:, 0] / P[:, 2], cy + f * P[:, 1] / P[:, 2]])
    cam = camera_from_homography(xy, uv + rng.normal(0, 0.5, uv.shape), cx, cy)
    assert cam["f"] == pytest.approx(f, rel=0.03)
    uv_hat, depth = project(cam, xy)
    assert np.abs(uv_hat - uv).max() < 3.0
    assert depth == pytest.approx(P[:, 2], rel=0.03)
