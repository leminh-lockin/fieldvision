import numpy as np
import pytest

from fv.metric import Camera, position_sigma, positions, smooth_widths


def test_focal_length_from_fov():
    cam = Camera(1280, 720, hfov_deg=60.0)
    assert cam.f == pytest.approx(640 / np.tan(np.radians(30)))  # 1108.5 px
    assert Camera(1280, 720, hfov_deg=20.0).f > cam.f  # zoomed in -> longer focal length


def test_round_trip_projection():
    cam = Camera(1280, 720)
    world = np.array([[2.0, -0.5, 15.0], [-6.0, 1.2, 40.0]])
    w = cam.f * 0.28 / world[:, 2]
    u = cam.cx + cam.f * world[:, 0] / world[:, 2]
    v = cam.cy + cam.f * world[:, 1] / world[:, 2]
    assert positions(u, v, w, cam) == pytest.approx(world)


def test_across_ray_position_does_not_depend_on_assumed_fov():
    u, v, w = np.array([900.0]), np.array([200.0]), np.array([20.0])
    a = positions(u, v, w, Camera(1280, 720, 60.0))
    b = positions(u, v, w, Camera(1280, 720, 15.0))
    assert a[0, :2] == pytest.approx(b[0, :2])
    assert b[0, 2] / a[0, 2] == pytest.approx(Camera(1280, 720, 15.0).f / Camera(1280, 720).f)


def test_error_directions_differ_by_f_over_w():
    cam = Camera(1280, 720)
    s = position_sigma(np.array([20.0]), cam, sigma_px=1.0)
    assert s["across_m"][0] == pytest.approx(0.28 / 20)  # 1.4 cm
    assert s["along_m"][0] == pytest.approx(cam.f * 0.28 / 400)  # ~78 cm
    assert s["along_m"][0] / s["across_m"][0] == pytest.approx(cam.f / 20)


def test_smooth_widths_rejects_jitter_and_handles_gaps():
    frames = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10])
    w = np.array([20, 20, 30, 20, 20, 21, 21, 21, 21.0])
    sm = smooth_widths(frames, w, window=5)
    assert sm[2] == 20  # outlier removed
    assert sm[-1] == 21


def test_box_width_jitter_off_axis_does_not_fake_across_ray_velocity():
    """Regression on a real trace (57583_000082_Endzone, frames 70-94, one tracked helmet).

    The helmet sits ~224 px right of centre and its centre moves smoothly (~1 px/frame),
    but its box shrinks 23 -> 16 px and recovers as the head turns. Differencing camera
    X = (u - cx) * D / w turned that into a fake velocity change of metres per second.
    Across-ray motion is angular motion times range, du * D / w, with the scale held fixed
    over the fit window: the same trace then shows well under 1 m/s.
    """
    from fv.kinematics import delta_v
    from fv.metric import across_ray_positions

    u = [
        854.0,
        854.9,
        856.2,
        857.2,
        858.0,
        858.6,
        860.2,
        861.3,
        862.9,
        863.6,
        863.6,
        862.9,
        864.0,
        864.5,
        865.2,
        865.7,
        865.6,
        865.0,
        864.2,
        863.2,
        862.9,
        862.5,
        862.2,
        861.6,
        860.6,
    ]
    v = [
        316.9,
        317.0,
        317.0,
        317.1,
        317.5,
        317.6,
        316.5,
        314.7,
        313.8,
        313.4,
        313.8,
        314.0,
        313.3,
        311.8,
        310.3,
        309.7,
        309.2,
        308.4,
        307.8,
        306.6,
        305.6,
        304.8,
        304.0,
        302.7,
        301.7,
    ]
    w = [
        21.3,
        21.5,
        21.0,
        20.7,
        20.5,
        20.0,
        21.3,
        22.7,
        23.0,
        21.5,
        19.3,
        17.0,
        16.4,
        16.2,
        16.8,
        17.3,
        17.3,
        18.4,
        19.0,
        18.8,
        19.1,
        19.0,
        19.1,
        20.0,
        19.9,
    ]
    fps, cam = 59.94, Camera(1280, 720)
    t = np.arange(len(u)) / fps
    ws = smooth_widths(np.arange(len(u)), np.array(w))
    xyz = positions(np.array(u), np.array(v), ws, cam)
    centres = np.stack([u, v], 1)
    fake, real = [], []
    for k in range(6, len(u) - 6):
        fake.append(delta_v(t, xyz[:, :2], t[k], window=6, min_frames=4).magnitude)
        across = across_ray_positions(centres, ws, t, t[k])
        real.append(delta_v(t, across, t[k], window=6, min_frames=4).magnitude)
    print(f"camera-X delta-V max {max(fake):.2f} m/s, across-ray max {max(real):.2f} m/s")
    assert max(fake) > 3.0  # the bug: metres per second out of a head turn
    # What remains is the centre's real pixel motion (v turns from 0 to -1.5 px/frame),
    # not the width swing.
    assert max(real) < 1.5
    assert max(real) < max(fake) / 3
