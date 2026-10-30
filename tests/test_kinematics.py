"""Synthetic tests for delta-V. 1 cm Gaussian position noise, 59.94 fps, 100 seeds."""

import numpy as np
import pytest

from fv.kinematics import delta_v, fit_velocity

FPS = 59.94
DT = 1 / FPS
SIGMA = 0.01  # m
V_BEFORE = np.array([3.0, 0.5, 0.0])
DV_TRUE = np.array([-2.5, 1.0, 0.0])  # |dv| = 2.69 m/s, a moderate helmet impact
T_CONTACT = 1.0037  # deliberately not on a frame boundary
CONTACT_S = 0.015  # impact duration ~10-20 ms: about one frame at 60 fps


def trajectory(t: np.ndarray) -> np.ndarray:
    """Constant velocity, then a linear velocity ramp over CONTACT_S, then constant again."""
    s = np.clip((t - T_CONTACT) / CONTACT_S, 0, 1)
    # position = integral of v(t); during the ramp v = V_BEFORE + s * DV_TRUE
    ramp = np.where(
        t < T_CONTACT, 0.0, np.where(s < 1, 0.5 * s**2 * CONTACT_S, t - T_CONTACT - 0.5 * CONTACT_S)
    )
    return V_BEFORE[None, :] * t[:, None] + DV_TRUE[None, :] * ramp[:, None]


def frames(seconds: float = 2.0) -> np.ndarray:
    return np.arange(round(seconds * FPS)) * DT


def noisy(seed: int, t: np.ndarray) -> np.ndarray:
    return trajectory(t) + np.random.default_rng(seed).normal(0, SIGMA, (len(t), 3))


T_IMPACT = T_CONTACT + CONTACT_S / 2


def test_recovers_delta_v_within_half_metre_per_second_over_100_seeds():
    t = frames()
    errs = []
    for seed in range(100):
        r = delta_v(t, noisy(seed, t), T_IMPACT)
        assert r is not None
        errs.append(np.linalg.norm(r.dv - DV_TRUE))
    errs = np.array(errs)
    assert errs.max() < 0.5, f"worst error {errs.max():.3f} m/s"
    # and it is not just inside the bound: the typical error is a few cm/s
    assert np.median(errs) < 0.2


def test_reports_fit_residual_and_uncertainty():
    t = frames()
    r = delta_v(t, noisy(0, t), T_IMPACT)
    # rms is the residual *distance* (3 axes), so a correct fit gives ~sqrt(3) * sigma
    assert 1.0 * SIGMA < r.rms_before < 2.5 * SIGMA
    assert 1.0 * SIGMA < r.rms_after < 2.5 * SIGMA
    assert 0 < r.sigma_dv < 0.3
    assert r.n_before == r.n_after == 10


def test_bad_fit_shows_up_in_residual():
    # A track that curves hard in the window (e.g. an ID switch onto another player) is
    # not a straight line; its residual must stand out against the 1 cm noise floor.
    t = frames()
    p = noisy(0, t)
    p[:, 1] += 4.0 * (t - 1.0) ** 2 * 30  # strong curvature
    r = delta_v(t, p, T_IMPACT)
    assert r.rms_before > 5 * SIGMA


def test_too_few_frames_is_not_a_measurement():
    t = frames()
    p = noisy(0, t)
    near = (t > T_IMPACT - 4 * DT) & (t < T_IMPACT + 30 * DT)  # only 3 frames before the impact
    assert delta_v(t[near], p[near], T_IMPACT) is None
    near = (t > T_IMPACT - 30 * DT) & (t < T_IMPACT + 3 * DT)
    assert delta_v(t[near], p[near], T_IMPACT) is None


def test_tolerates_missing_frames():
    t = frames()
    p = noisy(1, t)
    keep = np.ones(len(t), bool)
    keep[[50, 52, 63, 64, 66]] = False  # detector dropouts around the impact
    r = delta_v(t[keep], p[keep], T_IMPACT)
    assert r is not None
    assert np.linalg.norm(r.dv - DV_TRUE) < 0.5


def test_fit_velocity_exact_on_clean_line():
    t = np.arange(10) * DT
    p = np.stack([2.0 * t + 1, -1.0 * t], 1)
    v, rms = fit_velocity(t, p)
    assert v == pytest.approx([2.0, -1.0])
    assert rms == pytest.approx(0, abs=1e-12)


def test_double_differencing_buries_the_impact_in_noise_which_is_why_we_fit_lines():
    """Acceleration by double differencing: a_k = (p[k+1] - 2 p[k] + p[k-1]) / dt^2.

    Its noise is sqrt(6) * sigma / dt^2 per axis = 88 m/s^2 (9 g) at 1 cm and 60 fps,
    on every frame. A 2.7 m/s impact can show up as at most dv/dt = 160 m/s^2, and here,
    with the contact straddling a frame boundary, as 98 m/s^2 split over two frames. Across
    a play some noise-only frame is louder than the impact: peak-picking on acceleration
    finds noise. The line fits above, on the same
    data, recover delta-V to a few cm/s.
    """
    t = frames()
    clean = trajectory(t)
    a_clean = np.linalg.norm(np.diff(clean, 2, axis=0), axis=1) / DT**2
    impact_signal = a_clean.max()
    impact_frames = a_clean > 1.0  # frames that see any of the contact

    noise_std, louder = [], 0
    for seed in range(100):
        a = np.diff(noisy(seed, t), 2, axis=0) / DT**2
        noise_std.append((a - np.diff(clean, 2, axis=0) / DT**2).std(axis=0).mean())
        if np.linalg.norm(a, axis=1)[~impact_frames].max() > impact_signal:
            louder += 1

    assert np.mean(noise_std) == pytest.approx(np.sqrt(6) * SIGMA / DT**2, rel=0.05)
    assert louder >= 95, f"noise beat the impact in only {louder}/100 plays"


def test_refine_impact_time_fixes_delta_v_measured_from_an_early_guess():
    """Candidate frames come out ~3 frames early on real clips, which puts part of the
    contact inside the 'after' window. The breakpoint (time minimising the two-line fit
    residual, jointly over both helmets) recovers the accuracy. Timing itself is only good
    to ~1-2 frames: the excluded contact interval makes the residual flat near the
    breakpoint, which is also why delta-V does not depend on it more precisely."""
    from fv.kinematics import refine_impact_time

    t = frames()
    other = -trajectory(t) * 0.5 + 3.0  # the opponent's helmet: opposite, smaller change
    guess = T_IMPACT - 3 * DT
    err_guess, err_refined, dt_err = [], [], []
    for seed in range(100):
        rng = np.random.default_rng(seed + 1000)
        pa = noisy(seed, t)
        pb = other + rng.normal(0, SIGMA, other.shape)
        t_hat = refine_impact_time([(t, pa), (t, pb)], guess, search_s=5 * DT)
        dt_err.append(abs(t_hat - T_IMPACT))
        err_guess.append(np.linalg.norm(delta_v(t, pa, guess).dv - DV_TRUE))
        err_refined.append(np.linalg.norm(delta_v(t, pa, t_hat).dv - DV_TRUE))
    assert max(err_refined) < 0.5
    assert np.median(err_refined) < 0.6 * np.median(err_guess)
    assert np.median(dt_err) <= 2 * DT
