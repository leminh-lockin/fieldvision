"""Impact severity as change in velocity (delta-V), from video-rate positions.

Why delta-V and not peak acceleration
-------------------------------------
A helmet impact lasts about 10-20 ms. At 60 fps a frame is 16.7 ms, so the whole impact
falls inside one or two frames: there is no acceleration peak to observe, only a velocity
before and a different velocity after.

Acceleration is also a second derivative. Double differencing positions,
a_k = (p[k+1] - 2 p[k] + p[k-1]) / dt^2, amplifies position noise sigma to
sqrt(6) * sigma / dt^2 per axis: at 1 cm and 60 fps that is 88 m/s^2 (9 g) on EVERY
frame, while a 2.7 m/s impact appears as at most dv/dt = 160 m/s^2, and only 98 m/s^2
when the contact straddles two frames. Over a few seconds of play, noise-only frames beat
the impact in essentially every play (see
tests/test_kinematics.py::test_double_differencing_buries_the_impact_in_noise...).

So instead: fit a straight line to the N frames before the impact and the N frames after
(skipping the contact itself) and difference the two slopes. Least-squares fitting
averages noise down: the slope of an N-point fit has standard error
sigma / (dt * sqrt(N (N^2 - 1) / 12)), about 0.07 m/s for N = 10, 1 cm, 60 fps.
Delta-V is also what published helmet-impact videogrammetry studies report, so our
numbers are comparable to theirs.

A delta-V from a handful of points is not a measurement: `delta_v` returns None when
either window has fewer than `min_frames` frames. Every result carries its fit residuals
and a propagated uncertainty so bad fits (ID switches, occlusions, curved paths) can be
rejected downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_WINDOW = 10  # frames each side (~167 ms at 60 fps)
DEFAULT_MIN_FRAMES = 6
DEFAULT_EXCLUDE_S = 0.02  # half-width of the skipped contact interval around t_impact


def fit_velocity(t: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares straight line p(t) = p0 + v t, per axis.

    Returns (v, rms) where rms is the root-mean-square residual distance (same units as p).
    """
    t = np.asarray(t, float)
    p = np.asarray(p, float).reshape(len(t), -1)
    tc = t - t.mean()
    v = (tc[:, None] * (p - p.mean(0))).sum(0) / (tc**2).sum()
    resid = p - p.mean(0) - tc[:, None] * v
    rms = float(np.sqrt((resid**2).sum(1).mean()))
    return v, rms


def slope_sigma(t: np.ndarray, rms: float, dims: int) -> float:
    """Per-axis standard error of the fitted slope, using the residual as noise estimate."""
    n = len(t)
    if n <= 2:
        return float("inf")
    tc = np.asarray(t, float) - np.mean(t)
    # unbiased per-axis noise from the pooled residual (2 params per axis)
    s2 = rms**2 * n / dims / (n - 2)
    return float(np.sqrt(s2 / (tc**2).sum()))


@dataclass(frozen=True)
class DeltaV:
    dv: np.ndarray  # v_after - v_before, per axis (m/s if positions in m)
    v_before: np.ndarray
    v_after: np.ndarray
    n_before: int
    n_after: int
    rms_before: float  # fit residual RMS, position units
    rms_after: float
    sigma_dv: float  # 1-sigma uncertainty of |dv| from the fit residuals

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.dv))

    def to_dict(self) -> dict:
        return {
            "dv": [round(float(x), 4) for x in self.dv],
            "dv_magnitude": round(self.magnitude, 4),
            "v_before": [round(float(x), 4) for x in self.v_before],
            "v_after": [round(float(x), 4) for x in self.v_after],
            "n_before": self.n_before,
            "n_after": self.n_after,
            "rms_before": round(self.rms_before, 5),
            "rms_after": round(self.rms_after, 5),
            "sigma_dv": round(self.sigma_dv, 4),
        }


def delta_v(
    t: np.ndarray,
    p: np.ndarray,
    t_impact: float,
    window: int = DEFAULT_WINDOW,
    min_frames: int = DEFAULT_MIN_FRAMES,
    exclude_s: float = DEFAULT_EXCLUDE_S,
) -> DeltaV | None:
    """Delta-V across `t_impact` from line fits to the `window` samples on each side.

    t: (n,) sample times in seconds, increasing; gaps (missed detections) are fine.
    p: (n, d) positions. Samples within `exclude_s` of `t_impact` are skipped (the contact).
    Returns None if either side has fewer than `min_frames` samples.
    """
    t = np.asarray(t, float)
    p = np.asarray(p, float).reshape(len(t), -1)
    before = np.flatnonzero(t < t_impact - exclude_s)[-window:]
    after = np.flatnonzero(t > t_impact + exclude_s)[:window]
    if len(before) < min_frames or len(after) < min_frames:
        return None
    vb, rb = fit_velocity(t[before], p[before])
    va, ra = fit_velocity(t[after], p[after])
    d = p.shape[1]
    sb, sa = slope_sigma(t[before], rb, d), slope_sigma(t[after], ra, d)
    # per-axis sigma of dv is hypot(sb, sa); |dv| sigma ~ that for any direction
    return DeltaV(
        dv=va - vb,
        v_before=vb,
        v_after=va,
        n_before=len(before),
        n_after=len(after),
        rms_before=rb,
        rms_after=ra,
        sigma_dv=float(np.hypot(sb, sa)),
    )


def refine_impact_time(
    series: list[tuple[np.ndarray, np.ndarray]],
    t_guess: float,
    search_s: float = 0.085,
    window: int = DEFAULT_WINDOW,
    min_frames: int = DEFAULT_MIN_FRAMES,
    exclude_s: float = DEFAULT_EXCLUDE_S,
) -> float:
    """Impact time = breakpoint of a two-line fit, searched within +-search_s of t_guess.

    `series` holds (t, p) for each helmet in the collision; the cost is their summed squared
    fit residual, so both helmets agree on one contact time. Candidate times are midpoints
    between consecutive samples (contact happens between frames). Minimising residual,
    not maximising delta-V, so the choice does not bias delta-V upward.
    Falls back to t_guess if no candidate time has enough samples on both sides.
    """
    ts = np.unique(np.concatenate([np.asarray(t, float) for t, _ in series]))
    mids = (ts[1:] + ts[:-1]) / 2
    mids = mids[np.abs(mids - t_guess) <= search_s]
    best, best_cost = t_guess, np.inf
    for tm in mids:
        cost, ok = 0.0, True
        for t, p in series:
            r = delta_v(t, p, tm, window=window, min_frames=min_frames, exclude_s=exclude_s)
            if r is None:
                ok = False
                break
            cost += r.rms_before**2 * r.n_before + r.rms_after**2 * r.n_after
        if ok and cost < best_cost:
            best, best_cost = float(tm), cost
    return best
