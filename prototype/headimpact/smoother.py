"""Error-state Kalman filter on SO(3) x R^3 with a constant-angular-velocity model, plus a
Rauch-Tung-Striebel smoother: batch (whole session) and fixed-lag (streaming, ~250 ms).

State      q (helmet -> camera, unit quaternion), w (body-frame angular velocity, rad/s)
Model      q_{k+1} = q_k ⊗ Exp(w_k dt),   w_{k+1} = w_k + white angular acceleration
Error      dx = [dtheta, dw] with q_true = q ⊗ Exp(dtheta)  (local / body frame)
           dtheta_{k+1} ~= Exp(w dt)^T dtheta_k + dt dw_k   ->  F = [[R(w dt)^T, dt I], [0, I]]
Noise      Q from angular-acceleration PSD `accel_psd` (rad^2/s^3), the usual white-noise-
           acceleration block. When a measurement's normalised innovation (NIS) is far out
           (an impact: omega jumps within 1-2 frames) Q of that step is inflated by
           `maneuver_scale`, so the smoother follows the step instead of rounding it off.
Measure    a pose orientation with 3x3 covariance R (from the pose solve's reprojection
           Jacobian, so it reflects reprojection error and the number / size of tags).
           r = Log(q_pred^-1 ⊗ q_meas),  H = [I 0].

RTS on the manifold: the smoothed error relative to the FILTERED state at k is
           dx_s,k = G_k (x_s,k+1 ⊖ x_pred,k+1),   G_k = P_f,k F_k^T P_pred,k+1^-1
           x_s,k  = x_f,k ⊕ dx_s,k,              P_s,k = P_f,k + G (P_s,k+1 - P_pred,k+1) G^T

Frames with no valid pose are prediction-only steps. A gap longer than `max_bridge_s` makes
every frame in it `orientation_unknown` (never a guess); a gap longer than `gap_reset_s`
restarts the filter.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import quat


@dataclass
class _Step:
    t: float
    measured: bool
    q_f: np.ndarray
    w_f: np.ndarray
    P_f: np.ndarray
    # prediction INTO this step (from the previous step); None at a (re)start
    q_p: np.ndarray | None = None
    w_p: np.ndarray | None = None
    P_p: np.ndarray | None = None
    F: np.ndarray | None = None  # transition from the previous step to this one
    segment: int = 0


@dataclass
class SmoothedSample:
    t: float  # s (capture clock)
    q: np.ndarray | None  # None = orientation unknown
    w: np.ndarray | None  # smoother's angular velocity state, rad/s (body)
    sigma_w: float | None  # 1-sigma of |w| (rad/s), from the smoothed covariance
    measured: bool
    segment: int


def _boxplus(q, w, dx):
    return quat.normalize(quat.mul(q, quat.exp(dx[:3]))), w + dx[3:]


def _boxminus(q1, w1, q0, w0):
    """(q1, w1) ⊖ (q0, w0) in the local error parametrisation."""
    return np.concatenate([quat.log(quat.mul(quat.conj(q0), q1)), w1 - w0])


class OrientationFilter:
    """Forward ESKF; keeps every step so a smoother can run backward over them."""

    def __init__(
        self,
        accel_psd: float = 4.0e4,
        maneuver_nis: float = 16.0,
        maneuver_scale: float = 400.0,
        omega0_sigma: float = 20.0,
        max_bridge_s: float = 0.025,
        gap_reset_s: float = 0.25,
        keep: int | None = None,
        **_ignored,
    ):
        self.qa = float(accel_psd)
        self.nis_gate = float(maneuver_nis)
        self.m_scale = float(maneuver_scale)
        self.w0_sigma = float(omega0_sigma)
        self.max_bridge = float(max_bridge_s)
        self.gap_reset = float(gap_reset_s)
        self.steps: deque[_Step] = deque(maxlen=keep)
        self.segment = -1
        self.last_meas_t: float | None = None

    def _Q(self, dt, scale=1.0):
        q = self.qa * scale
        I3 = np.eye(3)
        return np.block([[q * dt**3 / 3 * I3, q * dt**2 / 2 * I3],
                         [q * dt**2 / 2 * I3, q * dt * I3]])

    def step(self, t: float, q_meas: np.ndarray | None = None, R: np.ndarray | None = None):
        """Advance to time t (s); fuse q_meas with covariance R if given."""
        last = self.steps[-1] if self.steps else None
        if q_meas is not None:
            q_meas = quat.check(q_meas)
        if last is None or (
            self.last_meas_t is not None and t - self.last_meas_t > self.gap_reset
        ):
            if q_meas is None:
                return None
            self.segment += 1
            P = np.zeros((6, 6))
            P[:3, :3] = R
            P[3:, 3:] = np.eye(3) * self.w0_sigma**2
            s = _Step(t, True, q_meas.copy(), np.zeros(3), P, segment=self.segment)
            self.steps.append(s)
            self.last_meas_t = t
            return s

        dt = t - last.t
        if dt <= 0:
            raise ValueError(f"non-increasing timestamps: {last.t} -> {t}")
        Rw = quat.to_matrix(quat.exp(last.w_f * dt))
        F = np.eye(6)
        F[:3, :3] = Rw.T
        F[:3, 3:] = np.eye(3) * dt
        q_p = quat.normalize(quat.mul(last.q_f, quat.exp(last.w_f * dt)))
        w_p = last.w_f.copy()
        P_p = F @ last.P_f @ F.T + self._Q(dt)

        q_f, w_f, P_f = q_p, w_p, P_p
        measured = False
        if q_meas is not None:
            r = quat.log(quat.mul(quat.conj(q_p), q_meas))
            S = P_p[:3, :3] + R
            nis = float(r @ np.linalg.solve(S, r))
            if nis > self.nis_gate:  # manoeuvre / impact: re-predict with inflated Q
                P_p = F @ last.P_f @ F.T + self._Q(dt, self.m_scale)
                S = P_p[:3, :3] + R
            K = P_p[:, :3] @ np.linalg.inv(S)
            dx = K @ r
            q_f, w_f = _boxplus(q_p, w_p, dx)
            IKH = np.eye(6)
            IKH[:, :3] -= K
            P_f = IKH @ P_p @ IKH.T + K @ R @ K.T  # Joseph form
            measured = True
            self.last_meas_t = t
        s = _Step(t, measured, q_f, w_f, P_f, q_p, w_p, P_p, F, self.segment)
        self.steps.append(s)
        return s


def rts(steps: list[_Step], q_end=None, w_end=None, P_end=None):
    """Backward RTS pass over consecutive steps of ONE segment. Returns [(q, w, P)]."""
    n = len(steps)
    out = [None] * n
    q_s, w_s, P_s = (
        (steps[-1].q_f, steps[-1].w_f, steps[-1].P_f) if q_end is None else (q_end, w_end, P_end)
    )
    out[-1] = (q_s, w_s, P_s)
    for k in range(n - 2, -1, -1):
        a, b = steps[k], steps[k + 1]
        G = a.P_f @ b.F.T @ np.linalg.inv(b.P_p)
        dx = G @ _boxminus(q_s, w_s, b.q_p, b.w_p)
        q_s, w_s = _boxplus(a.q_f, a.w_f, dx)
        P_s = a.P_f + G @ (P_s - b.P_p) @ G.T
        out[k] = (q_s, w_s, P_s)
    return out


def _samples(steps, smoothed, max_bridge):
    """Turn smoothed states into samples; frames deep inside a long gap -> unknown."""
    t_meas = np.array([s.t for s in steps if s.measured])
    res = []
    for s, (q, w, P) in zip(steps, smoothed, strict=True):
        if not s.measured:
            i = np.searchsorted(t_meas, s.t)
            before = t_meas[i - 1] if i > 0 else -np.inf
            after = t_meas[i] if i < len(t_meas) else np.inf
            if after - before > max_bridge + 1e-9:
                res.append(SmoothedSample(s.t, None, None, None, False, s.segment))
                continue
        sw = float(np.sqrt(max(np.trace(P[3:, 3:]), 0.0)))
        res.append(SmoothedSample(s.t, q, w, sw, s.measured, s.segment))
    return res


def smooth_batch(t, q_meas, R_meas, **params) -> list[SmoothedSample]:
    """Offline: filter + full RTS over a whole track. q_meas[i] may be None."""
    f = OrientationFilter(**params)
    for ti, qi, Ri in zip(t, q_meas, R_meas, strict=True):
        f.step(float(ti), qi, Ri)
    steps = list(f.steps)
    out = []
    i = 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1].segment == steps[i].segment:
            j += 1
        seg = steps[i : j + 1]
        # trailing prediction-only steps after the last measurement belong to no estimate
        out += _samples(seg, rts(seg), f.max_bridge)
        i = j + 1
    return out


class FixedLagSmoother:
    """Streaming smoother: push frames, get back samples `lag_s` late.

    After each push, the RTS pass runs backward over the last `lag` steps from the newest
    filtered state; the sample leaving the lag window is final and is returned.
    `flush()` returns the rest at the end of a track.
    """

    def __init__(self, lag_s: float = 0.25, fps: float = 120.0, **params):
        self.lag_n = max(1, int(round(lag_s * fps)))
        self.f = OrientationFilter(keep=self.lag_n + 2, **params)
        self.max_bridge = self.f.max_bridge
        self._emitted_t = -np.inf
        self._pending_unknown: list[float] = []

    def push(self, t: float, q_meas=None, R=None) -> list[SmoothedSample]:
        s = self.f.step(t, q_meas, R)
        out = []
        # Steps of an older segment still in the lag window are final once a gap ends it.
        old = [
            x for x in self.f.steps
            if (s is None or x.segment != s.segment) and x.t > self._emitted_t and x.t < t
        ]
        if old:
            out += self._final(old, rts(old))
        if s is None:  # no filter (before the first pose, or after a reset-length gap)
            out.append(SmoothedSample(t, None, None, None, False, -1))
            self._emitted_t = t
            return out
        steps = [x for x in self.f.steps if x.segment == s.segment]
        if len(steps) > self.lag_n:
            win = steps[-(self.lag_n + 1) :]
            out += self._final(win[:1], rts(win)[:1])
        return out

    def flush(self) -> list[SmoothedSample]:
        steps = [x for x in self.f.steps if x.t > self._emitted_t]
        if not steps:
            return []
        out = []
        for seg in sorted({x.segment for x in steps}):
            ss = [x for x in steps if x.segment == seg]
            out += self._final(ss, rts(ss))
        return out

    def _final(self, steps, smoothed):
        t_meas = np.array([x.t for x in self.f.steps if x.measured])
        res = []
        for s, (q, w, P) in zip(steps, smoothed, strict=True):
            if s.t <= self._emitted_t:
                continue
            self._emitted_t = s.t
            if not s.measured:
                i = np.searchsorted(t_meas, s.t)
                before = t_meas[i - 1] if i > 0 else -np.inf
                after = t_meas[i] if i < len(t_meas) else np.inf
                if after - before > self.max_bridge + 1e-9:
                    res.append(SmoothedSample(s.t, None, None, None, False, s.segment))
                    continue
            sw = float(np.sqrt(max(np.trace(P[3:, 3:]), 0.0)))
            res.append(SmoothedSample(s.t, q, w, sw, s.measured, s.segment))
        return res


def omega_from_samples(samples: list[SmoothedSample]):
    """Spec formula on consecutive smoothed orientations: w_t = Log(q_t^-1 ⊗ q_t+1) / dt.

    Returns (t_mid, omega (N, 3)) only for consecutive pairs that are both known and in the
    same filter segment; other intervals are NaN.
    """
    t = np.array([s.t for s in samples])
    w = np.full((max(len(samples) - 1, 0), 3), np.nan)
    for i in range(len(samples) - 1):
        a, b = samples[i], samples[i + 1]
        if a.q is not None and b.q is not None and a.segment == b.segment:
            w[i] = quat.log(quat.mul(quat.conj(a.q), b.q)) / (b.t - a.t)
    return (t[:-1] + t[1:]) / 2 if len(t) > 1 else t[:0], w
