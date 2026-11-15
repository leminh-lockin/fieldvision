"""Unit quaternions, Hamilton convention, stored as (w, x, y, z).

Every function takes and returns float arrays of shape (4,) (or (N, 4) where noted).
`check` is the boundary check the spec asks for at every module boundary: it raises on a
non-finite or non-unit quaternion instead of silently renormalising garbage.

Conventions
-----------
- q maps body-frame vectors to the world (camera) frame: v_world = R(q) v_body.
- Local (body-frame) perturbation: q_true = q ⊗ Exp(dtheta).
- Exp/Log here are the rotation-vector versions: Exp(phi) is the quaternion of a rotation by
  |phi| about phi/|phi|, Log(q) returns that rotation vector (so Log = 2 * quaternion log).
  Body angular velocity between q_t and q_{t+1}:  omega = Log(q_t^-1 ⊗ q_{t+1}) / dt,
  which is the spec's  (2/dt) * log(q_t^-1 ⊗ q_{t+1})  with the half-angle log.
"""

from __future__ import annotations

import numpy as np

UNIT_TOL = 1e-6


def check(q: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    q = np.asarray(q, float)
    if q.shape[-1] != 4 or not np.all(np.isfinite(q)):
        raise ValueError(f"not a finite quaternion: {q}")
    n = np.linalg.norm(q, axis=-1)
    if np.any(np.abs(n - 1.0) > tol):
        raise ValueError(f"quaternion not unit-norm (|q|={n})")
    return q


def normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0])


def conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


inv = conj  # unit quaternions only


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b (broadcasts over leading axes)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def exp(phi: np.ndarray) -> np.ndarray:
    """Rotation vector (rad) -> unit quaternion."""
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi, axis=-1, keepdims=True)
    half = 0.5 * th
    # sin(th/2)/th, with its Taylor series near 0
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(th > 1e-8, np.sin(half) / np.where(th > 0, th, 1.0), 0.5 - th**2 / 48.0)
    return np.concatenate([np.cos(half), k * phi], axis=-1)


def log(q: np.ndarray) -> np.ndarray:
    """Unit quaternion -> rotation vector (rad), shortest rotation (|angle| <= pi)."""
    q = np.asarray(q, float)
    q = np.where(q[..., :1] < 0, -q, q)  # q and -q are the same rotation
    w = np.clip(q[..., :1], -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    th = 2.0 * np.arctan2(s, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(s > 1e-10, th / np.where(s > 0, s, 1.0), 2.0 / w)
    return k * v


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) of a^-1 ⊗ b."""
    d = np.abs(np.sum(np.asarray(a, float) * np.asarray(b, float), axis=-1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, float)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion with w >= 0 (Shepperd's method)."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = normalize(np.array(q))
    return -q if q[0] < 0 else q


def from_rvec(rvec: np.ndarray) -> np.ndarray:
    """OpenCV Rodrigues vector -> quaternion (same thing as exp)."""
    return exp(np.asarray(rvec, float).reshape(3))


def to_rvec(q: np.ndarray) -> np.ndarray:
    return log(q)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return to_matrix(q) @ np.asarray(v, float)


def same_hemisphere(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Return q or -q, whichever is closer to ref (for averaging / continuity)."""
    return -q if np.dot(q, ref) < 0 else q


def angular_velocity(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Body-frame angular velocity between consecutive orientations.

    q: (N, 4), t: (N,) seconds. Returns (N-1, 3) rad/s at the interval midpoints.
    """
    q = np.asarray(q, float)
    dq = mul(conj(q[:-1]), q[1:])
    dt = np.diff(np.asarray(t, float))
    return log(dq) / dt[:, None]


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
