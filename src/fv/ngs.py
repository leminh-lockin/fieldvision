"""Ground truth from NFL Next Gen Stats (NGS) tracking: alignment and error decomposition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

YARD_M = 0.9144


def video_frame_of_step(step: np.ndarray, snap_s: float, fps: float) -> np.ndarray:
    """Fractional 1-based video frame at which tracking step `step` was sampled."""
    return (snap_s + 0.1 * np.asarray(step, float)) * fps + 1.0


@dataclass(frozen=True)
class Rigid:
    R: np.ndarray  # (3, 3) rotation, camera -> field
    t: np.ndarray  # (3,)

    def apply(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p, float) @ self.R.T + self.t

    @property
    def camera_position(self) -> np.ndarray:
        """Camera centre in field coordinates (metres)."""
        return self.t.copy()


def kabsch(src: np.ndarray, dst: np.ndarray) -> Rigid:
    """Least-squares rigid transform (proper rotation, no scale) with R src + t ~ dst."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return Rigid(R, cd - R @ cs)


def lift(xy: np.ndarray) -> np.ndarray:
    """Field (x, y) metres -> (x, y, 0)."""
    xy = np.asarray(xy, float)
    return np.column_stack([xy, np.zeros(len(xy))])


def ray_axes(T: Rigid, p_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors on the field plane: along the viewing ray (its horizontal direction)
    and across it, for each camera-frame point."""
    ray = np.asarray(p_cam, float)
    ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    h = (ray @ T.R.T)[:, :2]
    along = h / np.linalg.norm(h, axis=1, keepdims=True)
    across = np.column_stack([-along[:, 1], along[:, 0]])
    return along, across


def decompose(T: Rigid, p_cam: np.ndarray, xy_true: np.ndarray) -> dict[str, np.ndarray]:
    """Field-plane residual (truth - ours) split along / across the viewing ray."""
    pred = T.apply(p_cam)[:, :2]
    r = np.asarray(xy_true, float) - pred
    along, across = ray_axes(T, p_cam)
    return {
        "residual": r,
        "along": (r * along).sum(1),
        "across": (r * across).sum(1),
        "along_axis": along,
        "across_axis": across,
    }


def facing_offset(residual: np.ndarray, orientation_deg: np.ndarray) -> dict:
    """Fit residual = b + k_f * u_face + k_s * u_side, the helmet-vs-pads offset in each
    player's own frame. Both facing and side terms are fitted so the result does not depend
    on the NGS orientation convention (0 deg = +y, clockwise). Returns the coefficients and
    the residual with the fitted bias removed."""
    o = np.radians(np.asarray(orientation_deg, float))
    face = np.column_stack([np.sin(o), np.cos(o)])
    side = np.column_stack([np.cos(o), -np.sin(o)])
    n = len(o)
    # unknowns: bx, by, k_f, k_s
    A = np.zeros((2 * n, 4))
    A[0::2, 0] = 1
    A[1::2, 1] = 1
    A[0::2, 2], A[1::2, 2] = face[:, 0], face[:, 1]
    A[0::2, 3], A[1::2, 3] = side[:, 0], side[:, 1]
    y = np.asarray(residual, float).reshape(-1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    bias = (A @ coef).reshape(n, 2)
    return {
        "b": coef[:2],
        "k_face": float(coef[2]),
        "k_side": float(coef[3]),
        "offset_m": float(np.hypot(coef[2], coef[3])),
        "bias": bias,
        "scatter": np.asarray(residual, float) - bias,
    }


def link_tracks(
    track_boxes: dict[int, dict[int, np.ndarray]],
    ref_boxes: dict[int, list[tuple[str, np.ndarray]]],
    iou_thr: float = 0.5,
    min_votes: int = 10,
    min_agreement: float = 0.6,
) -> dict[int, dict]:
    """Majority-vote link of track IDs to reference identities.

    track_boxes: {track_id: {frame: xyxy}}; ref_boxes: {frame: [(identity, xyxy), ...]}.
    A track is linked if it has >= min_votes IoU matches and >= min_agreement of them agree.
    """
    from fv.evaluate import iou_matrix

    out = {}
    for tid, frames in track_boxes.items():
        votes: dict[str, int] = {}
        for f, b in frames.items():
            refs = ref_boxes.get(f)
            if not refs:
                continue
            ious = iou_matrix(np.asarray(b, float)[None], np.stack([r[1] for r in refs]))[0]
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr:
                votes[refs[j][0]] = votes.get(refs[j][0], 0) + 1
        n = sum(votes.values())
        if n < min_votes:
            continue
        ident, k = max(votes.items(), key=lambda kv: kv[1])
        if k / n >= min_agreement:
            out[tid] = {"identity": ident, "votes": n, "agreement": k / n}
    return out


def camera_from_homography(
    xy: np.ndarray, uv: np.ndarray, cx: float, cy: float, ransac_px: float | None = None
) -> dict:
    """Calibrate a pinhole camera (square pixels, principal point at the image centre, one
    unknown focal length) from points on one plane: field (x, y) -> pixel (u, v).

    H = lambda K [r1 r2 t]; with M = K^-1 H, r1 ⟂ r2 and |r1| = |r2| give two estimates
    of f^2 (Zhang's single-view constraints), combined in least squares.
    Returns {f, R (field-plane -> camera), t, H, inliers}.
    """
    import cv2

    xy = np.asarray(xy, np.float64)
    uv = np.asarray(uv, np.float64)
    if ransac_px is None:
        H, mask = cv2.findHomography(xy, uv, 0)
        mask = np.ones(len(xy), bool)
    else:
        H, mask = cv2.findHomography(xy, uv, cv2.RANSAC, ransac_px)
        mask = mask.ravel().astype(bool)
    Hc = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]]) @ H  # principal point -> origin
    h = Hc
    # f^2 * a + b = 0 for each constraint
    a1, b1 = h[0, 0] * h[0, 1] + h[1, 0] * h[1, 1], h[2, 0] * h[2, 1]
    a2 = h[0, 0] ** 2 + h[1, 0] ** 2 - h[0, 1] ** 2 - h[1, 1] ** 2
    b2 = h[2, 0] ** 2 - h[2, 1] ** 2
    # minimise (a1 + b1 f^2)^2 + (a2 + b2 f^2)^2 over g = f^2
    g = -(a1 * b1 + a2 * b2) / (b1**2 + b2**2)
    if g <= 0:
        raise ValueError("homography gives no real focal length (degenerate view)")
    f = float(np.sqrt(g))
    M = np.diag([1 / f, 1 / f, 1.0]) @ Hc
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if (lam * M[:, 2])[2] < 0:  # the plane must be in front of the camera
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    return {"f": f, "R": R, "t": t, "H": H, "cx": cx, "cy": cy, "inliers": mask}


def project(cam: dict, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Field-plane points -> (pixel uv, camera-frame depth Z)."""
    xy = np.asarray(xy, float)
    P = np.column_stack([xy, np.zeros(len(xy))]) @ cam["R"].T + cam["t"]
    uv = np.column_stack(
        [cam["cx"] + cam["f"] * P[:, 0] / P[:, 2], cam["cy"] + cam["f"] * P[:, 1] / P[:, 2]]
    )
    return uv, P[:, 2]
