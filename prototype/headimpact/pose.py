"""Helmet pose from AprilTag corners.

Per frame, per helmet track:
  >= 2 tags  -> all corners in one solvePnP (SQPNP), then LM refinement
  1 tag      -> SOLVEPNP_IPPE_SQUARE; of its two candidate poses keep the one closest to the
                previous accepted orientation (lowest reprojection error if there is none)
  gate       -> reject if RMS reprojection error > max_reproj_px, or if the change from the
                previous accepted pose implies |omega| > max_omega_rad_s. A rejected frame is
                `orientation_unknown`; it is never filled with a guess.

Output orientation q maps helmet-frame vectors into the camera frame (OpenCV camera frame:
x right, y down, z forward). Each pose carries a 3x3 covariance of the local rotation error
(q_true = q ⊗ Exp(dtheta)) from the reprojection Jacobian, used as the smoother's
measurement noise: more tags, bigger tags and lower error all shrink it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import quat
from .config import CameraModel, TagMap
from .tags import TagDetection


@dataclass
class PoseResult:
    t_ns: int
    track_id: int
    helmet_id: int | None
    q: np.ndarray | None  # (w, x, y, z), helmet -> camera; None = orientation_unknown
    t_cam: np.ndarray | None  # helmet origin in camera frame, m
    reproj_err: float | None  # RMS px
    n_tags: int
    tag_ids: tuple[int, ...]
    cov_rot: np.ndarray | None = None  # 3x3, rad^2
    reason: str = "ok"  # ok | no_tags | reproj | jump | solve_failed | ambiguous_helmet

    @property
    def valid(self) -> bool:
        return self.q is not None

    @property
    def quality(self) -> str:
        if not self.valid:
            return "unknown"
        return f"{self.n_tags}_tag" + ("s" if self.n_tags > 1 else "")


def _reproj(obj, img, rvec, tvec, cam: CameraModel):
    p, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    d = p.reshape(-1, 2) - img
    return float(np.sqrt((d**2).sum(1).mean()))


def rotation_covariance(obj, q, tvec, cam: CameraModel, sigma_px: float) -> np.ndarray:
    """3x3 covariance of the local rotation error from a numeric reprojection Jacobian."""
    eps = 1e-6
    R0 = quat.to_matrix(q)

    def proj(dth, dt):
        R = R0 @ quat.to_matrix(quat.exp(dth))
        rv, _ = cv2.Rodrigues(R)
        p, _ = cv2.projectPoints(obj, rv, tvec + dt, cam.K, cam.dist)
        return p.reshape(-1)

    base = proj(np.zeros(3), np.zeros(3))
    J = np.zeros((base.size, 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        J[:, i] = (proj(d[:3], d[3:]) - base) / eps
    info = J.T @ J / sigma_px**2
    try:
        cov = np.linalg.inv(info + 1e-12 * np.eye(6))
    except np.linalg.LinAlgError:
        return np.eye(3) * 1.0
    c = cov[:3, :3]
    return 0.5 * (c + c.T)


class PoseSolver:
    def __init__(
        self,
        cam: CameraModel,
        tagmap: TagMap,
        max_reproj_px: float = 2.0,
        max_omega_rad_s: float = 120.0,
        sigma_floor_px: float = 0.3,
        ippe_ambiguity_ratio: float = 1.3,
        max_prev_age_s: float = 0.1,
        **_ignored,
    ):
        self.cam = cam
        self.tagmap = tagmap
        self.max_reproj = float(max_reproj_px)
        self.max_omega = float(max_omega_rad_s)
        self.sigma_floor = float(sigma_floor_px)
        self.ambiguity = float(ippe_ambiguity_ratio)
        self.max_prev_age_ns = int(max_prev_age_s * 1e9)

    def solve(
        self,
        t_ns: int,
        track_id: int,
        dets: list[TagDetection],
        prev: PoseResult | None = None,
        helmet_hint: int | None = None,
    ) -> PoseResult:
        known = [d for d in dets if d.tag_id in self.tagmap.corners]
        helmets = {self.tagmap.helmet_of[d.tag_id] for d in known}
        hid = helmet_hint
        if len(helmets) > 1:
            # Tags from two helmets inside one (enlarged) crop: keep the helmet the track is
            # already bound to, otherwise the one with more tags; ties -> unknown.
            counts = {h: sum(self.tagmap.helmet_of[d.tag_id] == h for d in known) for h in helmets}
            if hid not in counts:
                best = sorted(counts.items(), key=lambda kv: -kv[1])
                if len(best) > 1 and best[0][1] == best[1][1]:
                    return PoseResult(t_ns, track_id, None, None, None, None, 0, (), None,
                                      "ambiguous_helmet")
                hid = best[0][0]
        elif helmets:
            hid = next(iter(helmets))
        known = [d for d in known if self.tagmap.helmet_of[d.tag_id] == hid]
        ids = tuple(sorted(d.tag_id for d in known))
        if not known:
            return PoseResult(t_ns, track_id, hid, None, None, None, 0, (), None, "no_tags")

        obj = np.concatenate([self.tagmap.corners[d.tag_id] for d in known]).astype(np.float64)
        img = np.concatenate([d.corners for d in known]).astype(np.float64)
        # The previous pose disambiguates / gates only while it is recent: a stale or wrong
        # previous pose must not lock out correct solutions forever.
        prev_ok = prev if (prev is not None and prev.valid and prev.helmet_id == hid
                           and 0 < t_ns - prev.t_ns <= self.max_prev_age_ns) else None

        cands = []
        if len(known) == 1:
            # IPPE_SQUARE needs the canonical square: corners at (+-s/2, +-s/2, 0) in the order
            # TL, TR, BR, BL of the *object* frame. Solve in the tag frame, then map to helmet.
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                *self._ippe_inputs(known[0]), self.cam.K, self.cam.dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if ok:
                T_ht = self._tag_to_helmet(known[0].tag_id)
                for rv, tv in zip(rvecs, tvecs, strict=True):
                    R_ct, _ = cv2.Rodrigues(rv)
                    R_ch = R_ct @ T_ht[0].T
                    t_ch = tv.reshape(3) - R_ch @ T_ht[1]
                    cands.append((cv2.Rodrigues(R_ch)[0], t_ch.reshape(3, 1)))
        else:
            ok, rv, tv = cv2.solvePnP(obj, img, self.cam.K, self.cam.dist, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                rv, tv = cv2.solvePnPRefineLM(obj, img, self.cam.K, self.cam.dist, rv, tv)
                cands.append((rv, tv))
        if not cands:
            return PoseResult(t_ns, track_id, hid, None, None, None, len(known), ids, None,
                              "solve_failed")

        scored = []
        for rv, tv in cands:
            err = _reproj(obj, img, rv, tv, self.cam)
            q = quat.from_rvec(rv)
            ang = quat.angle_between(q, prev_ok.q) if prev_ok is not None else 0.0
            scored.append((err, ang, q, tv.reshape(3)))
        if prev_ok is not None and len(scored) > 1:
            scored.sort(key=lambda s: s[1])  # closest to previous orientation
        else:
            scored.sort(key=lambda s: s[0])
            # One tag, no history: the two IPPE poses are a mirror ambiguity. Accept the
            # better one only if it fits clearly better; otherwise unknown, never a guess.
            if len(scored) > 1 and scored[1][0] < self.ambiguity * max(scored[0][0], 1e-3):
                return PoseResult(t_ns, track_id, hid, None, None, scored[0][0], len(known), ids,
                                  None, "ambiguous")
        err, ang, q, tvec = scored[0]

        if err > self.max_reproj:
            return PoseResult(t_ns, track_id, hid, None, None, err, len(known), ids, None, "reproj")
        if prev_ok is not None:
            dt = max((t_ns - prev_ok.t_ns) * 1e-9, 1e-6)
            if ang / dt > self.max_omega:
                return PoseResult(t_ns, track_id, hid, None, None, err, len(known), ids, None,
                                  "jump")
        if prev_ok is not None:
            q = quat.same_hemisphere(q, prev_ok.q)
        sigma = max(err, self.sigma_floor)
        cov = rotation_covariance(obj, q, tvec, self.cam, sigma)
        return PoseResult(t_ns, track_id, hid, quat.check(q), tvec, err, len(known), ids, cov)

    # --- single-tag helpers -------------------------------------------------------------
    def _tag_to_helmet(self, tid):
        """(R_ht, t_ht): tag-frame -> helmet-frame rigid transform from the tag's corners."""
        c = self.tagmap.corners[tid]  # TR, TL, BL, BR
        u = (c[0] - c[1] + c[3] - c[2]) / 2
        v = (c[0] - c[3] + c[1] - c[2]) / 2
        u /= np.linalg.norm(u)
        v -= u * (u @ v)
        v /= np.linalg.norm(v)
        n = np.cross(u, v)
        # IPPE_SQUARE object frame: x right, y DOWN, z into the tag (so the square faces -z
        # toward the camera): x = u, y = -v, z = -n.
        R_ht = np.stack([u, -v, -n], axis=1)
        return R_ht, c.mean(0)

    def _ippe_inputs(self, det):
        s = self.tagmap.tag_size_m
        # In the IPPE frame (x = u, y = -v): TL = (-s/2, -s/2)... IPPE requires the order
        # (-s/2, s/2), (s/2, s/2), (s/2, -s/2), (-s/2, -s/2) in ITS axes.
        obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0],
                        [-s / 2, -s / 2, 0]], np.float64)
        # Those points in (u, v): (x, y) -> (u = x, v = -y): (-,-), (+,-), (+,+), (-,+)
        # = BL, BR, TR, TL  -> indices into (TR, TL, BL, BR): 2, 3, 0, 1
        img = det.corners[[2, 3, 0, 1]].astype(np.float64)
        return obj, img
