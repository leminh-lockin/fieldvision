"""AprilTag detection inside helmet crops.

Backend: pupil-apriltags (Python bindings of the AprilTag 3 C library, the same library the
C++ runtime links). Fallback: OpenCV's aruco AprilTag 36h11 dictionary, with its corners
re-ordered to the AprilTag order used in helmet_tags.yaml (TR, TL, BL, BR of the upright tag).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:
    import pupil_apriltags as _pa
except ImportError:  # pragma: no cover
    _pa = None


# pupil-apriltags' Detector.__del__ can segfault when the garbage collector frees it
# (seen with detectors created on worker threads). Detectors are few and long-lived, so we
# keep them alive for the life of the process instead of freeing them.
_KEEPALIVE: list = []


@dataclass
class TagDetection:
    tag_id: int
    corners: np.ndarray  # (4, 2) full-frame pixels, AprilTag corner order
    margin: float  # decision margin
    center: np.ndarray


class TagDetector:
    def __init__(
        self,
        family: str = "tag36h11",
        decimate: float = 1.0,
        quad_sigma: float = 0.8,
        refine_edges: bool = True,
        threads: int = 1,
        min_decision_margin: float = 30.0,
        subpix_win: int = 2,
        upsample_below_px: int = 120,
        backend: str = "auto",
        **_ignored,
    ):
        self.min_margin = float(min_decision_margin)
        self.subpix_win = int(subpix_win)
        self.upsample_below = int(upsample_below_px)
        self.backend = backend
        if backend in ("auto", "apriltag") and _pa is not None:
            self._det = _pa.Detector(
                families=family,
                nthreads=int(threads),
                quad_decimate=float(decimate),
                quad_sigma=float(quad_sigma),
                refine_edges=int(bool(refine_edges)),
                decode_sharpening=0.25,
            )
            _KEEPALIVE.append(self._det)
            self.backend = "apriltag"
        else:
            if family != "tag36h11":
                raise ValueError("OpenCV fallback only supports tag36h11")
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            p = cv2.aruco.DetectorParameters()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            self._det = cv2.aruco.ArucoDetector(d, p)
            self.backend = "opencv"

    def detect(self, gray: np.ndarray, box: np.ndarray | None = None, enlarge: float = 1.2):
        """Detect tags in `gray` (uint8), optionally only inside `box` (xyxy) enlarged by
        `enlarge`. Returns TagDetections in FULL-FRAME pixel coordinates."""
        H, W = gray.shape[:2]
        x0 = y0 = 0
        crop = gray
        if box is not None:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            hw, hh = (box[2] - box[0]) * enlarge / 2, (box[3] - box[1]) * enlarge / 2
            x0, y0 = max(0, int(cx - hw)), max(0, int(cy - hh))
            x1, y1 = min(W, int(np.ceil(cx + hw))), min(H, int(np.ceil(cy + hh)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                return []
            crop = gray[y0:y1, x0:x1]
        scale = 1.0
        if self.upsample_below and crop.shape[1] < self.upsample_below:
            scale = 2.0
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        crop = np.ascontiguousarray(crop)
        out = []
        for tid, c, margin in self._raw(crop):
            if margin < self.min_margin:
                continue
            c = c.astype(np.float32)
            if self.subpix_win > 0:
                c = self._subpix(crop, c)
            c = c / scale + np.array([x0, y0], np.float32)
            out.append(TagDetection(int(tid), c.astype(float), float(margin), c.mean(0)))
        return out

    def _raw(self, img):
        if self.backend == "apriltag":
            for r in self._det.detect(img):
                yield r.tag_id, np.asarray(r.corners), r.decision_margin
        else:
            corners, ids, _ = self._det.detectMarkers(img)
            if ids is None:
                return
            for c, i in zip(corners, ids.ravel(), strict=True):
                c = c.reshape(4, 2)  # OpenCV: TL, TR, BR, BL  ->  AprilTag: TR, TL, BL, BR
                yield int(i), c[[1, 0, 3, 2]], 100.0

    def _subpix(self, img, c):
        side = float(np.min(np.linalg.norm(c - np.roll(c, 1, 0), axis=1)))
        w = int(min(self.subpix_win, max(1, side / 6)))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
        try:
            r = cv2.cornerSubPix(img, c.reshape(-1, 1, 2).copy(), (w, w), (-1, -1), crit)
        except cv2.error:
            return c
        r = r.reshape(4, 2)
        # Refinement that wanders more than its window is a bad snap: keep the original.
        bad = np.linalg.norm(r - c, axis=1) > w
        r[bad] = c[bad]
        return r
