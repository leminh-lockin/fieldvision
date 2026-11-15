#!/usr/bin/env python
"""Camera intrinsics from a ChArUco board, at the production resolution and focus.

  calibration/charuco_calibrate.py --make-board board.png            printable board
  calibration/charuco_calibrate.py --video calib.mkv --out configs/camera.yaml
  calibration/charuco_calibrate.py --images 'calib/*.png' --out configs/camera.yaml

Move the board through the whole image, tilted up to ~45 degrees, at several distances.
Target: RMS reprojection error < 0.5 px (the script refuses to mark the camera calibrated
above --max-rms). Uses every --every-th video frame with enough corners.
"""
import argparse
import glob

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
import cv2
from headimpact.config import CameraModel, dump_yaml


def board(args):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    return cv2.aruco.CharucoBoard((args.squares_x, args.squares_y), args.square_m,
                                  args.marker_m, d)


def frames(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                yield img
            i += 1
    else:
        for p in sorted(glob.glob(args.images)):
            yield cv2.imread(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--images")
    ap.add_argument("--make-board")
    ap.add_argument("--squares-x", type=int, default=11)
    ap.add_argument("--squares-y", type=int, default=8)
    ap.add_argument("--square-m", type=float, default=0.030)
    ap.add_argument("--marker-m", type=float, default=0.022)
    ap.add_argument("--dict", default="DICT_5X5_250")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--min-corners", type=int, default=12)
    ap.add_argument("--max-rms", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=120)
    ap.add_argument("--name", default="cam0")
    ap.add_argument("--out", default="configs/camera.yaml")
    a = ap.parse_args()
    b = board(a)
    if a.make_board:
        px = int(a.squares_x * a.square_m / 0.0254 * 300)  # 300 dpi
        img = b.generateImage((px, int(px * a.squares_y / a.squares_x)), marginSize=40)
        cv2.imwrite(a.make_board, img)
        print(f"wrote {a.make_board}; print at 100% and measure a square (expect {a.square_m} m)")
        return
    det = cv2.aruco.CharucoDetector(b)
    obj_pts, img_pts, size = [], [], None
    for img in frames(a):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = g.shape[::-1]
        cc, ci, _, _ = det.detectBoard(g)
        if ci is None or len(ci) < a.min_corners:
            continue
        o, p = b.matchImagePoints(cc, ci)
        obj_pts.append(o)
        img_pts.append(p)
    if len(obj_pts) < 10:
        raise SystemExit(f"only {len(obj_pts)} usable views; need >= 10")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    ok = rms < a.max_rms
    cam = CameraModel(K, dist.ravel(), size[0], size[1], a.fps, calibrated=bool(ok),
                      rms_px=float(rms), name=a.name)
    dump_yaml(cam.to_dict(), a.out, f"ChArUco calibration, {len(obj_pts)} views, RMS {rms:.3f} px"
              + ("" if ok else f"  ** ABOVE {a.max_rms} px: marked NOT calibrated **"))
    print(f"RMS {rms:.3f} px from {len(obj_pts)} views -> {a.out}" + ("" if ok else "  (too high)"))


if __name__ == "__main__":
    main()
