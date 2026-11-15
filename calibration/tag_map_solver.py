#!/usr/bin/env python
"""Measure a helmet's tag map from photos: a small bundle adjustment.

Photograph the tagged helmet from 30+ angles (every tag seen in several photos, many photos
with 2+ tags) with the CALIBRATED camera, then:

  calibration/tag_map_solver.py --helmet 7 --images 'tagphotos/*.png' --update configs/helmet_tags.yaml

Unknowns: each tag's pose in the helmet frame (a rigid square of known size) and the helmet
pose in every photo. Residuals: corner reprojection errors (Huber), plus a weak prior that
pulls each tag toward its nominal pose; the prior and a final rigid alignment to the nominal
map fix the gauge (origin and axes of the helmet frame stay where the nominal map puts
them: centre, x forward, y left, z up). Prints per-tag shifts vs nominal and the RMS.
"""
import argparse
import glob

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
import cv2
import numpy as np
import yaml
from headimpact import quat
from headimpact.config import TAG_CORNERS_UNIT, CameraModel, TagMap
from headimpact.tags import TagDetector
from scipy.optimize import least_squares


def square(size):
    return np.c_[TAG_CORNERS_UNIT * size, np.zeros(4)]  # tag frame: u, v, n


def tag_pose_from_corners(c):
    """Tag frame (u right, v up, n out) -> helmet frame, from its 4 helmet-frame corners."""
    u = (c[0] - c[1] + c[3] - c[2]) / 2
    v = (c[0] - c[3] + c[1] - c[2]) / 2
    u /= np.linalg.norm(u)
    v -= u * (u @ v)
    v /= np.linalg.norm(v)
    R = np.stack([u, v, np.cross(u, v)], 1)
    return cv2.Rodrigues(R)[0].ravel(), c.mean(0)


def corners_of(rv, t, size):
    R = cv2.Rodrigues(rv)[0]
    return square(size) @ R.T + t


def kabsch(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cd - R @ cs


def solve(obs, cam, tagmap, tag_ids, prior_t=0.02, prior_r=0.1, verbose=True):
    """obs: list of {tag_id: (4,2) corners} per image."""
    size = tagmap.tag_size_m
    nom = {t: tag_pose_from_corners(tagmap.corners[t]) for t in tag_ids}
    # initial helmet pose per image from the nominal map
    poses = []
    keep = []
    for o in obs:
        ids = [t for t in o if t in nom]
        if not ids:
            continue
        obj = np.concatenate([tagmap.corners[t] for t in ids])
        img = np.concatenate([o[t] for t in ids])
        flag = cv2.SOLVEPNP_SQPNP if len(ids) > 1 else cv2.SOLVEPNP_IPPE
        ok, rv, tv = cv2.solvePnP(obj, img, cam.K, cam.dist, flags=flag)
        if ok:
            poses.append(np.r_[rv.ravel(), tv.ravel()])
            keep.append({t: o[t] for t in ids})
    nT, nI = len(tag_ids), len(keep)
    x0 = np.concatenate([np.r_[nom[t][0], nom[t][1]] for t in tag_ids] + poses)
    idx = {t: i for i, t in enumerate(tag_ids)}

    def resid(x):
        tg = x[:6 * nT].reshape(nT, 6)
        im = x[6 * nT:].reshape(nI, 6)
        r = []
        for i, o in enumerate(keep):
            for t, c in o.items():
                pts = corners_of(tg[idx[t], :3], tg[idx[t], 3:], size)
                p, _ = cv2.projectPoints(pts, im[i, :3], im[i, 3:], cam.K, cam.dist)
                r.append((p.reshape(-1, 2) - c).ravel())
        for t in tag_ids:  # weak prior toward nominal
            dr = quat.log(quat.mul(quat.conj(quat.exp(nom[t][0])), quat.exp(tg[idx[t], :3])))
            r.append(dr / prior_r)
            r.append((tg[idx[t], 3:] - nom[t][1]) / prior_t)
        return np.concatenate(r)

    sol = least_squares(resid, x0, loss="huber", f_scale=1.0, x_scale="jac", max_nfev=200,
                        verbose=0)
    tg = sol.x[:6 * nT].reshape(nT, 6)
    new = {t: corners_of(tg[idx[t], :3], tg[idx[t], 3:], size) for t in tag_ids}
    # gauge: rigidly align the solved map onto the nominal one
    src = np.concatenate([new[t] for t in tag_ids])
    dst = np.concatenate([tagmap.corners[t] for t in tag_ids])
    R, tr = kabsch(src, dst)
    new = {t: c @ R.T + tr for t, c in new.items()}
    n_corner = sum(len(o) for o in keep) * 4
    rms = float(np.sqrt((sol.fun[:n_corner * 2] ** 2).sum() / n_corner))
    if verbose:
        print(f"{nI} images, {n_corner} corners, RMS reprojection {rms:.3f} px")
        for t in tag_ids:
            d = np.linalg.norm(new[t].mean(0) - tagmap.corners[t].mean(0))
            print(f"  tag {t}: centre moved {d * 1000:.1f} mm from nominal, "
                  f"seen in {sum(t in o for o in keep)} images")
    return new, rms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--helmet", type=int, required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--tags", default="configs/helmet_tags.yaml")
    ap.add_argument("--update", help="write the solved corners into this tag-map YAML")
    a = ap.parse_args()
    cam = CameraModel.load(a.camera)
    if not cam.calibrated:
        print("WARNING: camera not calibrated; the tag map will inherit its errors")
    tm = TagMap.load(a.tags)
    ids = tm.tags_of[a.helmet]
    det = TagDetector(upsample_below_px=0)
    obs = []
    for p in sorted(glob.glob(a.images)):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        obs.append({d.tag_id: d.corners for d in det.detect(g) if d.tag_id in ids})
    new, rms = solve(obs, cam, tm, ids)
    if a.update:
        d = yaml.safe_load(open(a.update))
        for t, c in new.items():
            d["helmets"][a.helmet]["tags"][t] = np.round(c, 5).tolist()
        d["helmets"][a.helmet]["solved"] = {"images": len(obs), "rms_px": round(rms, 3)}
        d["version"] = str(d.get("version", "v")) + f"+h{a.helmet}solved"
        with open(a.update, "w") as f:
            yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None)
        print(f"updated {a.update}")


if __name__ == "__main__":
    main()
