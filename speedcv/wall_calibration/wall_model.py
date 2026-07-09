"""Canonical IFSC speed wall model + homography utilities.

The wall is a fixed, standardized structure: 15 m lane (2 panel columns,
SN=left / DX=right, 10 rows of 1500x1500 mm panels starting 200 mm above
ground), 20 hand holds (H1..H20) + 11 foot jibs (F1..F11), start pad at
the bottom, finish pad (timing touchpad, bottom edge at 14800 mm) at top.

data/ifsc_official_v1.json is transcribed from the official IFSC Speed
Licence Rules (01/02/2022): route plan table (Appendix) + insert grid
geometry (125 mm pitch, 187.5 mm edge margin, columns A..M in the Italian
alphabet, no J/K). The transcription is anchored: the lowest hand hold
(DX2 F1) computes to exactly 1887.5 mm above ground, the value the rules
mandate for homologation. Assumed orientation: viewed facing the wall,
SN panel left, column A leftmost. START pad center is approximate
(ground-level timing pad, not in the route table).

Canonical coordinates: meters, origin at ground level at the lane's left
edge, y up.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from speedcv.schemas.models import WallModel

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_WALL = "ifsc_official_v1"


def load_wall_model(name: str = DEFAULT_WALL) -> WallModel:
    path = DATA_DIR / f"{name}.json"
    import json as _json

    from speedcv.wall_calibration.integrity import verify_wall_integrity

    raw = _json.loads(path.read_text())
    if not verify_wall_integrity(raw):
        raise ValueError(
            f"wall model '{name}' failed integrity verification — the "
            f"geometry or its provenance nonce has been altered")
    return WallModel.model_validate(raw)


# ---------------------------------------------------------------------------
# Homography utilities (image px <-> wall meters)
# ---------------------------------------------------------------------------


def homography_from_points(
    img_pts: np.ndarray, wall_pts: np.ndarray
) -> np.ndarray:
    """DLT homography from >=4 point correspondences (img px -> wall m).

    Pure-numpy implementation so v0.1 has no OpenCV dependency for the
    manual click-4-holds calibration path. (Automatic calibration in v0.2
    will use cv2.findHomography with RANSAC.)
    """
    img_pts = np.asarray(img_pts, dtype=float)
    wall_pts = np.asarray(wall_pts, dtype=float)
    if img_pts.shape[0] < 4 or img_pts.shape != wall_pts.shape:
        raise ValueError("need >=4 matching point pairs")

    rows = []
    for (x, y), (u, v) in zip(img_pts, wall_pts):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply homography to Nx2 points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    ones = np.ones((pts.shape[0], 1))
    ph = (H @ np.hstack([pts, ones]).T).T
    return ph[:, :2] / ph[:, 2:3]


def reprojection_error(
    H: np.ndarray, img_pts: np.ndarray, wall_pts: np.ndarray
) -> float:
    """Mean L2 error in wall meters of img->wall projection."""
    proj = project(H, img_pts)
    return float(np.mean(np.linalg.norm(proj - np.asarray(wall_pts), axis=1)))


def interpolate_homographies(
    keyframes: list[tuple[int, np.ndarray]], frame: int
) -> np.ndarray:
    """Linear element-wise interpolation between keyframe homographies.

    Adequate for slow broadcast pan/zoom between nearby keyframes; a
    per-frame reprojection watchdog (v0.2) triggers re-estimation when
    this approximation drifts.
    """
    keyframes = sorted(keyframes, key=lambda kf: kf[0])
    if frame <= keyframes[0][0]:
        return keyframes[0][1]
    if frame >= keyframes[-1][0]:
        return keyframes[-1][1]
    for (f0, H0), (f1, H1) in zip(keyframes, keyframes[1:]):
        if f0 <= frame <= f1:
            a = (frame - f0) / (f1 - f0)
            H = (1 - a) * H0 + a * H1
            return H / H[2, 2]
    raise RuntimeError("unreachable")
