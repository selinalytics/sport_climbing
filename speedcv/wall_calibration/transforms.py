"""Per-frame transform helpers: frontal similarity OR homography.

Calibration frame entries carry:
    "p": [s, tu, tv]     frontal:  u = s*x + tu,  v = -s*y + tv   (always)
    "H": 3x3 wall->image homography                                (optional)

Frontal cameras (broadcast tower shots square to the wall) never get "H";
angled/ground shots (corpus c02) do. Consumers must go through these
helpers so both camera models work everywhere.
"""
from __future__ import annotations

import numpy as np


def wall_to_img(entry: dict, pts) -> np.ndarray:
    """Nx2 wall meters -> Nx2 image px."""
    pts = np.atleast_2d(np.asarray(pts, float))
    H = entry.get("H")
    if H is not None:
        H = np.asarray(H, float)
        ph = (H @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
        return ph[:, :2] / ph[:, 2:3]
    s, tu, tv = entry["p"]
    return np.stack([s * pts[:, 0] + tu, -s * pts[:, 1] + tv], axis=1)


def img_to_wall(entry: dict, pts) -> np.ndarray:
    """Nx2 image px -> Nx2 wall meters."""
    pts = np.atleast_2d(np.asarray(pts, float))
    H = entry.get("H")
    if H is not None:
        Hi = np.linalg.inv(np.asarray(H, float))
        ph = (Hi @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
        return ph[:, :2] / ph[:, 2:3]
    s, tu, tv = entry["p"]
    return np.stack([(pts[:, 0] - tu) / s, (tv - pts[:, 1]) / s], axis=1)


def frontal_approx_from_H(H: np.ndarray, x0: float, y0: float) -> list[float]:
    """Local frontal [s, tu, tv] linearization of a homography around a
    wall point — keeps "p" present for consumers that only need scale
    (marker radii) or a rough transform."""
    H = np.asarray(H, float)

    def proj(x, y):
        w = H @ np.array([x, y, 1.0])
        return w[:2] / w[2]

    p0 = proj(x0, y0)
    p1 = proj(x0, y0 + 1.0)
    s = float(np.linalg.norm(p0 - p1))
    return [s, float(p0[0] - s * x0), float(p0[1] + s * y0)]
