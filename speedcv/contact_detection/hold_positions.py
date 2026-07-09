"""Track-anchored hold positions.

Contacts measured against the model projection inherit per-frame transform
error (corpus c03 round 4: holds drawn/measured near-but-off, latches lost).
Measured against the OBSERVED per-frame blob position of the identified
hold track, that error cancels: the hand keypoint and the hold observation
pass through the same frame transform, so only the (stable) scale matters
for the distance.

Gaps in a track's observations — including the crucial one, when a hand
GRIPPING a hold occludes it — are linearly interpolated in image space
between the nearest observations. Holds with no track fall back to model
projection (which is what the transform gives anyway).
"""
from __future__ import annotations

import numpy as np


class HoldPositionProvider:
    """pos_of(hold_id, frame) -> (x_wall, y_wall) or None."""

    def __init__(self, calib: dict):
        self.frames = calib.get("frames", {})
        raw = calib.get("track_obs", {}) or {}
        self.tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for hid, obs in raw.items():
            ks = np.array(sorted(int(k) for k in obs))
            uv = np.array([obs[str(k)] for k in ks], float)
            self.tracks[hid] = (ks, uv)

    def _img_pos(self, hold_id: str, frame: int):
        tr = self.tracks.get(hold_id)
        if tr is None:
            return None
        ks, uv = tr
        if frame < ks[0] - 15 or frame > ks[-1] + 15:
            return None            # far outside observation span: don't guess
        f = float(np.clip(frame, ks[0], ks[-1]))
        return (float(np.interp(f, ks, uv[:, 0])),
                float(np.interp(f, ks, uv[:, 1])))

    def __call__(self, hold_id: str, frame: int):
        img = self._img_pos(hold_id, frame)
        if img is None:
            return None
        e = self.frames.get(str(frame))
        if e is None:
            return None
        from speedcv.wall_calibration.transforms import img_to_wall
        xw, yw = img_to_wall(e, [img])[0]
        return (float(xw), float(yw))
