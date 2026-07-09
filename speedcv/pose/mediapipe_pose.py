"""Pose extraction: MediaPipe streaming over a video segment -> pose track.

FOOT_INDEX (toe) landmarks proxy the feet — the actual contact point,
better than ankles for small jibs. Tracking mode gives temporal smoothing.
model_complexity=1 runs comfortably on CPU.
"""
from __future__ import annotations

import pandas as pd

from speedcv.ingestion.video import iter_frames
from speedcv.schemas.models import POSE_TRACK_COLUMNS

LM = {0: "nose", 11: "l_shoulder", 12: "r_shoulder",
      13: "l_elbow", 14: "r_elbow",
      15: "l_wrist", 16: "r_wrist", 23: "l_hip", 24: "r_hip",
      31: "l_foot", 32: "r_foot"}   # 31/32 = FOOT_INDEX (toe)

# The wrist keypoint sits 15-20 cm behind the gripping fingers; contacts
# attributed to the wrist's nearest hold mis-credit reaches (corpus c03:
# RH on H6 credited to H5; H20 gripped at its base, never latched).
# Derived hand point: extrapolate along the forearm.
HAND_EXTRAPOLATION = 0.33   # fraction of forearm length beyond the wrist


def extract_pose_track(
    video_path: str,
    t0: float,
    t1: float,
    fps: float,
    calib_frames: dict,
    segment_id: str,
    athlete_id: str,
    lane: str = "A",
    model_complexity: int = 1,
) -> pd.DataFrame:
    import cv2                      # noqa: F401 (mediapipe needs cv2 loaded)
    import mediapipe as mp

    rows = []
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        for k, t, frame in iter_frames(video_path, t0, t1, fps):
            entry = calib_frames.get(str(k))
            if entry is None:
                continue
            import cv2
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks is None:
                continue
            from speedcv.wall_calibration.transforms import img_to_wall
            h, w = frame.shape[:2]
            pts = {}
            for idx, name in LM.items():
                lm = res.pose_landmarks.landmark[idx]
                u, v = lm.x * w, lm.y * h
                pts[name] = (u, v, float(lm.visibility))
                xw, yw = img_to_wall(entry, [[u, v]])[0]
                rows.append((segment_id, lane, athlete_id, k, t, name,
                             float(u), float(v), float(xw), float(yw),
                             float(lm.visibility), False))
            for side in ("l", "r"):
                wr, el = pts.get(f"{side}_wrist"), pts.get(f"{side}_elbow")
                if wr is None or el is None:
                    continue
                u = wr[0] + HAND_EXTRAPOLATION * (wr[0] - el[0])
                v = wr[1] + HAND_EXTRAPOLATION * (wr[1] - el[1])
                conf = min(wr[2], el[2])
                xw, yw = img_to_wall(entry, [[u, v]])[0]
                rows.append((segment_id, lane, athlete_id, k, t, f"{side}_hand",
                             float(u), float(v), float(xw), float(yw),
                             conf, True))
    return pd.DataFrame(rows, columns=POSE_TRACK_COLUMNS)
