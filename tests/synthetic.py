"""Synthetic climb generator for testing (ground truth by construction).

Simulates a 4.5 s climb at 30 fps in canonical wall coordinates:

  t=0.0-0.5   stance: LH@H1 RH@H2 LF@F1 RF@START (torso still)
  t=0.5       START (torso begins rising ~3.9 m/s)
  ~0.5-1.1    staggered re-grips: RH->H4, LH->H3, RF->F2, LF->F3
  ~1.95-2.2   DYNAMIC MOVE: all four limbs airborne, torso rising
  ~2.2-2.4    LH@H5 RH@H6 LF@F4, RF touches F5...
  ~2.4-2.5    ...SLIP: RF on F5 only ~0.13 s, exits fast downward
  ~2.7        RF re-grabs F5
  ~3.6-3.95   LH leaves H5, passes close to H7 without stopping (MISSED HOLD)
  t=4.0       LH touches FINISH pad -> FINISH_TOUCH
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from speedcv.schemas.models import POSE_TRACK_COLUMNS
from speedcv.wall_calibration.wall_model import load_wall_model

FPS = 30.0
T_END = 4.5
ATHLETE_ID = "race_synth:A"


def _pos(hold_map, hold_id):
    h = hold_map[hold_id]
    return np.array([h.x, h.y], float)


def _limb_positions(waypoints, times, rng, jitter=0.004):
    """waypoints: list of (t_arrive, t_leave, xy). Linear travel between
    holds; small gaussian jitter while parked on a hold."""
    out = np.zeros((len(times), 2))
    for i, t in enumerate(times):
        placed = False
        for j, (t0, t1, xy) in enumerate(waypoints):
            if t0 <= t <= t1:  # parked
                out[i] = xy + rng.normal(0, jitter, 2)
                placed = True
                break
            nxt = waypoints[j + 1] if j + 1 < len(waypoints) else None
            if nxt is not None and t1 < t < nxt[0]:  # in transit
                a = (t - t1) / (nxt[0] - t1)
                out[i] = (1 - a) * np.asarray(xy) + a * np.asarray(nxt[2])
                placed = True
                break
        if not placed:  # before first / after last waypoint: park at nearest end
            xy = waypoints[0][2] if t < waypoints[0][0] else waypoints[-1][2]
            out[i] = xy + rng.normal(0, jitter, 2)
    return out


def make_synthetic_climb() -> tuple[pd.DataFrame, dict]:
    wall = load_wall_model()
    hm = wall.hold_map()
    rng = np.random.default_rng(7)
    times = np.arange(0.0, T_END, 1.0 / FPS)
    frames = np.arange(len(times))

    P = lambda hid: _pos(hm, hid)  # noqa: E731

    # H7 near-miss: traverse the near zone slowly (~1.7 m/s, >= 4 frames)
    # without ever going still -> CANDIDATE that never becomes CONTACT.
    h7_in = P("H7") + np.array([0.05, -0.12])
    h7_out = P("H7") + np.array([0.05, 0.12])

    limbs = {
        # keypoint: waypoints (t_arrive, t_leave, xy)
        "l_hand": [
            (0.00, 0.70, P("H1")),
            (1.00, 1.90, P("H3")),
            (2.20, 3.60, P("H5")),
            (3.68, 3.69, h7_in),   # slow drift through H7's near zone
            (3.83, 3.84, h7_out),  # ...without stopping => missed hold
            (3.99, T_END, P("FINISH")),
        ],
        "r_hand": [
            (0.00, 0.50, P("H2")),
            (0.80, 1.95, P("H4")),
            (2.30, T_END, P("H6")),
        ],
        "l_foot": [
            (0.00, 0.80, P("F1")),
            (1.10, 1.92, P("F3")),
            (2.25, T_END, P("F4")),
        ],
        "r_foot": [
            (0.00, 0.60, P("START")),
            (0.90, 1.94, P("F2")),
            (2.40, 2.55, P("F5")),                       # slip: ~0.15 s stick
            (2.66, 2.67, P("F5") + np.array([0, -0.45])),  # fast downward pop
            (2.80, T_END, P("F5")),                      # re-grab
        ],
    }

    rows = []
    for kp, wps in limbs.items():
        xy = _limb_positions(wps, times, rng)
        for f, t, (x, y) in zip(frames, times, xy):
            rows.append((f, t, kp, x, y, 0.9))

    # torso: still at y=1.0 until t=0.5, then rises linearly to 14.5 by t=4.0
    def torso_y(t):
        if t < 0.5:
            return 1.0
        return 1.0 + (14.5 - 1.0) * min((t - 0.5) / 3.5, 1.0)

    for f, t in zip(frames, times):
        ty = torso_y(t)
        for kp, dx, dy in [("l_hip", -0.15, 0.0), ("r_hip", 0.15, 0.0),
                           ("l_shoulder", -0.20, 0.55), ("r_shoulder", 0.20, 0.55)]:
            rows.append((f, t, kp, 1.5 + dx + rng.normal(0, 0.003), ty + dy, 0.9))

    df = pd.DataFrame(rows, columns=["frame", "t_s", "kp_name", "x_wall", "y_wall", "conf"])
    df["segment_id"] = "seg_synth"
    df["lane"] = "A"
    df["athlete_id"] = ATHLETE_ID
    df["x_img"] = np.nan
    df["y_img"] = np.nan
    df["interpolated"] = False
    df = df[POSE_TRACK_COLUMNS]

    ground_truth = {
        "start_t": 0.5,
        "finish_t": 4.0,
        "hold_sequences": {
            "left_hand": ["H1", "H3", "H5", "FINISH"],
            "right_hand": ["H2", "H4", "H6"],
            "left_foot": ["F1", "F3", "F4"],
            "right_foot": ["START", "F2", "F5", "F5"],
        },
        "slip": ("right_foot", "F5"),
        "missed": ("left_hand", "H7"),
        "dynamic_window": (1.90, 2.35),
        "moves": 12,  # grabs excluding START stance
    }
    return df, ground_truth
