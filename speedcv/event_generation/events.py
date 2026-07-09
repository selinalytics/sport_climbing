"""Deterministic translation: contact graph + race signals -> Event stream."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from speedcv.contact_detection.state_machine import ContactResult
from speedcv.schemas.models import (
    Event,
    EventType,
    GRAB_EVENT,
    RELEASE_EVENT,
    TORSO_KEYPOINTS,
    WallModel,
)


def detect_start(
    pose_track: pd.DataFrame,
    up_v_min: float = 0.5,
    persist_frames: int = 3,
) -> Optional[float]:
    """Start = first sustained upward torso motion.

    v0.1 heuristic; v0.2 reconciles against the broadcast clock (timer OCR)
    and start-pad contact release, which are stronger signals.
    """
    torso = (
        pose_track[pose_track["kp_name"].isin(TORSO_KEYPOINTS)]
        .groupby("frame")
        .agg(t_s=("t_s", "first"), y_wall=("y_wall", "mean"))
        .reset_index()
        .sort_values("frame")
    )
    if len(torso) < persist_frames + 1:
        return None
    t = torso["t_s"].to_numpy(float)
    y = torso["y_wall"].to_numpy(float)
    dt = np.gradient(t)
    dt[dt == 0] = 1e-6
    vy = np.gradient(y) / dt
    run = 0
    for i, v in enumerate(vy):
        run = run + 1 if v > up_v_min else 0
        if run >= persist_frames:
            return float(round(t[i - persist_frames + 1], 3))
    return None


def detect_finish_touch(
    pose_track: pd.DataFrame, wall: WallModel, margin_m: float = 0.25,
    min_conf: float = 0.5, pad_halfwidth_m: float = 0.30,
    pad_halfheight_m: float = 0.25, pos_of=None,
) -> Optional[tuple[float, "Limb"]]:
    """First hand contact with the finish pad, independent of the contact
    state machine (a dynamic slap never satisfies the motion-cessation gate).

    The pad is modeled as a RECTANGLE around the model center, not a point:
    corpus c03 showed athletes slap the pad's near edge, with the wrist
    keypoint trailing ~0.2 m below/inside the fingers — a center-point
    radius test missed a clean finish by 0.6 m. margin_m absorbs the
    wrist-to-fingertip offset."""
    from speedcv.schemas.models import Limb, LIMB_KEYPOINT

    pad = wall.hold_map().get("FINISH")
    if pad is None:
        return None
    best: Optional[tuple[float, Limb]] = None
    for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
        s = pose_track[pose_track["kp_name"] == LIMB_KEYPOINT[limb]]
        if s.empty:
            continue
        if pos_of is not None:
            # pad position from ITS OWN per-frame track observations —
            # top-region transform softness cancels out entirely
            pxy = np.array([(pos_of("FINISH", int(f)) or (pad.x, pad.y))
                            for f in s["frame"]])
            dx = (s["x_wall"].to_numpy() - pxy[:, 0]).__abs__() - pad_halfwidth_m
            dy = (s["y_wall"].to_numpy() - pxy[:, 1]).__abs__() - pad_halfheight_m
            dx = pd.Series(dx, index=s.index); dy = pd.Series(dy, index=s.index)
        else:
            dx = (s["x_wall"] - pad.x).abs() - pad_halfwidth_m
            dy = (s["y_wall"] - pad.y).abs() - pad_halfheight_m
        d = np.hypot(dx.clip(lower=0), dy.clip(lower=0))
        ok = ((d < margin_m) & (s["conf"] > min_conf)).to_numpy()
        # persistence: require 2 consecutive frames in the zone — a
        # mid-lunge reach clips it for a single frame, a slap stays
        idx = np.where(ok[:-1] & ok[1:])[0]
        if len(idx):
            t = float(s["t_s"].iloc[int(idx[0])])
            if best is None or t < best[0]:
                best = (t, limb)
    return best


def apply_finish_rule(
    events: list[Event], pose_track: pd.DataFrame, wall: WallModel,
    margin_m: float = 0.15, pos_of=None,
) -> list[Event]:
    """Add the finish-touch event if the state machine missed it, and
    truncate everything after it (climber lowering off)."""
    ft = detect_finish_touch(pose_track, wall, margin_m, pos_of=pos_of)
    if ft and not any(e.event == EventType.FINISH_TOUCH for e in events):
        events = events + [Event(t=ft[0], event=EventType.FINISH_TOUCH,
                                 limb=ft[1], confidence=0.9)]
        events = [e for e in events if e.t <= ft[0]]
        events.sort(key=lambda e: (e.t, e.event.value))
    return events


def generate_events(
    contact_result: ContactResult,
    wall: WallModel,
    pose_track: pd.DataFrame,
    t_start: Optional[float] = None,
) -> list[Event]:
    """Ordered event stream for one athlete."""
    events: list[Event] = []

    if t_start is None:
        t_start = detect_start(pose_track)
    if t_start is not None:
        events.append(Event(t=t_start, event=EventType.START, confidence=0.9))

    finish_t: Optional[float] = None
    for c in contact_result.graph.contacts:
        hold = wall.hold_map().get(c.hold_id)
        if hold is not None and hold.kind == "finish_pad" and c.limb.is_hand:
            finish_t = c.t_start if finish_t is None else min(finish_t, c.t_start)
            events.append(
                Event(t=c.t_start, event=EventType.FINISH_TOUCH,
                      limb=c.limb, confidence=c.confidence)
            )
            continue
        if hold is not None and hold.kind == "start_pad":
            # start-pad contacts are stance, not moves; release only
            events.append(
                Event(t=c.t_end, event=RELEASE_EVENT[c.limb],
                      hold=c.hold_id, limb=c.limb, confidence=c.confidence)
            )
            continue
        events.append(
            Event(t=c.t_start, event=GRAB_EVENT[c.limb],
                  hold=c.hold_id, limb=c.limb, confidence=c.confidence)
        )
        events.append(
            Event(t=c.t_end, event=RELEASE_EVENT[c.limb],
                  hold=c.hold_id, limb=c.limb, confidence=c.confidence)
        )
        if "slip" in c.flags:
            events.append(
                Event(t=c.t_end, event=EventType.SLIP_EVENT,
                      hold=c.hold_id, limb=c.limb, confidence=c.confidence)
            )

    for m in contact_result.missed_holds:
        events.append(
            Event(t=m.t, event=EventType.MISSED_HOLD, hold=m.hold_id,
                  limb=m.limb, confidence=0.6)
        )

    for w in contact_result.dynamic_windows:
        events.append(Event(t=w.t_start, event=EventType.DYNAMIC_MOVE_START, confidence=0.8))
        events.append(Event(t=w.t_end, event=EventType.DYNAMIC_MOVE_END, confidence=0.8))

    # drop post-finish releases etc. (climber jumping off the wall)
    if finish_t is not None:
        events = [e for e in events if e.t <= finish_t or e.event == EventType.FINISH_TOUCH]

    events.sort(key=lambda e: (e.t, e.event.value))
    return events
