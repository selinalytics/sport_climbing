"""Race-level aggregation + Level 1 / Level 2 renderers."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from speedcv.schemas.models import (
    AthleteSummary,
    AthleteTimeline,
    Event,
    EventTimeline,
    EventType,
    RaceResult,
    TORSO_KEYPOINTS,
)

GRABS = {
    EventType.LEFT_HAND_GRAB, EventType.RIGHT_HAND_GRAB,
    EventType.LEFT_FOOT_GRAB, EventType.RIGHT_FOOT_GRAB,
}

SPLIT_HEIGHTS_M = {"5m": 5.0, "10m": 10.0}


def _splits(pose_track: pd.DataFrame, t0: float) -> dict[str, float]:
    """Time (from start) at which torso center crosses each split height."""
    torso = (
        pose_track[pose_track["kp_name"].isin(TORSO_KEYPOINTS)]
        .groupby("frame")
        .agg(t_s=("t_s", "first"), y_wall=("y_wall", "mean"))
        .reset_index()
        .sort_values("t_s")
    )
    out: dict[str, float] = {}
    if torso.empty:
        return out
    t = torso["t_s"].to_numpy(float)
    y = torso["y_wall"].to_numpy(float)
    for name, h in SPLIT_HEIGHTS_M.items():
        idx = np.argmax(y >= h)
        if y[idx] >= h and t[idx] >= t0:
            out[name] = round(float(t[idx] - t0), 2)
    return out


def summarize_athlete(
    events: list[Event], pose_track: Optional[pd.DataFrame] = None
) -> AthleteSummary:
    s = AthleteSummary()
    t_start = next((e.t for e in events if e.event == EventType.START), None)
    t_finish = next((e.t for e in events if e.event == EventType.FINISH_TOUCH), None)
    t_fall = next((e.t for e in events if e.event == EventType.FALL), None)

    if t_finish is not None:
        s.result = "finish"
        if t_start is not None:
            s.total_time_s = round(t_finish - t_start, 2)
    elif t_fall is not None:
        s.result = "fall"
    s.moves = sum(1 for e in events if e.event in GRABS)
    s.dynamic_moves = sum(1 for e in events if e.event == EventType.DYNAMIC_MOVE_START)
    s.slips = sum(1 for e in events if e.event == EventType.SLIP_EVENT)
    if pose_track is not None and t_start is not None:
        s.splits = _splits(pose_track, t_start)
    return s


def build_timeline(
    race_id: str,
    athlete_events: dict[str, list[Event]],
    pose_tracks: Optional[dict[str, pd.DataFrame]] = None,
) -> EventTimeline:
    tl = EventTimeline(race_id=race_id)
    finish_times: dict[str, float] = {}
    for athlete_id, events in athlete_events.items():
        track = (pose_tracks or {}).get(athlete_id)
        summary = summarize_athlete(events, track)
        tl.athletes[athlete_id] = AthleteTimeline(events=events, summary=summary)
        if summary.total_time_s is not None:
            finish_times[athlete_id] = summary.total_time_s
    if finish_times:
        winner = min(finish_times, key=finish_times.get)
        tl.race = RaceResult(winner=winner)
        if len(finish_times) > 1:
            times = sorted(finish_times.values())
            tl.race.margin_s = round(times[1] - times[0], 2)
    return tl


# ---------------------------------------------------------------------------
# Renderers (strict output levels — L3 dense data is never rendered here)
# ---------------------------------------------------------------------------


def render_l1(tl: EventTimeline) -> str:
    lines = [f"Race {tl.race_id}"]
    for athlete_id, at in tl.athletes.items():
        s = at.summary
        t = f"{s.total_time_s:.2f}s" if s.total_time_s is not None else "  --  "
        splits = " / ".join(f"{v:.2f}" for v in s.splits.values()) or "-"
        lines.append(
            f"  {athlete_id}: {t} {s.result:<7} | {s.moves} moves | "
            f"splits {splits} | {s.dynamic_moves} dyn | {s.slips} slips"
        )
    if tl.race.winner:
        margin = f" (+{tl.race.margin_s:.2f}s)" if tl.race.margin_s is not None else ""
        lines.append(f"  Winner: {tl.race.winner}{margin}")
    return "\n".join(lines)


def render_l2(tl: EventTimeline) -> str:
    lines: list[str] = []
    for athlete_id, at in tl.athletes.items():
        lines.append(f"Athlete {athlete_id}:")
        for e in at.events:
            lines.append(f"  - {e.render()}")
        lines.append("")
    return "\n".join(lines).rstrip()
