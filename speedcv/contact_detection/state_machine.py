"""Contact detection: rule-based state machine over cached pose tracks.

A contact is NOT per-frame proximity. Per limb we run:

    FREE -> CANDIDATE -> CONTACT -> RELEASING -> FREE

gated by (all in canonical wall coordinates, meters):
  - distance to nearest plausible hold        (proximity gate)
  - limb speed                                (motion cessation)
  - temporal persistence                      (debounce)
with hysteresis: release thresholds are looser than grab thresholds.

Optical-flow corroboration slots in as an extra gate in v0.2 via the
optional `flow_mag` column; absent columns are simply skipped, so this
module runs unchanged on v0.1 pose-only tracks.

Everything here is deterministic CPU rule logic reading a Parquet pose
track — re-running after a threshold change costs seconds, never a
model inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from speedcv.schemas.models import (
    Contact,
    ContactGraph,
    Hold,
    LIMB_KEYPOINT,
    Limb,
    TORSO_KEYPOINTS,
    WallModel,
)


class ContactConfig(BaseModel):
    """All thresholds in one place; lives under config key 'contact'."""

    # proximity gates (meters, wall coords)
    d_near_hand_m: float = 0.15
    d_near_foot_m: float = 0.20
    release_dist_factor: float = 1.6   # d_far = factor * d_near (hysteresis)

    # motion gates (m/s)
    v_still_mps: float = 0.55
    v_release_mps: float = 1.30

    # temporal persistence
    t_min_s: float = 0.10              # CANDIDATE -> CONTACT dwell
    release_persist_frames: int = 2

    # quality gates
    min_kp_conf: float = 0.30
    velocity_smooth_frames: int = 3

    # derived-event rules
    # NOTE: contact t_start is back-dated to candidate entry (approach), so
    # slip duration includes ~1-2 approach frames; threshold sized accordingly.
    slip_max_duration_s: float = 0.25
    slip_min_down_v_mps: float = 0.80
    brief_contact_s: float = 0.20
    missed_hold_min_frames: int = 3
    dynamic_min_frames: int = 2
    torso_up_v_min_mps: float = 0.30


class LimbState(str, Enum):
    FREE = "free"
    CANDIDATE = "candidate"
    CONTACT = "contact"
    RELEASING = "releasing"


@dataclass
class MissedHold:
    limb: Limb
    hold_id: str
    t: float


@dataclass
class DynamicWindow:
    t_start: float
    t_end: float


@dataclass
class ContactResult:
    graph: ContactGraph
    missed_holds: list[MissedHold] = field(default_factory=list)
    dynamic_windows: list[DynamicWindow] = field(default_factory=list)
    # per-limb state per frame index, for visualization/debugging
    state_traces: dict[Limb, list[LimbState]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _limb_series(track: pd.DataFrame, kp_name: str) -> pd.DataFrame:
    s = (
        track[track["kp_name"] == kp_name]
        .sort_values("frame")[["frame", "t_s", "x_wall", "y_wall", "conf"]]
        .reset_index(drop=True)
    )
    return s


def _speeds(t: np.ndarray, x: np.ndarray, y: np.ndarray, smooth: int) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference speed (m/s) + vertical velocity, box-smoothed."""
    n = len(t)
    v = np.zeros(n)
    vy = np.zeros(n)
    if n >= 2:
        dt = np.gradient(t)
        dt[dt == 0] = 1e-6
        vx = np.gradient(x) / dt
        vy = np.gradient(y) / dt
        v = np.hypot(vx, vy)
        if smooth > 1 and n > smooth:
            k = np.ones(smooth) / smooth
            v = np.convolve(v, k, mode="same")
            vy = np.convolve(vy, k, mode="same")
    return v, vy


def _nearest_hold(x: float, y: float, holds: list[Hold],
                  pos_of=None, frame: int = -1) -> tuple[Optional[Hold], float]:
    """Nearest hold; if pos_of is given, per-frame observed positions
    override the static model coordinates (track-anchored contacts)."""
    best, best_d = None, np.inf
    for h in holds:
        hx, hy = h.x, h.y
        if pos_of is not None:
            p = pos_of(h.hold_id, frame)
            if p is not None:
                hx, hy = p
        # holds are extended objects: measure to the SURFACE, not the
        # centroid (edge grips on big S-holds are ~0.2 m from center)
        d = max(0.0, float(np.hypot(x - hx, y - hy)) - h.radius_m)
        if d < best_d:
            best, best_d = h, d
    return best, best_d


# ---------------------------------------------------------------------------
# Per-limb state machine
# ---------------------------------------------------------------------------


@dataclass
class _LimbRun:
    """Mutable per-limb tracker state while scanning frames."""

    state: LimbState = LimbState.FREE
    hold: Optional[Hold] = None
    cand_t0: float = 0.0            # time candidate phase began
    contact_t0: float = 0.0
    confs: list[float] = field(default_factory=list)
    releasing_count: int = 0
    release_t0: float = 0.0
    cand_frames: int = 0


def detect_limb_contacts(
    series: pd.DataFrame,
    limb: Limb,
    holds: list[Hold],
    cfg: ContactConfig,
    athlete_id: str,
    id_prefix: str,
    pos_of=None,
) -> tuple[list[Contact], list[MissedHold], list[LimbState]]:
    frames_arr = series["frame"].to_numpy(int)
    t = series["t_s"].to_numpy(float)
    x = series["x_wall"].to_numpy(float)
    y = series["y_wall"].to_numpy(float)
    conf = series["conf"].to_numpy(float)
    v, vy = _speeds(t, x, y, cfg.velocity_smooth_frames)

    d_near = cfg.d_near_hand_m if limb.is_hand else cfg.d_near_foot_m
    d_far = d_near * cfg.release_dist_factor

    contacts: list[Contact] = []
    missed: list[MissedHold] = []
    trace: list[LimbState] = []
    run = _LimbRun()
    n_contacts = 0

    def close_contact(t_end: float) -> None:
        nonlocal n_contacts
        assert run.hold is not None
        duration = t_end - run.contact_t0
        flags: list[str] = []
        if duration <= cfg.brief_contact_s:
            flags.append("brief")
        # slip: very short contact ending with fast downward limb motion
        i_end = int(np.searchsorted(t, t_end))
        down_v = -vy[min(i_end, len(vy) - 1)]
        if duration <= cfg.slip_max_duration_s and down_v >= cfg.slip_min_down_v_mps:
            flags.append("slip")
        c = Contact(
            contact_id=f"{id_prefix}_{limb.value}_{n_contacts:03d}",
            athlete_id=athlete_id,
            limb=limb,
            hold_id=run.hold.hold_id,
            t_start=round(run.contact_t0, 3),
            t_end=round(t_end, 3),
            confidence=round(float(np.mean(run.confs)) if run.confs else 0.0, 3),
            flags=flags,
        )
        contacts.append(c)
        n_contacts += 1

    for i in range(len(t)):
        if conf[i] < cfg.min_kp_conf:
            # low-confidence frame: freeze state, don't accumulate evidence
            trace.append(run.state)
            continue

        hold, d = _nearest_hold(x[i], y[i], holds, pos_of, int(frames_arr[i]))
        near = hold is not None and d < d_near
        still = v[i] < cfg.v_still_mps

        if run.state == LimbState.FREE:
            if near:
                run.state = LimbState.CANDIDATE
                run.hold = hold
                run.cand_t0 = t[i]
                run.cand_frames = 1
                run.confs = [conf[i]]

        elif run.state == LimbState.CANDIDATE:
            if not near or hold is None:
                # abandoned candidate -> potential missed hold
                if run.cand_frames >= cfg.missed_hold_min_frames and run.hold:
                    missed.append(MissedHold(limb=limb, hold_id=run.hold.hold_id, t=round(run.cand_t0, 3)))
                run.state = LimbState.FREE
                run.hold = None
            elif hold.hold_id != run.hold.hold_id:  # switched target
                run.hold = hold
                run.cand_t0 = t[i]
                run.cand_frames = 1
                run.confs = [conf[i]]
            else:
                run.cand_frames += 1
                run.confs.append(conf[i])
                if still and (t[i] - run.cand_t0) >= cfg.t_min_s:
                    run.state = LimbState.CONTACT
                    run.contact_t0 = run.cand_t0  # back-date to first approach

        elif run.state == LimbState.CONTACT:
            run.confs.append(conf[i])
            # hysteresis: need to be clearly far OR clearly fast to begin release
            leaving = (d > d_far) or (v[i] > cfg.v_release_mps)
            if leaving:
                run.state = LimbState.RELEASING
                run.releasing_count = 1
                run.release_t0 = t[i]

        elif run.state == LimbState.RELEASING:
            leaving = (d > d_far) or (v[i] > cfg.v_release_mps)
            if leaving:
                run.releasing_count += 1
                if run.releasing_count >= cfg.release_persist_frames:
                    close_contact(run.release_t0)
                    run = _LimbRun()  # back to FREE
            else:
                run.state = LimbState.CONTACT  # false alarm, still on hold

        trace.append(run.state)

    # end of track: close any open contact at last timestamp
    if run.state in (LimbState.CONTACT, LimbState.RELEASING):
        close_contact(run.release_t0 if run.state == LimbState.RELEASING else t[-1])

    return contacts, missed, trace


# ---------------------------------------------------------------------------
# Athlete-level detection (all limbs + dynamic moves)
# ---------------------------------------------------------------------------


def detect_contacts(
    pose_track: pd.DataFrame,
    wall: WallModel,
    cfg: ContactConfig,
    athlete_id: str,
    pos_of=None,
) -> ContactResult:
    """Run the state machine for all four limbs + derive dynamic windows."""
    result = ContactResult(graph=ContactGraph(athlete_id=athlete_id))
    limb_traces: dict[Limb, list[LimbState]] = {}

    for limb in Limb:
        series = _limb_series(pose_track, LIMB_KEYPOINT[limb])
        if series.empty:
            continue
        contacts, missed, trace = detect_limb_contacts(
            series, limb, wall.holds_for_limb(limb), cfg, athlete_id,
            id_prefix=athlete_id.replace(":", "_"), pos_of=pos_of,
        )
        result.graph.contacts.extend(contacts)
        result.missed_holds.extend(missed)
        limb_traces[limb] = trace

    result.graph.contacts.sort(key=lambda c: c.t_start)
    result.state_traces = limb_traces

    # ---- dynamic moves: no active contact while torso moves upward --------
    # Derived from the EMITTED contact intervals (which back-date t_start to
    # candidate entry), not the live state traces — keeps the two views of
    # "limb is on the wall" consistent.
    torso = (
        pose_track[pose_track["kp_name"].isin(TORSO_KEYPOINTS)]
        .groupby("frame")
        .agg(t_s=("t_s", "first"), y_wall=("y_wall", "mean"))
        .reset_index()
        .sort_values("frame")
    )
    if not torso.empty and result.graph.contacts:
        tt = torso["t_s"].to_numpy(float)
        ty = torso["y_wall"].to_numpy(float)
        _, t_vy = _speeds(tt, np.zeros_like(ty), ty, cfg.velocity_smooth_frames)
        intervals = [(c.t_start, c.t_end) for c in result.graph.contacts]
        eps = 1e-6

        def on_wall(t: float) -> bool:
            return any(a - eps <= t <= b + eps for a, b in intervals)

        airborne = np.array(
            [
                (not on_wall(t)) and t_vy[k] > cfg.torso_up_v_min_mps
                for k, t in enumerate(tt)
            ]
        )
        k = 0
        while k < len(airborne):
            if airborne[k]:
                j = k
                while j < len(airborne) and airborne[j]:
                    j += 1
                if j - k >= cfg.dynamic_min_frames:
                    result.dynamic_windows.append(
                        DynamicWindow(t_start=round(tt[k], 3), t_end=round(tt[j - 1], 3))
                    )
                k = j
            else:
                k += 1

    return result
