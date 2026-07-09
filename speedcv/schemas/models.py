"""Core data schemas for speedcv (schema_version 1).

JSON is the canonical serialization. Dense per-frame data (pose tracks)
lives in Parquet with the column contract defined in POSE_TRACK_COLUMNS,
not as a pydantic model (millions of rows).
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Limb(str, Enum):
    LEFT_HAND = "left_hand"
    RIGHT_HAND = "right_hand"
    LEFT_FOOT = "left_foot"
    RIGHT_FOOT = "right_foot"

    @property
    def is_hand(self) -> bool:
        return self in (Limb.LEFT_HAND, Limb.RIGHT_HAND)


class SegmentKind(str, Enum):
    CLIMB = "climb"
    REPLAY = "replay"
    OTHER = "other"


class Layout(str, Enum):
    SINGLE = "single"
    SPLIT_SCREEN = "split_screen"
    PIP = "pip"


class EventType(str, Enum):
    START = "start"
    FINISH_TOUCH = "finish_touch"
    FALL = "fall"
    LEFT_HAND_GRAB = "left_hand_grab"
    RIGHT_HAND_GRAB = "right_hand_grab"
    LEFT_FOOT_GRAB = "left_foot_grab"
    RIGHT_FOOT_GRAB = "right_foot_grab"
    LEFT_HAND_RELEASE = "left_hand_release"
    RIGHT_HAND_RELEASE = "right_hand_release"
    LEFT_FOOT_RELEASE = "left_foot_release"
    RIGHT_FOOT_RELEASE = "right_foot_release"
    DYNAMIC_MOVE_START = "dynamic_move_start"
    DYNAMIC_MOVE_END = "dynamic_move_end"
    SLIP_EVENT = "slip_event"
    MISSED_HOLD = "missed_hold"


GRAB_EVENT = {
    Limb.LEFT_HAND: EventType.LEFT_HAND_GRAB,
    Limb.RIGHT_HAND: EventType.RIGHT_HAND_GRAB,
    Limb.LEFT_FOOT: EventType.LEFT_FOOT_GRAB,
    Limb.RIGHT_FOOT: EventType.RIGHT_FOOT_GRAB,
}
RELEASE_EVENT = {
    Limb.LEFT_HAND: EventType.LEFT_HAND_RELEASE,
    Limb.RIGHT_HAND: EventType.RIGHT_HAND_RELEASE,
    Limb.LEFT_FOOT: EventType.LEFT_FOOT_RELEASE,
    Limb.RIGHT_FOOT: EventType.RIGHT_FOOT_RELEASE,
}


# ---------------------------------------------------------------------------
# Video / segments
# ---------------------------------------------------------------------------

class VideoSource(BaseModel):
    type: str  # "youtube" | "file"
    url: Optional[str] = None
    path: Optional[str] = None
    download_hash: Optional[str] = None


class VideoMeta(BaseModel):
    schema_version: int = SCHEMA_VERSION
    video_id: str
    source: VideoSource
    fps: float
    width: int
    height: int
    duration_s: float
    segments: list[str] = Field(default_factory=list)


class LaneCrop(BaseModel):
    lane: str  # "A" | "B"
    crop: tuple[int, int, int, int]  # x, y, w, h in pixels


class ClimbSegment(BaseModel):
    schema_version: int = SCHEMA_VERSION
    segment_id: str
    video_id: str
    t_start_s: float
    t_end_s: float
    kind: SegmentKind = SegmentKind.CLIMB
    replay_of: Optional[str] = None
    layout: Layout = Layout.SINGLE
    lanes: list[LaneCrop] = Field(default_factory=list)
    overlay_masks: list[tuple[int, int, int, int]] = Field(default_factory=list)
    timer_roi: Optional[tuple[int, int, int, int]] = None


# ---------------------------------------------------------------------------
# Wall model / calibration
# ---------------------------------------------------------------------------

class Hold(BaseModel):
    hold_id: str            # "H1".."H20" hands, "F1".."F11" foot jibs
    x: float                # meters, canonical wall coords: origin at ground
    y: float                #   level, left edge of lane, viewed facing wall
    kind: str               # "hand" | "foot" | "start_pad" | "finish_pad"
    radius_m: float = 0.12  # effective contact radius
    panel: Optional[str] = None  # official panel, e.g. "DX2" (traceability)
    grid: Optional[str] = None   # official grid position, e.g. "F1"
    orientation: Optional[str] = None  # second bolt position from route map


class WallModel(BaseModel):
    schema_version: int = SCHEMA_VERSION
    wall_model_version: str
    lane_width_m: float
    wall_height_m: float
    holds: list[Hold]
    verified: bool = False  # False => placeholder coordinates, do not trust
    source: Optional[str] = None
    notes: Optional[str] = None

    def hold_map(self) -> dict[str, Hold]:
        return {h.hold_id: h for h in self.holds}

    def holds_for_limb(self, limb: Limb) -> list[Hold]:
        """Holds a limb may plausibly contact. Hands use hand holds +
        finish pad; feet use everything except the finish pad (feet do
        smear on hand holds and the start pad)."""
        if limb.is_hand:
            return [h for h in self.holds if h.kind in ("hand", "finish_pad")]
        return [h for h in self.holds if h.kind in ("hand", "foot", "start_pad")]


class KeyframeHomography(BaseModel):
    frame: int
    H: list[list[float]]  # 3x3 image -> wall (meters)
    reproj_err_px: float = 0.0


class WallCalibration(BaseModel):
    schema_version: int = SCHEMA_VERSION
    segment_id: str
    lane: str
    wall_model_version: str
    homographies: list[KeyframeHomography]
    interpolation: str = "linear"


# ---------------------------------------------------------------------------
# Dense pose track contract (Parquet, not pydantic)
# ---------------------------------------------------------------------------

POSE_TRACK_COLUMNS = [
    "segment_id", "lane", "athlete_id", "frame", "t_s",
    "kp_name", "x_img", "y_img", "x_wall", "y_wall", "conf", "interpolated",
]

# keypoint names used for contact detection
LIMB_KEYPOINT = {
    Limb.LEFT_HAND: "l_hand",    # forearm-extrapolated grip point
    Limb.RIGHT_HAND: "r_hand",
    Limb.LEFT_FOOT: "l_foot",
    Limb.RIGHT_FOOT: "r_foot",
}
TORSO_KEYPOINTS = ["l_hip", "r_hip", "l_shoulder", "r_shoulder"]


# ---------------------------------------------------------------------------
# Contacts / events / timeline
# ---------------------------------------------------------------------------

class Contact(BaseModel):
    contact_id: str
    athlete_id: str
    limb: Limb
    hold_id: str
    t_start: float
    t_end: float
    confidence: float = 1.0
    flags: list[str] = Field(default_factory=list)  # e.g. ["slip"], ["brief"]

    @property
    def duration_s(self) -> float:
        return self.t_end - self.t_start


class ContactGraph(BaseModel):
    schema_version: int = SCHEMA_VERSION
    athlete_id: str
    contacts: list[Contact] = Field(default_factory=list)


class Event(BaseModel):
    t: float
    event: EventType
    hold: Optional[str] = None
    limb: Optional[Limb] = None
    confidence: float = 1.0

    def render(self) -> str:
        parts = [f"t: {self.t:6.2f}", f"event: {self.event.value}"]
        if self.hold:
            parts.append(f"hold: {self.hold}")
        return "  ".join(parts)


class AthleteSummary(BaseModel):
    total_time_s: Optional[float] = None
    result: str = "unknown"  # "finish" | "fall" | "dnf" | "unknown"
    moves: int = 0
    splits: dict[str, float] = Field(default_factory=dict)
    dynamic_moves: int = 0
    slips: int = 0


class AthleteTimeline(BaseModel):
    events: list[Event] = Field(default_factory=list)
    summary: AthleteSummary = Field(default_factory=AthleteSummary)


class RaceResult(BaseModel):
    winner: Optional[str] = None
    margin_s: Optional[float] = None
    official_clock: dict = Field(default_factory=dict)


class EventTimeline(BaseModel):
    schema_version: int = SCHEMA_VERSION
    race_id: str
    athletes: dict[str, AthleteTimeline] = Field(default_factory=dict)
    race: RaceResult = Field(default_factory=RaceResult)
