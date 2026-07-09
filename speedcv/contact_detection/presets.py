"""Tuned ContactConfig presets.

SYNTHETIC_CFG: the class defaults — calibrated for clean, low-jitter tracks
(unit tests, simulation).

REAL_FOOTAGE_CFG: tuned on 25 fps broadcast footage (Tokyo 2020 clip).
Real pose tracks differ from synthetic in kind, not just degree:
  - a latched wrist ORBITS its hold at 1-2 m/s while the body pivots
    around it -> v_still must be much looser than the synthetic 0.55
  - releases are explosive (>4 m/s) -> v_release raised to compensate,
    preserving the grab/release hysteresis gap
  - the pose keypoint is the wrist/toe center, not the fingertips ->
    proximity gates widened by ~3-5 cm
  - 25 fps + keypoint jitter -> slightly longer dwell, more persistence
"""
from speedcv.contact_detection.state_machine import ContactConfig

SYNTHETIC_CFG = ContactConfig()

REAL_FOOTAGE_CFG = ContactConfig(
    v_still_mps=1.8,            # wrist orbit while latched (c03: Miroslaw orbits at 1.3-1.7)
    v_release_mps=3.5,          # explosive release; keeps hysteresis gap
    d_near_hand_m=0.16,         # SURFACE distance gate (radius-aware) + pose jitter
    d_near_foot_m=0.19,         # surface distance; toe keypoint noisier on small jibs
    t_min_s=0.10,               # elite contacts can be ~0.2s total (c03 H14)
    min_kp_conf=0.25,           # MediaPipe visibility scale runs low
    slip_min_down_v_mps=1.8,    # fast footage: avoid false slips
    missed_hold_min_frames=4,   # more persistence before calling a miss
)
