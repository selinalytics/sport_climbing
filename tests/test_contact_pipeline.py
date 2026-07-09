"""End-to-end: synthetic pose track -> contacts -> events -> timeline."""
from __future__ import annotations

import pytest

from speedcv.contact_detection.state_machine import ContactConfig, detect_contacts
from speedcv.event_generation.events import generate_events
from speedcv.schemas.models import EventType, Limb
from speedcv.timeline.summary import build_timeline, render_l1, render_l2
from tests.synthetic import ATHLETE_ID, make_synthetic_climb
from speedcv.wall_calibration.wall_model import load_wall_model


@pytest.fixture(scope="module")
def pipeline_outputs():
    track, gt = make_synthetic_climb()
    wall = load_wall_model()
    cfg = ContactConfig()
    cres = detect_contacts(track, wall, cfg, ATHLETE_ID)
    events = generate_events(cres, wall, track)
    tl = build_timeline("race_synth", {ATHLETE_ID: events}, {ATHLETE_ID: track})
    return track, gt, cres, events, tl


def _hold_sequence(contacts, limb: Limb):
    return [c.hold_id for c in contacts if c.limb == limb]


def test_hold_sequences_exact(pipeline_outputs):
    _, gt, cres, _, _ = pipeline_outputs
    for limb_name, expected in gt["hold_sequences"].items():
        got = _hold_sequence(cres.graph.contacts, Limb(limb_name))
        assert got == expected, f"{limb_name}: {got} != {expected}"


def test_contact_timing_accuracy(pipeline_outputs):
    """Grab times within 100 ms of ground-truth arrivals (design target)."""
    _, _, cres, _, _ = pipeline_outputs
    expected_arrivals = {
        (Limb.LEFT_HAND, "H3"): 1.00,
        (Limb.RIGHT_HAND, "H4"): 0.80,
        (Limb.LEFT_FOOT, "F3"): 1.10,
        (Limb.LEFT_HAND, "H5"): 2.20,
    }
    for (limb, hold), t_gt in expected_arrivals.items():
        c = next(c for c in cres.graph.contacts if c.limb == limb and c.hold_id == hold)
        assert abs(c.t_start - t_gt) <= 0.10, (limb, hold, c.t_start, t_gt)


def test_slip_detected(pipeline_outputs):
    _, gt, cres, events, _ = pipeline_outputs
    limb, hold = gt["slip"]
    slips = [c for c in cres.graph.contacts if "slip" in c.flags]
    assert len(slips) == 1
    assert slips[0].limb == Limb(limb) and slips[0].hold_id == hold
    assert any(e.event == EventType.SLIP_EVENT and e.hold == hold for e in events)


def test_missed_hold_detected(pipeline_outputs):
    _, gt, cres, _, _ = pipeline_outputs
    limb, hold = gt["missed"]
    pairs = {(m.limb.value, m.hold_id) for m in cres.missed_holds}
    assert (limb, hold) in pairs


def test_dynamic_move_window(pipeline_outputs):
    _, gt, cres, events, _ = pipeline_outputs
    lo, hi = gt["dynamic_window"]
    assert len(cres.dynamic_windows) == 1, cres.dynamic_windows
    w = cres.dynamic_windows[0]
    assert lo - 0.1 <= w.t_start and w.t_end <= hi + 0.1, w
    assert sum(1 for e in events if e.event == EventType.DYNAMIC_MOVE_START) == 1


def test_start_and_finish(pipeline_outputs):
    _, gt, _, events, _ = pipeline_outputs
    start = next(e for e in events if e.event == EventType.START)
    finish = next(e for e in events if e.event == EventType.FINISH_TOUCH)
    assert abs(start.t - gt["start_t"]) <= 0.15
    assert abs(finish.t - gt["finish_t"]) <= 0.10
    # events are time-ordered and nothing after the finish touch
    ts = [e.t for e in events]
    assert ts == sorted(ts)
    assert max(ts) == finish.t


def test_summary_l1(pipeline_outputs):
    _, gt, _, _, tl = pipeline_outputs
    s = tl.athletes[ATHLETE_ID].summary
    assert s.result == "finish"
    assert s.moves == gt["moves"]
    assert s.slips == 1
    assert s.dynamic_moves >= 1
    expected_total = gt["finish_t"] - gt["start_t"]
    assert s.total_time_s == pytest.approx(expected_total, abs=0.15)
    assert "5m" in s.splits and "10m" in s.splits
    assert 0 < s.splits["5m"] < s.splits["10m"] < expected_total + 0.2
    assert tl.race.winner == ATHLETE_ID


def test_renderers_smoke(pipeline_outputs):
    _, _, _, _, tl = pipeline_outputs
    l1, l2 = render_l1(tl), render_l2(tl)
    assert "moves" in l1 and "Winner" in l1
    assert "right_hand_grab" in l2 and "hold: H4" in l2
