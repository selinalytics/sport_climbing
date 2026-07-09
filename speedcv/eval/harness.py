"""Evaluation harness: scored ground truth for pipeline changes.

Encodes the corpus-review discipline (four rounds of frame-by-frame user
verification) into annotations that score automatically:

- TIMED EVENTS   {"kind": "event", "event": "...", "hold": "H13",
                  "limb": "right_hand", "t": 4.4, "tol": 0.35}
  Passes if a matching event exists within +/- tol (clip time).
- SEQUENCES      {"kind": "sequence", "limb": "left_hand",
                  "holds": ["H5", "H14", "H16"]}
  Passes if the limb's grab sequence contains the holds as a subsequence.
- SANITY         {"kind": "sanity", ...bounds...}
  Structural invariants (move counts, monotonic splits, nothing after
  finish, total-time window vs the official clock).

Annotations contain ONLY verified facts (user pixel reviews, broadcast
clock reconciliation, official results) — never system output pasted back
as truth. Known misses carry "expected_fail": true — they don't gate, but
the harness celebrates loudly if they start passing.

Baselines snapshot the current per-item status; every eval run reports
regressions (pass -> fail) and improvements (fail -> pass) against it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from speedcv.schemas.models import Event, EventTimeline, EventType, GRAB_EVENT, Limb


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class ItemResult:
    name: str
    status: str          # "pass" | "fail" | "known_fail" | "surprise_pass"
    detail: str = ""


@dataclass
class ClipScore:
    clip_id: str
    items: list[ItemResult] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def n_pass(self):
        return sum(1 for i in self.items if i.status in ("pass", "surprise_pass"))

    @property
    def n_fail(self):
        return sum(1 for i in self.items if i.status == "fail")


def _is_subsequence(needle: list[str], hay: list[str]) -> bool:
    it = iter(hay)
    return all(any(h == n for h in it) for n in needle)


def score_clip(ann: dict, events: list[Event], tl: EventTimeline) -> ClipScore:
    score = ClipScore(clip_id=ann["clip_id"])
    summary = next(iter(tl.athletes.values())).summary

    grabs_by_limb: dict[str, list[tuple[float, str]]] = {}
    for e in events:
        if e.event in GRAB_EVENT.values() and e.limb and e.hold:
            grabs_by_limb.setdefault(e.limb.value, []).append((e.t, e.hold))

    for exp in ann.get("expect", []):
        kind = exp["kind"]
        known_fail = bool(exp.get("expected_fail"))

        if kind == "event":
            etype = EventType(exp["event"])
            limb = Limb(exp["limb"]) if exp.get("limb") else None
            matches = [
                e for e in events
                if e.event == etype
                and (exp.get("hold") is None or e.hold == exp["hold"])
                and (limb is None or e.limb == limb)
                and abs(e.t - exp["t"]) <= exp.get("tol", 0.3)
            ]
            name = f"{exp['event']}"
            if exp.get("hold"):
                name += f" {exp['hold']}"
            if exp.get("limb"):
                name = f"{exp['limb']} " + name
            name += f" @ {exp['t']:.2f}±{exp.get('tol', 0.3):.2f}"
            if matches:
                status = "surprise_pass" if known_fail else "pass"
                detail = f"found at t={matches[0].t:.2f}"
            else:
                status = "known_fail" if known_fail else "fail"
                near = [e for e in events if e.event == etype
                        and (exp.get("hold") is None or e.hold == exp["hold"])]
                detail = (f"nearest at t={min(near, key=lambda e: abs(e.t - exp['t'])).t:.2f}"
                          if near else "no matching event at all")
            score.items.append(ItemResult(name, status, detail))

        elif kind == "sequence":
            seq = [h for _, h in sorted(grabs_by_limb.get(exp["limb"], []))]
            ok = _is_subsequence(exp["holds"], seq)
            name = f"{exp['limb']} sequence ⊇ {'-'.join(exp['holds'])}"
            status = ("surprise_pass" if known_fail else "pass") if ok else \
                     ("known_fail" if known_fail else "fail")
            score.items.append(ItemResult(name, status, f"actual: {'-'.join(seq)}"))

        elif kind == "sanity":
            checks: list[tuple[str, bool, str]] = []
            if "official_time_s" in exp:
                tot = summary.total_time_s
                lo, hi = exp.get("total_window", [-0.35, 0.10])
                ok = tot is not None and \
                    exp["official_time_s"] + lo <= tot <= exp["official_time_s"] + hi
                checks.append((f"total {tot} vs official {exp['official_time_s']} "
                               f"(window {lo:+}/{hi:+})", ok, ""))
            if exp.get("result"):
                checks.append((f"result == {exp['result']}",
                               summary.result == exp["result"], f"got {summary.result}"))
            if "moves_range" in exp:
                lo, hi = exp["moves_range"]
                checks.append((f"moves in [{lo},{hi}]", lo <= summary.moves <= hi,
                               f"got {summary.moves}"))
            if exp.get("splits_monotonic") and len(summary.splits) >= 2:
                vals = list(summary.splits.values())
                checks.append(("splits monotonic", vals == sorted(vals), str(vals)))
            if exp.get("no_events_after_finish"):
                tf = next((e.t for e in events if e.event == EventType.FINISH_TOUCH), None)
                ok = tf is None or all(e.t <= tf for e in events)
                checks.append(("no events after finish", ok, ""))
            for name, ok, detail in checks:
                score.items.append(ItemResult(name, "pass" if ok else "fail", detail))

    score.metrics = {
        "total_time_s": summary.total_time_s,
        "moves": summary.moves,
        "slips": summary.slips,
        "dynamic_moves": summary.dynamic_moves,
        "splits": summary.splits,
        "n_missed_hold_events": sum(1 for e in events
                                    if e.event == EventType.MISSED_HOLD),
    }
    return score


# ---------------------------------------------------------------------------
# Running + baseline comparison
# ---------------------------------------------------------------------------


def run_clip(ann: dict, video_dir: Path, cache_dir: Path) -> tuple[list[Event], EventTimeline]:
    from speedcv.cli import _assemble_config  # single source of config truth
    from speedcv.pipeline import build_analyze_pipeline, make_seed

    video = video_dir / ann["video"]
    if not video.exists():
        raise FileNotFoundError(f"{ann['clip_id']}: video not found: {video}")
    args = ann.get("args", {})
    config = _assemble_config(
        t0=args.get("t0", 0.0), t1=args.get("t1"),
        race_id=ann["clip_id"], preset=args.get("preset", "real"),
        overrides={}, speed=2.0,
    )
    pipe = build_analyze_pipeline(cache_dir)
    results, _ = pipe.run(["timeline"], config, seed_inputs=make_seed(video))
    events = [Event.model_validate(e)
              for e in json.loads(Path(results["events"]["events"].path).read_text())]
    tl = EventTimeline.model_validate_json(
        Path(results["timeline"]["timeline"].path).read_text())
    return events, tl


def compare_to_baseline(score: ClipScore, baseline: dict | None) -> tuple[list[str], list[str]]:
    """Returns (regressions, improvements) vs the stored baseline."""
    if not baseline:
        return [], []
    prev = {i["name"]: i["status"] for i in baseline.get("items", [])}
    regressions, improvements = [], []
    for item in score.items:
        old = prev.get(item.name)
        if old is None:
            continue
        was_ok = old in ("pass", "surprise_pass")
        is_ok = item.status in ("pass", "surprise_pass")
        if was_ok and not is_ok:
            regressions.append(item.name)
        elif not was_ok and is_ok:
            improvements.append(item.name)
    return regressions, improvements


def render_scorecard(score: ClipScore, regressions: list[str],
                     improvements: list[str]) -> str:
    icons = {"pass": "✅", "fail": "❌", "known_fail": "▫️ known",
             "surprise_pass": "🎉 NEW PASS"}
    lines = [f"── {score.clip_id} ──  {score.n_pass} pass / {score.n_fail} fail"]
    for i in score.items:
        mark = "  ⚠️ REGRESSION" if i.name in regressions else \
               ("  ⬆ improved" if i.name in improvements else "")
        detail = f"   ({i.detail})" if i.detail else ""
        lines.append(f"  {icons[i.status]:<12} {i.name}{detail}{mark}")
    m = score.metrics
    lines.append(f"  metrics: total={m['total_time_s']} moves={m['moves']} "
                 f"slips={m['slips']} dyn={m['dynamic_moves']} "
                 f"missed_hold_events={m['n_missed_hold_events']}")
    return "\n".join(lines)


def baseline_path(annotations_dir: Path, clip_id: str) -> Path:
    return annotations_dir / "baselines" / f"{clip_id}.json"


def save_baseline(annotations_dir: Path, score: ClipScore) -> None:
    p = baseline_path(annotations_dir, score.clip_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "clip_id": score.clip_id,
        "items": [{"name": i.name, "status": i.status} for i in score.items],
        "metrics": score.metrics,
    }, indent=1))
