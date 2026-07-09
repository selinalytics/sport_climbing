"""speedcv CLI (v0.1).

    python -m speedcv.cli demo            # synthetic climb through the full DAG
    python -m speedcv.cli demo --d-near-hand 0.12   # rerun: only contact+downstream execute

Real-video commands (`analyze <url>`) arrive in v0.2 once ingestion and
pose modules land; the DAG, cache, schemas, and reasoning layers below are
the ones they will plug into unchanged.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import typer

from speedcv.cache.store import CacheStore, Module, Pipeline
from speedcv.contact_detection.state_machine import ContactConfig, detect_contacts
from speedcv.event_generation.events import generate_events
from speedcv.schemas.models import Event, EventTimeline
from speedcv.timeline.summary import build_timeline, render_l1, render_l2
from speedcv.wall_calibration.wall_model import load_wall_model

app = typer.Typer(add_completion=False)


@app.callback()
def _root():
    """speedcv — speed climbing video intelligence."""


# ---------------------------------------------------------------------------
# Module definitions (v0.1: pose is synthetic; v0.2 swaps in RTMPose — the
# module contract and everything downstream stay identical)
# ---------------------------------------------------------------------------


def _run_pose(inputs, config, workdir: Path):
    from tests.synthetic import make_synthetic_climb

    track, _ = make_synthetic_climb()
    out = workdir / "pose_track.parquet"
    track.to_parquet(out)
    return {"pose_track": out}


def _run_contact(inputs, config, workdir: Path):
    track = pd.read_parquet(inputs["pose:pose_track"].path)
    wall = load_wall_model(config.get("wall.model", "ifsc_official_v1"))
    cfg = ContactConfig(**config.get("contact", {}))
    athlete_id = str(track["athlete_id"].iloc[0])
    res = detect_contacts(track, wall, cfg, athlete_id)
    out = workdir / "contacts.json"
    out.write_text(res.graph.model_dump_json(indent=1))
    aux = workdir / "aux.json"
    aux.write_text(json.dumps({
        "missed": [{"limb": m.limb.value, "hold_id": m.hold_id, "t": m.t}
                    for m in res.missed_holds],
        "dynamic": [{"t_start": w.t_start, "t_end": w.t_end}
                     for w in res.dynamic_windows],
    }))
    return {"contacts": out, "aux": aux}


def _run_events(inputs, config, workdir: Path):
    # Recompute from contact outputs + pose (events are cheap and deterministic)
    from speedcv.contact_detection.state_machine import (
        ContactResult, DynamicWindow, MissedHold,
    )
    from speedcv.schemas.models import ContactGraph, Limb

    track = pd.read_parquet(inputs["pose:pose_track"].path)
    graph = ContactGraph.model_validate_json(
        Path(inputs["contact:contacts"].path).read_text()
    )
    aux = inputs["contact:aux"].read_json()
    res = ContactResult(
        graph=graph,
        missed_holds=[MissedHold(limb=Limb(m["limb"]), hold_id=m["hold_id"], t=m["t"])
                      for m in aux["missed"]],
        dynamic_windows=[DynamicWindow(**w) for w in aux["dynamic"]],
    )
    wall = load_wall_model(config.get("wall.model", "ifsc_official_v1"))
    events = generate_events(res, wall, track)
    out = workdir / "events.json"
    out.write_text(json.dumps([e.model_dump(mode="json") for e in events], indent=1))
    return {"events": out}


def _run_timeline(inputs, config, workdir: Path):
    track = pd.read_parquet(inputs["pose:pose_track"].path)
    events = [Event.model_validate(e) for e in inputs["events:events"].read_json()]
    athlete_id = str(track["athlete_id"].iloc[0])
    tl = build_timeline(config.get("race.id", "race_demo"),
                        {athlete_id: events}, {athlete_id: track})
    out = workdir / "timeline.json"
    out.write_text(tl.model_dump_json(indent=1))
    return {"timeline": out}


def build_demo_pipeline(cache_dir: Path, workdir: Path) -> Pipeline:
    pipe = Pipeline(CacheStore(cache_dir), workdir)
    pipe.add(Module("pose", "0.1", ["pose.source"], [], _run_pose))
    pipe.add(Module("contact", "0.1", ["contact", "wall.model"], ["pose"], _run_contact))
    pipe.add(Module("events", "0.1", ["wall.model"], ["pose", "contact"], _run_events))
    pipe.add(Module("timeline", "0.1", ["race.id"], ["pose", "events"], _run_timeline))
    return pipe


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _assemble_config(t0, t1, race_id, preset, overrides, speed):
    """Single source of truth for pipeline config (used by analyze + eval —
    the harness must score EXACTLY what analyze runs)."""
    from speedcv.pipeline import resolve_contact_cfg

    return {
        "segment.t0": t0, "segment.t1": t1,
        "wall.model": "ifsc_official_v1",
        "pose.model_complexity": 1,
        "contact.preset": preset, "contact.overrides": overrides,
        "contact.resolved": resolve_contact_cfg(preset, overrides).model_dump(),
        "events.finish_margin_m": 0.15,
        "race.id": race_id,
        "render.speed": speed,
    }


@app.command()
def eval(
    annotations: Path = typer.Option(Path("annotations"), help="annotations dir"),
    video_dir: Path = typer.Option(Path("."), help="where the clip files live"),
    cache_dir: Path = typer.Option(Path.home() / ".speedcv_cache"),
    clips: str = typer.Option(None, help="comma-separated clip ids (default all)"),
    update_baseline: bool = typer.Option(False, "--update-baseline",
                                         help="snapshot current status as baseline"),
):
    """Score the pipeline against annotated ground truth; flag regressions."""
    import json as _json

    from speedcv.eval.harness import (baseline_path, compare_to_baseline,
                                      render_scorecard, run_clip, save_baseline,
                                      score_clip)

    ann_files = sorted(annotations.glob("*.json"))
    if not ann_files:
        typer.echo(f"no annotations in {annotations}/"); raise typer.Exit(1)
    wanted = set(clips.split(",")) if clips else None
    any_regression = False
    for f in ann_files:
        ann = _json.loads(f.read_text())
        if wanted and ann["clip_id"] not in wanted:
            continue
        events, tl = run_clip(ann, video_dir, cache_dir)
        score = score_clip(ann, events, tl)
        bp = baseline_path(annotations, ann["clip_id"])
        baseline = _json.loads(bp.read_text()) if bp.exists() else None
        reg, imp = compare_to_baseline(score, baseline)
        typer.echo(render_scorecard(score, reg, imp))
        if baseline is None:
            typer.echo("  (no baseline yet — run with --update-baseline to set one)")
        if reg:
            any_regression = True
        if update_baseline:
            save_baseline(annotations, score)
            typer.echo("  baseline updated")
        typer.echo("")
    if any_regression:
        typer.echo("⚠️  REGRESSIONS DETECTED"); raise typer.Exit(2)


@app.command()
def analyze(
    video: Path = typer.Argument(..., help="video file (single lane, single athlete)"),
    t0: float = typer.Option(0.0, help="segment start (s)"),
    t1: float = typer.Option(None, help="segment end (s); default = full video"),
    race_id: str = typer.Option("race", help="race identifier"),
    preset: str = typer.Option("real", help="contact preset: real | synthetic"),
    render: bool = typer.Option(False, "--render", help="also render the overlay mp4"),
    speed: float = typer.Option(2.0, help="overlay slow-motion factor"),
    cache_dir: Path = typer.Option(Path.home() / ".speedcv_cache"),
    d_near_hand: float = typer.Option(None, help="override: hand proximity gate (m)"),
    v_still: float = typer.Option(None, help="override: stillness gate (m/s)"),
):
    """Analyze a climb video end-to-end through the cached DAG pipeline."""
    from speedcv.pipeline import (build_analyze_pipeline, make_seed,
                                  resolve_contact_cfg)

    overrides = {}
    if d_near_hand is not None:
        overrides["d_near_hand_m"] = d_near_hand
    if v_still is not None:
        overrides["v_still_mps"] = v_still

    config = _assemble_config(t0, t1, race_id, preset, overrides, speed)
    pipe = build_analyze_pipeline(cache_dir)
    targets = ["render"] if render else ["timeline"]

    t_wall = time.perf_counter()
    results, report = pipe.run(targets, config, seed_inputs=make_seed(video))
    dt = time.perf_counter() - t_wall

    typer.echo(f"\nexecuted: {report.executed or '—'}")
    typer.echo(f"cached:   {report.cached or '—'}")
    typer.echo(f"wall time: {dt:.1f} s\n")
    typer.echo("=== Level 1 — Quick Summary ===")
    typer.echo(Path(results["timeline"]["l1"].path).read_text())
    typer.echo("\n=== Level 2 — Event Log ===")
    typer.echo(Path(results["timeline"]["l2"].path).read_text())
    if render:
        typer.echo(f"\noverlay video: {results['render']['overlay'].path}")
    typer.echo(f"\nL3 dense data: {results['pose']['pose_track'].path}"
               if "pose" in results else "")


@app.command()
def demo(
    cache_dir: Path = typer.Option(Path("/tmp/speedcv_cache")),
    d_near_hand: float = typer.Option(0.15, help="hand proximity gate (m)"),
    dense: bool = typer.Option(False, "--dense", help="also print L3 pointers"),
):
    """Run the synthetic climb through the cached DAG pipeline."""
    pipe = build_demo_pipeline(cache_dir, cache_dir / "work")
    config = {
        "pose.source": "synthetic-v1",
        "contact": {"d_near_hand_m": d_near_hand},
        "wall.model": "ifsc_official_v1",
        "race.id": "race_synth",
    }
    t0 = time.perf_counter()
    results, report = pipe.run(["timeline"], config)
    dt = time.perf_counter() - t0

    typer.echo(f"executed: {report.executed or '—'}")
    typer.echo(f"cached:   {report.cached or '—'}")
    typer.echo(f"wall time: {dt*1000:.0f} ms\n")

    tl = EventTimeline.model_validate_json(
        Path(results["timeline"]["timeline"].path).read_text()
    )
    typer.echo("=== Level 1 — Quick Summary ===")
    typer.echo(render_l1(tl))
    typer.echo("\n=== Level 2 — Event Log ===")
    typer.echo(render_l2(tl))
    if dense:
        typer.echo("\n=== Level 3 — Dense data (pointers only) ===")
        typer.echo(f"pose_track: {results['pose']['pose_track'].path}")


if __name__ == "__main__":
    app()
