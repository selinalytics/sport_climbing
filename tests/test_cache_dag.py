"""Cache semantics: the credit-efficiency guarantees, verified.

The whole point: changing a downstream config key must NOT re-run
upstream modules, and unchanged runs must be 100% cache hits.
"""
from __future__ import annotations

import json
from pathlib import Path

from speedcv.cache.store import Artifact, CacheStore, Module, Pipeline, hash_file


def _write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj, sort_keys=True))
    return path


def make_pipeline(tmp_path: Path):
    store = CacheStore(tmp_path / "cache")
    pipe = Pipeline(store, tmp_path / "work")
    calls = {"pose": 0, "contact": 0, "timeline": 0}

    def run_pose(inputs, config, workdir):
        calls["pose"] += 1
        out = _write_json(workdir / "pose.json",
                          {"model": config.get("pose.model"), "data": [1, 2, 3]})
        return {"pose": out}

    def run_contact(inputs, config, workdir):
        calls["contact"] += 1
        pose = inputs["pose:pose"].read_json()
        out = _write_json(
            workdir / "contacts.json",
            {"thr": config.get("contact.d_near_hand_m"),
             "n": len(pose["data"]), "from_model": pose["model"]},
        )
        return {"contacts": out}

    def run_timeline(inputs, config, workdir):
        calls["timeline"] += 1
        return {"timeline": _write_json(workdir / "tl.json", {"ok": True})}

    pipe.add(Module("pose", "1.0", ["pose.model"], [], run_pose))
    pipe.add(Module("contact", "1.0", ["contact.d_near_hand_m"], ["pose"], run_contact))
    pipe.add(Module("timeline", "1.0", [], ["contact"], run_timeline))
    return pipe, calls


BASE_CFG = {"pose.model": "rtmpose-m", "contact.d_near_hand_m": 0.15,
            "irrelevant.key": "x"}


def test_full_run_then_full_cache_hit(tmp_path):
    pipe, calls = make_pipeline(tmp_path)
    _, r1 = pipe.run(["timeline"], BASE_CFG)
    assert r1.executed == ["pose", "contact", "timeline"] and r1.cached == []
    _, r2 = pipe.run(["timeline"], BASE_CFG)
    assert r2.executed == [] and r2.cached == ["pose", "contact", "timeline"]
    assert calls == {"pose": 1, "contact": 1, "timeline": 1}


def test_downstream_config_change_skips_upstream(tmp_path):
    """The credit-efficiency core: tuning contact never re-runs pose."""
    pipe, calls = make_pipeline(tmp_path)
    pipe.run(["timeline"], BASE_CFG)
    cfg2 = dict(BASE_CFG, **{"contact.d_near_hand_m": 0.12})
    _, r = pipe.run(["timeline"], cfg2)
    assert r.cached == ["pose"]
    assert r.executed == ["contact", "timeline"]
    assert calls["pose"] == 1 and calls["contact"] == 2


def test_undeclared_config_key_is_ignored(tmp_path):
    pipe, calls = make_pipeline(tmp_path)
    pipe.run(["timeline"], BASE_CFG)
    _, r = pipe.run(["timeline"], dict(BASE_CFG, **{"irrelevant.key": "changed"}))
    assert r.executed == [] and len(r.cached) == 3


def test_upstream_change_invalidates_downstream(tmp_path):
    pipe, calls = make_pipeline(tmp_path)
    pipe.run(["timeline"], BASE_CFG)
    _, r = pipe.run(["timeline"], dict(BASE_CFG, **{"pose.model": "vitpose-b"}))
    assert r.executed == ["pose", "contact", "timeline"]


def test_seed_input_change_invalidates(tmp_path):
    pipe, calls = make_pipeline(tmp_path)
    v1 = _write_json(tmp_path / "v1.json", {"video": 1})
    v2 = _write_json(tmp_path / "v2.json", {"video": 2})
    seed1 = {"video": Artifact(path=v1, content_hash=hash_file(v1))}
    seed2 = {"video": Artifact(path=v2, content_hash=hash_file(v2))}
    _, r1 = pipe.run(["timeline"], BASE_CFG, seed_inputs=seed1)
    _, r2 = pipe.run(["timeline"], BASE_CFG, seed_inputs=seed1)
    _, r3 = pipe.run(["timeline"], BASE_CFG, seed_inputs=seed2)
    assert r2.executed == []
    assert r3.executed == ["pose", "contact", "timeline"]


def test_version_bump_reruns_module_with_early_cutoff(tmp_path):
    """Version bump re-runs the module, BUT if its output is byte-identical,
    downstream fingerprints (keyed on content hashes) are unchanged and hit
    cache — the content-addressed 'early cutoff' optimization."""
    pipe, calls = make_pipeline(tmp_path)
    pipe.run(["timeline"], BASE_CFG)
    pipe.modules["contact"].version = "1.1"
    _, r = pipe.run(["timeline"], BASE_CFG)
    assert r.executed == ["contact"]          # bumped module re-runs
    assert set(r.cached) == {"pose", "timeline"}  # identical output => cutoff
    assert calls["timeline"] == 1


def test_cache_survives_new_store_instance(tmp_path):
    pipe, _ = make_pipeline(tmp_path)
    pipe.run(["timeline"], BASE_CFG)
    pipe2, calls2 = make_pipeline(tmp_path)  # fresh objects, same cache dir
    _, r = pipe2.run(["timeline"], BASE_CFG)
    assert r.executed == [] and calls2 == {"pose": 0, "contact": 0, "timeline": 0}
