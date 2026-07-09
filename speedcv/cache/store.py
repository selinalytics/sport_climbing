"""Content-addressed module cache and DAG runner.

Design (see system design §6):

- Every module declares: name, version, and the exact config keys it reads.
- fingerprint = sha256(name, version, {declared config keys}, input artifact hashes)
- Outputs are stored under cache_dir/<module>/<fingerprint>/ with a manifest.
- The DAG runner walks modules in dependency order; a module runs ONLY if its
  fingerprint is not already in the store. Changing a contact threshold
  therefore never re-runs pose.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def hash_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def hash_obj(obj: Any) -> str:
    return hash_bytes(_canonical_json(obj).encode())


def hash_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return "sha256:" + h.hexdigest()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Artifact:
    """A cached output: a file on disk plus its content hash."""

    path: Path
    content_hash: str
    name: str = ""

    def read_json(self) -> Any:
        return json.loads(Path(self.path).read_text())


class CacheStore:
    """Directory-backed content-addressed store with a JSON index."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "cache_index.json"
        self._index: dict[str, dict] = {}
        if self.index_path.exists():
            self._index = json.loads(self.index_path.read_text())

    # -- index ------------------------------------------------------------
    def _save_index(self) -> None:
        self.index_path.write_text(json.dumps(self._index, indent=1))

    def has(self, module: str, fingerprint: str) -> bool:
        return fingerprint in self._index.get(module, {})

    # -- write ------------------------------------------------------------
    def put(
        self,
        module: str,
        fingerprint: str,
        outputs: dict[str, Path],
        meta: Optional[dict] = None,
    ) -> dict[str, Artifact]:
        """Move produced files into the store under module/fingerprint/."""
        dest = self.root / module / fingerprint
        dest.mkdir(parents=True, exist_ok=True)
        arts: dict[str, Artifact] = {}
        manifest: dict[str, Any] = {
            "module": module,
            "fingerprint": fingerprint,
            "created_at": time.time(),
            "meta": meta or {},
            "outputs": {},
        }
        for name, src in outputs.items():
            src = Path(src)
            target = dest / src.name
            if src.resolve() != target.resolve():
                shutil.copy2(src, target)
            chash = hash_file(target)
            arts[name] = Artifact(path=target, content_hash=chash, name=name)
            manifest["outputs"][name] = {"file": target.name, "hash": chash}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
        self._index.setdefault(module, {})[fingerprint] = {
            "dir": str(dest),
            "outputs": manifest["outputs"],
            "created_at": manifest["created_at"],
        }
        self._save_index()
        return arts

    # -- read -------------------------------------------------------------
    def get(self, module: str, fingerprint: str) -> dict[str, Artifact]:
        entry = self._index[module][fingerprint]
        d = Path(entry["dir"])
        return {
            name: Artifact(path=d / info["file"], content_hash=info["hash"], name=name)
            for name, info in entry["outputs"].items()
        }


# ---------------------------------------------------------------------------
# Modules and DAG
# ---------------------------------------------------------------------------

# A module's run function: (inputs, config, workdir) -> {output_name: file_path}
RunFn = Callable[[dict[str, Artifact], dict, Path], dict[str, Path]]


@dataclass
class Module:
    name: str
    version: str
    config_keys: list[str]          # ONLY these keys enter the fingerprint
    depends_on: list[str]           # upstream module names
    run: RunFn
    meta: dict = field(default_factory=dict)

    def fingerprint(self, config: dict, inputs: dict[str, Artifact]) -> str:
        cfg = {k: config.get(k) for k in sorted(self.config_keys)}
        input_hashes = sorted(a.content_hash for a in inputs.values())
        return hash_obj(
            {
                "module": self.name,
                "version": self.version,
                "config": cfg,
                "inputs": input_hashes,
            }
        )[7:23]  # short, filesystem-friendly slice of the sha256


@dataclass
class RunReport:
    executed: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    fingerprints: dict[str, str] = field(default_factory=dict)


class Pipeline:
    """Minimal DAG runner over Modules with content-addressed caching."""

    def __init__(self, store: CacheStore, workdir: Path | str):
        self.store = store
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.modules: dict[str, Module] = {}

    def add(self, module: Module) -> None:
        self.modules[module.name] = module

    def _topo_order(self, targets: list[str]) -> list[str]:
        order: list[str] = []
        seen: set[str] = set()
        visiting: set[str] = set()

        def visit(name: str) -> None:
            if name in seen:
                return
            if name in visiting:
                raise ValueError(f"cycle detected at module '{name}'")
            visiting.add(name)
            for dep in self.modules[name].depends_on:
                visit(dep)
            visiting.discard(name)
            seen.add(name)
            order.append(name)

        for t in targets:
            visit(t)
        return order

    def run(
        self,
        targets: list[str],
        config: dict,
        seed_inputs: Optional[dict[str, Artifact]] = None,
    ) -> tuple[dict[str, dict[str, Artifact]], RunReport]:
        """Run target modules (and dependencies). Returns per-module outputs.

        seed_inputs: external artifacts (e.g. the source video file) available
        to modules as inputs named "seed:<name>".
        """
        seed = {f"seed:{k}": v for k, v in (seed_inputs or {}).items()}
        results: dict[str, dict[str, Artifact]] = {}
        report = RunReport()

        for name in self._topo_order(targets):
            mod = self.modules[name]
            inputs: dict[str, Artifact] = dict(seed)
            for dep in mod.depends_on:
                for out_name, art in results[dep].items():
                    inputs[f"{dep}:{out_name}"] = art

            fp = mod.fingerprint(config, inputs)
            report.fingerprints[name] = fp

            if self.store.has(name, fp):
                results[name] = self.store.get(name, fp)
                report.cached.append(name)
                continue

            mod_workdir = self.workdir / name / fp
            mod_workdir.mkdir(parents=True, exist_ok=True)
            produced = mod.run(inputs, config, mod_workdir)
            results[name] = self.store.put(
                name, fp, produced, meta={"version": mod.version}
            )
            report.executed.append(name)

        return results, report
