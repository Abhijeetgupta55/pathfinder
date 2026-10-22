"""Run provenance: what code and what versions produced a set of numbers.

Every run directory records the repository commit, the pinned third-party
commits, the exact package versions, and `pip freeze`. There is no fallback for
missing provenance: a number that cannot be traced back to the code that made it
does not belong in a report, so collection raises instead of guessing.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

#: Packages whose versions materially change results and are always recorded.
TRACKED_PACKAGES: tuple[str, ...] = (
    "pogema",
    "pogema-toolbox",
    "torch",
    "numpy",
    "pydantic",
    "pyarrow",
)


class ProvenanceError(RuntimeError):
    """Raised when provenance cannot be established."""


@dataclass(frozen=True)
class GitState:
    """The commit a working tree is at, and whether it has uncommitted changes."""

    commit: str
    dirty: bool

    def as_dict(self) -> dict[str, Any]:
        return {"commit": self.commit, "dirty": self.dirty}


@dataclass(frozen=True)
class ThirdPartyPin:
    """A pinned external dependency, as declared in third_party_pins.json."""

    name: str
    url: str
    commit: str
    mode: str
    path: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Provenance:
    """Everything needed to identify the code that produced a run."""

    created_utc: str
    repo: GitState
    third_party: dict[str, dict[str, Any]]
    package_versions: dict[str, str]
    torch_build: dict[str, Any]
    python_version: str
    platform: str
    pip_freeze: list[str] = field(repr=False, default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "created_utc": self.created_utc,
            "repo": self.repo.as_dict(),
            "third_party": self.third_party,
            "package_versions": self.package_versions,
            "torch_build": self.torch_build,
            "python_version": self.python_version,
            "platform": self.platform,
            "pip_freeze": self.pip_freeze,
        }


def _run(args: list[str], cwd: Path | None = None) -> str:
    try:
        completed = subprocess.run(
            args, cwd=None if cwd is None else str(cwd),
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError as exc:
        raise ProvenanceError(f"executable not found: {args[0]}") from exc
    if completed.returncode != 0:
        raise ProvenanceError(
            f"command failed ({' '.join(args)}): {completed.stderr.strip()}"
        )
    return completed.stdout


def git_state(repo_dir: Path) -> GitState:
    """Return the commit and dirty flag of the git working tree at ``repo_dir``.

    Raises:
        ProvenanceError: if ``repo_dir`` is not a git repository or git is absent.
    """
    if not (repo_dir / ".git").exists():
        raise ProvenanceError(f"not a git repository: {repo_dir}")
    commit = _run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"]).strip()
    status = _run(["git", "-C", str(repo_dir), "status", "--porcelain"]).strip()
    return GitState(commit=commit, dirty=bool(status))


def load_pins(repo_root: Path) -> dict[str, ThirdPartyPin]:
    """Load third_party_pins.json, the declared external dependencies."""
    pins_path = repo_root / "third_party_pins.json"
    if not pins_path.is_file():
        raise ProvenanceError(f"missing pins file: {pins_path}")
    raw = json.loads(pins_path.read_text(encoding="utf-8"))
    pins: dict[str, ThirdPartyPin] = {}
    for name, spec in raw.items():
        missing = [k for k in ("url", "commit", "mode", "path") if k not in spec]
        if missing:
            raise ProvenanceError(f"pin '{name}' is missing key(s) {missing}")
        if spec["mode"] not in ("clone", "vendored"):
            raise ProvenanceError(
                f"pin '{name}' has unknown mode {spec['mode']!r}"
            )
        pins[name] = ThirdPartyPin(name=name, **spec)
    return pins


def resolve_third_party(
    repo_root: Path, pins: Mapping[str, ThirdPartyPin], required: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Record each pin's declared commit and, for clones, the checked-out commit.

    Args:
        repo_root: Project root.
        pins: Declared pins.
        required: Names that must be present and match their pin. A run that
            uses a dependency must record it; anything else is reported as
            absent rather than silently assumed.

    Raises:
        ProvenanceError: if a required dependency is missing or at the wrong commit.
    """
    required = set(required)
    unknown = required - set(pins)
    if unknown:
        raise ProvenanceError(f"required dependencies not in pins file: {sorted(unknown)}")

    resolved: dict[str, dict[str, Any]] = {}
    for name, pin in pins.items():
        entry: dict[str, Any] = pin.as_dict()
        target = repo_root / pin.path
        if pin.mode == "clone":
            if (target / ".git").exists():
                actual = git_state(target)
                entry["checked_out_commit"] = actual.commit
                entry["dirty"] = actual.dirty
                entry["present"] = True
                if actual.commit != pin.commit and name in required:
                    raise ProvenanceError(
                        f"{name} is checked out at {actual.commit} but pinned to "
                        f"{pin.commit}; run scripts/setup_third_party.sh"
                    )
            else:
                entry["present"] = False
                if name in required:
                    raise ProvenanceError(
                        f"required dependency {name} is not cloned at {target}; "
                        "run scripts/setup_third_party.sh"
                    )
        else:  # vendored
            entry["present"] = target.exists()
            if name in required and not entry["present"]:
                raise ProvenanceError(
                    f"required vendored dependency {name} is missing at {target}"
                )
        resolved[name] = entry
    return resolved


def package_versions(packages: Iterable[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Installed version of each tracked package, or 'not installed'."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def torch_build() -> dict[str, Any]:
    """Torch's full build string and CUDA details.

    Neither ``importlib.metadata.version`` nor ``pip freeze`` preserves the local
    version suffix, so both report ``2.1.2`` for the CUDA and the CPU wheel
    alike. ``torch.__version__`` keeps it (``2.1.2+cu121``), and the difference
    changes results on GPU, so it is recorded explicitly.
    """
    try:
        import torch
    except ImportError:
        return {"installed": False}
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


def pip_freeze() -> list[str]:
    """The full resolved environment, one requirement per line."""
    out = _run([sys.executable, "-m", "pip", "freeze", "--all"])
    return [line for line in out.splitlines() if line.strip()]


def collect(
    repo_root: Path, required_third_party: Iterable[str] = ()
) -> Provenance:
    """Gather full provenance for a run.

    Args:
        repo_root: Project root (the git repository).
        required_third_party: Dependencies this run actually uses; each must be
            present and at its pinned commit.
    """
    pins = load_pins(repo_root)
    return Provenance(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        repo=git_state(repo_root),
        third_party=resolve_third_party(repo_root, pins, required_third_party),
        package_versions=package_versions(),
        torch_build=torch_build(),
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        pip_freeze=pip_freeze(),
    )


def write_run_metadata(
    run_dir: Path,
    *,
    provenance: Provenance,
    config: Mapping[str, Any] | None = None,
    seeds: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write provenance (and optionally config, seeds, metrics) into ``run_dir``.

    Returns:
        The path of the provenance file.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    freeze = provenance.pip_freeze
    (run_dir / "pip_freeze.txt").write_text(
        "\n".join(freeze) + "\n", encoding="utf-8", newline="\n"
    )

    payload = provenance.as_dict()
    payload.pop("pip_freeze")  # written separately, above
    payload["pip_freeze_file"] = "pip_freeze.txt"
    if seeds is not None:
        payload["seeds"] = dict(seeds)
    if extra is not None:
        payload["extra"] = dict(extra)

    provenance_path = run_dir / "provenance.json"
    _write_json(provenance_path, payload)

    if config is not None:
        _write_json(run_dir / "config.json", dict(config))
    if metrics is not None:
        _write_json(run_dir / "metrics.json", dict(metrics))
    return provenance_path


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
