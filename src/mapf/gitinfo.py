"""Git provenance for experiment runs.

Every run records the commit it was produced from.  There is no fallback for a
missing repository: a number that cannot be traced back to a commit has no place
in a paper, so the run fails instead.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    """Raised when git provenance cannot be established."""


@dataclass(frozen=True)
class GitInfo:
    """Provenance of the working tree a run was launched from."""

    commit: str
    dirty: bool

    def as_dict(self) -> dict[str, object]:
        return {"commit": self.commit, "dirty": self.dirty}


def _git(repo_root: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:  # git not installed
        raise GitError("git executable not found; cannot record run provenance") from exc

    if completed.returncode != 0:
        raise GitError(
            f"git {' '.join(args)} failed in {repo_root}: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def collect_git_info(repo_root: Path) -> GitInfo:
    """Return the current commit hash and whether the working tree is dirty.

    Raises:
        GitError: if ``repo_root`` is not a git repository, has no commits, or
            git is unavailable.
    """
    commit = _git(repo_root, "rev-parse", "HEAD")
    status = _git(repo_root, "status", "--porcelain")
    return GitInfo(commit=commit, dirty=bool(status))
