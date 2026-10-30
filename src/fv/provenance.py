"""Record what a run was built from: dataset hash, git state, environment."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_labels(label_dir: Path) -> str:
    """Hash of every label file (name + content), so a re-split or re-conversion is visible
    even when dataset.yaml itself is unchanged."""
    h = hashlib.sha256()
    for p in sorted(Path(label_dir).rglob("*.txt")):
        h.update(str(p.relative_to(label_dir)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def git_state(repo: Path) -> dict:
    try:
        commit = _git(repo, "rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}
    diff = _git(repo, "diff", "HEAD")
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard")
    state = {"commit": commit, "dirty": bool(diff or untracked)}
    if diff:
        state["diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
    if untracked:
        state["untracked"] = untracked.splitlines()
    return state


def environment() -> dict:
    env = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["capability"] = list(torch.cuda.get_device_capability(0))
    except ImportError:
        pass
    try:
        import ultralytics

        env["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return env
