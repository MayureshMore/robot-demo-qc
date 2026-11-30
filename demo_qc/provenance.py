"""Where a result came from: tool commit and a hash of the config that produced it."""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def tool_commit() -> str:
    """Short git SHA of the tool, '+dirty' if there are uncommitted changes, 'uncommitted' if none."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=5)
        if sha.returncode != 0:
            return "uncommitted"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return sha.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def config_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def stamp_lines(config: dict | None = None) -> list[str]:
    """Provenance lines for the top of a Markdown results file."""
    lines = [f"tool_commit: `{tool_commit()}`"]
    if config is not None:
        lines.append(f"config_sha: `{config_hash(config)}`")
    return lines
