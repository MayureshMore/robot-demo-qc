"""Issue log in SQLite: one ticket per flagged episode or judge failure, each with a clip.

Integrity rule: a row is only inserted after its clip and screenshot exist on disk (both are
written to a temporary name and renamed into place first). `IssueLog.missing_media()` lists any
issue whose files have since gone missing.
"""

from __future__ import annotations

import datetime as _dt
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .clips import clip_window, media_ok, write_clip, write_screenshot

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset         TEXT    NOT NULL,
    episode_index   INTEGER NOT NULL,
    t_sec           REAL    NOT NULL,
    type            TEXT    NOT NULL,
    severity        REAL,
    source          TEXT    NOT NULL CHECK (source IN ('rule', 'judge', 'human')),
    description     TEXT,
    clip_path       TEXT    NOT NULL,
    screenshot_path TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'resolved')),
    created_at      TEXT    NOT NULL,
    resolved_at     TEXT,
    resolution_note TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS issues_dedupe ON issues (dataset, episode_index, type, source)
    WHERE source != 'human';
CREATE INDEX IF NOT EXISTS issues_status ON issues (status);
"""

STATUSES = ("open", "in_progress", "resolved")


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


class MediaMissing(RuntimeError):
    pass


@dataclass
class Draft:
    dataset: str
    episode_index: int
    t_sec: float
    type: str
    severity: float | None
    source: str
    description: str


class IssueLog:
    def __init__(self, path: str | Path = "issues.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # -- writes ------------------------------------------------------------------------
    def add(self, draft: Draft, clip_path: str | Path, screenshot_path: str | Path) -> int:
        """Insert an issue. Refuses unless both media files exist and are non-empty."""
        for p in (clip_path, screenshot_path):
            if not media_ok(p):
                raise MediaMissing(f"Not writing issue: media file missing or empty: {p}")
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO issues (dataset, episode_index, t_sec, type, severity, source, description, clip_path, "
                "screenshot_path, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                (draft.dataset, int(draft.episode_index), float(draft.t_sec), draft.type,
                 None if draft.severity is None or not math.isfinite(draft.severity) else float(draft.severity),
                 draft.source, draft.description, str(clip_path), str(screenshot_path), now()),
            )
            return int(cur.lastrowid)

    def set_status(self, issue_id: int, status: str, note: str | None = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        resolved_at = now() if status == "resolved" else None
        with self.conn:
            cur = self.conn.execute(
                "UPDATE issues SET status = ?, resolved_at = ?, resolution_note = COALESCE(?, resolution_note) WHERE id = ?",
                (status, resolved_at, note, int(issue_id)),
            )
        if cur.rowcount == 0:
            raise KeyError(f"No issue with id {issue_id}")

    def resolve(self, issue_id: int, note: str) -> None:
        self.set_status(issue_id, "resolved", note)

    # -- reads -------------------------------------------------------------------------
    def exists(self, dataset: str, episode_index: int, type_: str, source: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM issues WHERE dataset = ? AND episode_index = ? AND type = ? AND source = ?",
            (dataset, int(episode_index), type_, source)).fetchone()
        return row is not None

    def list(self, status: str | None = None, dataset: str | None = None, since: str | None = None) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM issues WHERE 1=1", []
        if status:
            q += " AND status = ?"
            args.append(status)
        if dataset:
            q += " AND dataset = ?"
            args.append(dataset)
        if since:
            q += " AND created_at >= ?"
            args.append(since)
        q += " ORDER BY COALESCE(severity, 0) DESC, id"
        return list(self.conn.execute(q, args))

    def get(self, issue_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM issues WHERE id = ?", (int(issue_id),)).fetchone()

    def missing_media(self) -> list[sqlite3.Row]:
        return [r for r in self.conn.execute("SELECT * FROM issues ORDER BY id")
                if not (media_ok(r["clip_path"]) and media_ok(r["screenshot_path"]))]


# ---------------------------------------------------------------------------------------
# Drafting from a scan
# ---------------------------------------------------------------------------------------


def drafts_from_scan(scan, dataset: str | None = None) -> list[Draft]:
    """One rule draft per flagged episode, one judge draft per judge failure in the scan CSV."""
    import numpy as np

    from .checks import CHECKS
    from .report import reasons

    drafts: list[Draft] = []
    for _, r in scan.iterrows():
        ds = dataset or r.get("dataset") or ""
        flags = [f for f in str(r.get("flags", "")).split(";") if f]
        length_s = float(r["length_s"])
        if flags:
            sev = {f: float(r.get(f"{f}_severity", np.nan)) for f in flags if f in CHECKS}
            main = max(sev, key=lambda k: sev[k] if np.isfinite(sev[k]) else 1e9) if sev else flags[0]
            t = float(r.get("worst_t_sec", np.nan))
            if not np.isfinite(t):
                t = length_s
            drafts.append(Draft(ds, int(r["episode_index"]), t, main,
                                sev.get(main), "rule", "; ".join(reasons(r)) or f"flags: {', '.join(flags)}"))
        if str(r.get("judge_verdict", "")).lower() == "failure":
            drafts.append(Draft(ds, int(r["episode_index"]), length_s, "judge_failure", None, "judge",
                                f"[{r.get('judge_setup', '')}] {r.get('judge_reason', '')}".strip()))
    return drafts


def materialize(log: IssueLog, drafts: Iterable[Draft], video, durations: dict[int, float], fps: float,
                camera: str, media_dir: str | Path, before: float = 5.0, after: float = 5.0,
                progress: Callable[[str], None] | None = None) -> dict:
    """Cut clip + screenshot for each new draft, then insert it. Existing issues are skipped."""
    media_dir = Path(media_dir)
    summary = {"created": 0, "skipped_existing": 0, "failed": 0, "errors": []}
    for d in drafts:
        if d.source != "human" and log.exists(d.dataset, d.episode_index, d.type, d.source):
            summary["skipped_existing"] += 1
            continue
        duration = durations[d.episode_index]
        start, end = clip_window(d.t_sec, duration, before, after)
        stem = f"{slug(d.dataset)}_ep{d.episode_index:05d}_{slug(d.type)}_{d.t_sec:07.2f}s"
        clip = media_dir / slug(d.dataset) / f"{stem}.mp4"
        shot = media_dir / slug(d.dataset) / f"{stem}.jpg"
        try:
            write_clip(video, d.episode_index, camera, start, end, clip, fps)
            write_screenshot(video, d.episode_index, camera, min(max(d.t_sec, 0.0), duration), shot)
            log.add(d, clip, shot)
            summary["created"] += 1
            if progress:
                progress(f"#{d.episode_index} {d.type}: {clip}")
        except Exception as exc:  # no media -> no issue
            summary["failed"] += 1
            summary["errors"].append(f"episode {d.episode_index} {d.type}: {exc}")
    return summary
