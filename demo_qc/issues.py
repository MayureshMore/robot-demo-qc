"""Issue log (I5): one SQLite table of issues, each with a clip and a screenshot (decision D8).

A row is written only when its clip and screenshot exist and are non-empty. Rule and judge
issues are unique per (dataset, episode_index, type, source), enforced by a partial unique
index, so drafting the same scan twice adds nothing. Relative media paths are relative to the
database's folder, so the database and `media/` can move together.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePath

from demo_qc.schema import ISSUE_COLUMNS, ISSUE_SOURCES, ISSUE_STATUSES, Draft

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    episode_index INTEGER NOT NULL,
    t_sec REAL NOT NULL,
    type TEXT NOT NULL,
    severity REAL,
    source TEXT NOT NULL CHECK (source IN {ISSUE_SOURCES}),
    description TEXT NOT NULL,
    clip_path TEXT NOT NULL,
    screenshot_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN {ISSUE_STATUSES}),
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolution_note TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_issue_per_check
    ON issues (dataset, episode_index, type, source) WHERE source != 'human';
"""


class MediaMissing(RuntimeError):
    """An issue's clip or screenshot is missing or empty."""


def _posix(path: str | PurePath) -> str:
    return (path if isinstance(path, PurePath) else Path(path)).as_posix()


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class IssueLog:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def _run(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with closing(self._db()) as db, db:  # inner `db`: commit on success, roll back on error
            return db.execute(sql, params)

    def media_ok(self, path: str | Path) -> bool:
        p = self.path.parent / path  # an absolute `path` wins over the folder
        return p.is_file() and p.stat().st_size > 0

    def add(self, draft: Draft, clip_path: str | Path, screenshot_path: str | Path) -> int | None:
        """Insert an open issue; its id, or None when this rule/judge issue is already logged."""
        for what, p in (("clip", clip_path), ("screenshot", screenshot_path)):
            if not self.media_ok(p):
                raise MediaMissing(f"{what} missing or empty: {p}")
        # Skip only a duplicate under the partial unique index; NOT NULL and CHECK failures still raise.
        # Paths are stored with "/" so a database made on Windows works on Mac and Linux, and back.
        cur = self._run(
            "INSERT INTO issues (dataset, episode_index, t_sec, type, severity, source, description,"
            " clip_path, screenshot_path, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (dataset, episode_index, type, source) WHERE source != 'human' DO NOTHING",
            (draft.dataset, draft.episode_index, draft.t_sec, draft.type, draft.severity, draft.source,
             draft.description, _posix(clip_path), _posix(screenshot_path), now()),
        )  # fmt: skip
        return cur.lastrowid if cur.rowcount else None

    def list(self, status: str | None = None) -> list[dict]:
        sql, params = f"SELECT {', '.join(ISSUE_COLUMNS)} FROM issues", ()
        if status is not None:
            if status not in ISSUE_STATUSES:
                raise ValueError(f"status must be one of {ISSUE_STATUSES}, got {status!r}")
            sql, params = sql + " WHERE status = ?", (status,)
        with closing(self._db()) as db:
            return [dict(r) for r in db.execute(sql + " ORDER BY id", params)]

    def check(self) -> list[dict]:
        """Issues whose clip or screenshot is missing or empty."""
        return [r for r in self.list() if not (self.media_ok(r["clip_path"]) and self.media_ok(r["screenshot_path"]))]

    def start(self, issue_id: int) -> None:
        self._move(issue_id, "status = 'in_progress'", ())

    def resolve(self, issue_id: int, note: str) -> None:
        self._move(issue_id, "status = 'resolved', resolved_at = ?, resolution_note = ?", (now(), note))

    def _move(self, issue_id: int, assignments: str, params: tuple) -> None:
        """Apply `assignments` to an issue that is not resolved yet."""
        with closing(self._db()) as db, db:
            sql = f"UPDATE issues SET {assignments} WHERE id = ? AND status != 'resolved'"
            if db.execute(sql, (*params, issue_id)).rowcount:
                return
            if db.execute("SELECT 1 FROM issues WHERE id = ?", (issue_id,)).fetchone() is None:
                raise KeyError(f"no issue {issue_id}")
            raise ValueError(f"issue {issue_id} is already resolved")


# CLI (I8): demo-qc issues list | start | resolve | check. `draft` arrives with #18.


def register(subparsers) -> None:
    p = subparsers.add_parser("issues", help="Draft, list and resolve issues with clips")
    sub = p.add_subparsers(dest="issues_command", metavar="<action>", required=True)
    db = argparse.ArgumentParser(add_help=False)
    db.add_argument("--db", default="issues.db", help="issue database (default: issues.db)")

    ls = sub.add_parser("list", parents=[db], help="List issues, one per line, tab-separated")
    ls.add_argument("--status", choices=ISSUE_STATUSES)
    ls.set_defaults(func=lambda a: _print(IssueLog(a.db).list(a.status)) or 0)

    st = sub.add_parser("start", parents=[db], help="Mark an issue in progress")
    st.add_argument("id", type=int)
    st.set_defaults(func=lambda a: _guard(lambda: IssueLog(a.db).start(a.id)))

    rs = sub.add_parser("resolve", parents=[db], help="Resolve an issue with a note")
    rs.add_argument("id", type=int)
    rs.add_argument("--note", required=True)
    rs.set_defaults(func=lambda a: _guard(lambda: IssueLog(a.db).resolve(a.id, a.note)))

    ck = sub.add_parser("check", parents=[db], help="List issues whose clip or screenshot is missing; exit 1 if any")
    ck.set_defaults(func=lambda a: _print(bad := IssueLog(a.db).check()) or int(bool(bad)))


_SHOWN = ("id", "status", "dataset", "episode_index", "t_sec", "type", "source", "description")


def _print(rows: list[dict]) -> None:
    for r in rows:
        print("\t".join(str(r[c]) for c in _SHOWN))


def _guard(action) -> int:
    try:
        action()
    except (KeyError, ValueError) as e:
        print(f"demo-qc issues: {e.args[0]}", file=sys.stderr)
        return 2
    return 0
