"""Issue log (I5): one SQLite table of issues, each with a clip and a screenshot (decision D8).

A row is written only when its clip and screenshot exist and are non-empty. Rule and judge
issues are unique per (dataset, episode_index, type, source), enforced by a partial unique
index, so drafting the same scan twice adds nothing. Relative media paths are relative to the
database's folder, so the database and `media/` can move together.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePath

import pandas as pd

from demo_qc.clips import clip_window, write_clip, write_screenshot
from demo_qc.load import VideoSource, resolve_camera
from demo_qc.schema import ISSUE_COLUMNS, ISSUE_SOURCES, ISSUE_STATUSES, Draft, read_runs, read_scan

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


# Drafts from a scan CSV (I3) and judge runs (I4).

# Scan columns that score each check; ZP's check names. An unknown check gets severity None.
CHECK_COLUMNS = {
    "idle": ("idle_share",), "jerk": ("jerk",), "regrasp": ("regrasps",), "length": ("length_z",),
    "camera": ("camera_frozen", "camera_dark"), "tracking": ("tracking_err",), "limits": ("joint_limit_share",),
}  # fmt: skip


def drafts_from_scan(
    scan: pd.DataFrame,
    runs: pd.DataFrame | None = None,
    setup: str | None = None,
    model: str | None = None,
    prompts_sha: str | None = None,
) -> list[Draft]:
    """One rule draft per flagged check, one judge draft per judge failure.

    A rule draft points at its check's own worst moment (`t_<check>`) when the scan has one,
    else at the episode's `worst_t_sec`, else at the episode's end. A judge failure points at the
    end. Judge verdicts come from `runs` for one `setup`, one `model` and one `prompts_sha` (each required
    when the runs hold several: the newest prompt version is not always the frozen one, D14),
    taking the last run per episode in time and then file order, so a retry wins (I4).
    Without `runs` they come from the scan's judge columns. A judge non-answer is not an issue:
    it says nothing about the demo.
    """
    drafts = []
    for row in scan.to_dict("records"):
        end = float(row["length_s"])
        worst = row["worst_t_sec"]
        t = float(worst) if pd.notna(worst) else end
        for check in filter(None, str(row["flags"] or "").split(";")):
            cols = CHECK_COLUMNS.get(check, ())
            values = {c: row[c] for c in cols if pd.notna(row[c])}
            severity = max(values.values()) if values else None
            shown = ", ".join(f"{c}={v:g}" for c, v in values.items())
            own = row.get(f"t_{check}")  # per-check worst moment, after column 22 (#45); NaN if none
            t_check = float(own) if own is not None and pd.notna(own) else t
            drafts.append(Draft(row["dataset"], int(row["episode_index"]), t_check, check, severity, "rule",
                                f"{check} flagged" + (f": {shown}" if shown else "")))  # fmt: skip
    for row in _judge_failures(scan, runs, setup, model, prompts_sha):
        who = row["setup"] + (f", {row['model']}" if row.get("model") else "")
        drafts.append(Draft(row["dataset"], int(row["episode_index"]), row["length_s"], "judge_failure",
                            row["confidence"], "judge", f"Judge ({who}): {row['reason']}"))  # fmt: skip
    return drafts


def _judge_failures(
    scan: pd.DataFrame, runs: pd.DataFrame | None, setup: str | None, model: str | None, prompts_sha: str | None
) -> list[dict]:
    lengths = scan[["dataset", "episode_index", "length_s"]]
    if runs is None:
        j = scan.rename(columns={"judge_setup": "setup", "judge_verdict": "verdict", "judge_reason": "reason"})
        j = j.assign(confidence=None)
    else:
        j = _only(runs, "setup", setup)
        j = _only(_only(j, "model", model), "prompts_sha", prompts_sha).sort_values("created_at", kind="stable")
        j = j.drop_duplicates(["dataset", "episode_index"], keep="last").merge(lengths, on=["dataset", "episode_index"])
    j = j[j["verdict"] == "failure"]
    return [{**r, "confidence": r["confidence"] if pd.notna(r["confidence"]) else None} for r in j.to_dict("records")]


def _only(runs: pd.DataFrame, column: str, value: str | None) -> pd.DataFrame:
    """The runs whose `column` is `value`; with no value, the runs must hold just one."""
    if value is None:
        values = sorted(runs[column].dropna().unique())
        if len(values) > 1:
            raise ValueError(f"runs hold several judge {column}s {values}; choose one with {column}=")
        return runs
    return runs[runs[column] == value]


def materialize(
    log: IssueLog,
    drafts: Iterable[Draft],
    video: VideoSource,
    camera: str,
    media_dir: str | Path,
    durations: Mapping[int, float],
) -> list[int]:
    """Write each new draft's clip and screenshot, then its row; the ids of the new issues.

    Rule and judge drafts already in the log are skipped before any encoding. Media go to
    `<media_dir>/<dataset slug>/ep<episode>_<type>_<source>.mp4` and `.jpg`.
    """
    logged = {(r["dataset"], r["episode_index"], r["type"], r["source"]) for r in log.list() if r["source"] != "human"}
    ids = []
    for d in drafts:
        if (d.dataset, d.episode_index, d.type, d.source) in logged:
            continue
        base = Path(media_dir) / d.dataset.replace("/", "__") / f"ep{d.episode_index:06d}_{d.type}_{d.source}"
        duration = float(durations[d.episode_index])
        clip = write_clip(video, d.episode_index, camera, *clip_window(d.t_sec, duration), base.with_suffix(".mp4"))
        shot = write_screenshot(video, d.episode_index, camera, min(d.t_sec, duration), base.with_suffix(".jpg"))
        issue_id = log.add(d, *(os.path.relpath(m, log.path.parent) for m in (clip, shot)))
        if issue_id is not None:
            ids.append(issue_id)
            logged.add((d.dataset, d.episode_index, d.type, d.source))
    return ids


# CLI (I8): demo-qc issues draft | list | start | resolve | check.


def register(subparsers) -> None:
    p = subparsers.add_parser("issues", help="Draft, list and resolve issues with clips")
    sub = p.add_subparsers(dest="issues_command", metavar="<action>", required=True)
    db = argparse.ArgumentParser(add_help=False)
    db.add_argument("--db", default="issues.db", help="issue database (default: issues.db)")

    dr = sub.add_parser("draft", parents=[db], help="Turn a scan CSV (and judge runs) into issues with clips")
    dr.add_argument("scan", help="scan CSV from demo-qc scan")
    dr.add_argument("--runs", help="judge runs.jsonl; default: the scan's judge columns")
    dr.add_argument("--setup", help="judge setup to use from --runs (needed when it holds several)")
    dr.add_argument("--model", help="judge model to use from --runs (needed when it holds several)")
    dr.add_argument("--prompts-sha", help="judge prompt version to use from --runs (needed when it holds several)")
    dr.add_argument("--media", default="media", help="folder for clips and screenshots (default: media)")
    dr.add_argument("--camera", help="camera key or suffix (default: a third-person view)")
    dr.add_argument("--revision", help="dataset revision (commit, tag or branch) the scan used")
    dr.add_argument("--root", help="local dataset folder")
    dr.set_defaults(func=lambda a: _guard(lambda: _draft(a)))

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


def _draft(a: argparse.Namespace) -> None:
    scan = read_scan(a.scan)
    datasets = scan["dataset"].unique()
    if len(datasets) != 1:
        raise ValueError(f"a scan CSV for issues must hold one dataset, got {sorted(datasets)}")
    drafts = drafts_from_scan(scan, read_runs(a.runs) if a.runs else None, a.setup, a.model, a.prompts_sha)
    video, cameras = _open_video(datasets[0], a.revision, a.root)
    durations = dict(zip(scan["episode_index"], scan["length_s"], strict=True))
    ids = materialize(IssueLog(a.db), drafts, video, resolve_camera(a.camera, cameras), a.media, durations)
    print(f"{len(ids)} new issues ({len(drafts)} drafts) in {a.db}")


def _open_video(repo_id: str, revision: str | None, root: str | None) -> tuple[VideoSource, list[str]]:
    from demo_qc.load import open_video_source  # needs the [lerobot] extra

    video, _, _, cameras = open_video_source(repo_id, revision, root)
    return video, cameras


def _guard(action) -> int:
    try:
        action()
    except (KeyError, ValueError, MediaMissing) as e:
        print(f"demo-qc issues: {e.args[0]}", file=sys.stderr)
        return 2
    return 0
