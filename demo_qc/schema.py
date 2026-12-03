"""Data contracts shared by the three workstreams (docs/plan.md, section 2).

Everything one workstream writes and another reads is defined here, once: the scan CSV (I3),
judge runs (I4), own-label files (I7), and the CheckResult (I2) and Draft (I5) types.
A change to this file needs a review from every owner who uses it.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CHECK_NAMES = ("idle", "jerk", "regrasp", "length", "camera", "tracking", "limits")
# Scan CSV columns each check fills. The first is `CheckResult.column` (its score); a second one
# comes from `CheckResult.details` under the same name (agreed on #26).
CHECK_COLUMNS = {
    "idle": ("idle_share", "idle_max_pause_s"),
    "jerk": ("jerk",),
    "regrasp": ("regrasps",),
    "length": ("length_z",),
    "camera": ("camera_frozen", "camera_dark"),
    "tracking": ("tracking_err",),
    "limits": ("joint_limit_share",),
}
# Each check's worst moment (episode-relative seconds, NaN if none), appended by the scan after
# the contract columns; the issue drafts cut one clip per flagged check from these.
CHECK_TIME_COLUMNS = tuple(f"t_{name}" for name in CHECK_NAMES)
# Each check's severity, score / threshold (1 = at the threshold, NaN if the check didn't run),
# appended after the time columns, so issues from different checks rank on one scale (#42).
CHECK_SEVERITY_COLUMNS = tuple(f"sev_{name}" for name in CHECK_NAMES)
OPERATOR_LABELS = ("successful", "failure", "suboptimal")
JUDGE_SETUPS = ("last", "key3", "even8", "skeptic")
JUDGE_VERDICTS = ("success", "failure")
SPLITS = ("tune", "test")
ISSUE_SOURCES = ("rule", "judge", "human")
ISSUE_STATUSES = ("open", "in_progress", "resolved")


class SchemaError(ValueError):
    """A table or file does not follow its contract."""


def _text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str)


def _allowed(values, allowed, what: str) -> None:
    bad = sorted(set(values) - set(allowed))
    if bad:
        raise SchemaError(f"{what}: unexpected values {bad[:5]}; allowed: {list(allowed)}")


def _atomic_write(path: str | Path, write) -> Path:
    """Write via `<name>.partial` and rename, so a crash never leaves a half file under `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    write(tmp)
    os.replace(tmp, path)
    return path


# I3 · scan CSV: one row per episode. Fixed order; new columns only after the last one.

SCAN_COLUMNS = (
    "dataset", "episode_index", "task", "source", "length_s",
    "idle_share", "idle_max_pause_s", "jerk", "regrasps", "length_z", "camera_frozen", "camera_dark",
    "tracking_err", "joint_limit_share", "flags", "worst_t_sec",
    "judge_setup", "judge_verdict", "judge_reason", "label", "scanned_at", "tool_commit",
)  # fmt: skip
SCAN_TEXT_COLUMNS = (
    "dataset", "task", "source", "flags", "judge_setup", "judge_verdict", "judge_reason", "label",
    "scanned_at", "tool_commit",
)  # fmt: skip
SCAN_NUMBER_COLUMNS = tuple(c for c in SCAN_COLUMNS if c not in SCAN_TEXT_COLUMNS)


def validate_scan(df: pd.DataFrame) -> None:
    """Raise SchemaError unless `df` follows the scan CSV contract."""
    cols = list(df.columns)
    missing = [c for c in SCAN_COLUMNS if c not in cols]
    if missing:
        raise SchemaError(f"scan CSV is missing columns: {missing}")
    for i, name in enumerate(SCAN_COLUMNS):
        if cols[i] != name:
            raise SchemaError(
                f"scan CSV column {i + 1} must be {name!r}, found {cols[i]!r}; "
                f"new columns go after {SCAN_COLUMNS[-1]!r}"
            )
    for c in SCAN_NUMBER_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise SchemaError(f"scan CSV column {c!r} must be numeric")
    idx = df["episode_index"]
    if idx.isna().any() or (idx < 0).any() or not (idx == idx.round()).all():
        raise SchemaError("episode_index must be a non-negative integer in every row")
    if df.duplicated(["dataset", "episode_index"]).any():
        raise SchemaError("scan CSV has the same (dataset, episode_index) more than once")

    source = _text(df["source"])
    bad = source[~((source == "human") | source.str.fullmatch(r"policy:\S+"))]
    if len(bad):
        raise SchemaError(f"source must be 'human' or 'policy:<name>', found {sorted(set(bad))[:5]}")
    for flags in _text(df["flags"]):
        names = flags.split(";") if flags else []
        _allowed(names, CHECK_NAMES, "flags")
        if names != sorted(set(names), key=CHECK_NAMES.index):
            raise SchemaError(f"flags must be unique and in check order {CHECK_NAMES}, found {flags!r}")
    _allowed(_text(df["label"]), ("", *OPERATOR_LABELS), "label")
    _allowed(_text(df["judge_setup"]), ("", *JUDGE_SETUPS), "judge_setup")
    _allowed(_text(df["judge_verdict"]), ("", *JUDGE_VERDICTS), "judge_verdict")
    if ((_text(df["judge_verdict"]) != "") & (_text(df["judge_setup"]) == "")).any():
        raise SchemaError("a row has judge_verdict but no judge_setup")


def read_scan(path: str | Path) -> pd.DataFrame:
    """Read and validate a scan CSV. Empty text cells stay '', empty number cells become NaN."""
    df = pd.read_csv(
        path,
        dtype={c: str for c in SCAN_TEXT_COLUMNS},
        keep_default_na=False,
        na_values={c: [""] for c in SCAN_NUMBER_COLUMNS},
    )
    validate_scan(df)
    df["episode_index"] = df["episode_index"].astype(int)
    return df


def write_scan(df: pd.DataFrame, path: str | Path) -> Path:
    """Validate, then write atomically."""
    validate_scan(df)
    return _atomic_write(path, lambda tmp: df.to_csv(tmp, index=False))


# I4 · judge runs: JSONL, one object per (episode, setup, model), append-only.

JUDGE_RUN_FIELDS = (
    "dataset", "revision", "episode_index", "setup", "backend", "model", "verdict", "confidence",
    "reason", "n_calls", "n_images", "input_tokens", "output_tokens", "cost_usd", "latency_s",
    "error", "split", "prompts_sha", "tool_commit", "created_at",
)  # fmt: skip


def validate_run(rec: dict) -> None:
    """Raise SchemaError unless `rec` is a valid judge run. verdict None means no answer (D6)."""
    missing = [f for f in JUDGE_RUN_FIELDS if f not in rec]
    if missing:
        raise SchemaError(f"judge run is missing fields: {missing}")
    if not isinstance(rec["episode_index"], int) or rec["episode_index"] < 0:
        raise SchemaError("episode_index must be a non-negative integer")
    _allowed([rec["setup"]], JUDGE_SETUPS, "setup")
    _allowed([rec["verdict"]], (None, *JUDGE_VERDICTS), "verdict")
    _allowed([rec["split"]], SPLITS, "split")


def read_runs(path: str | Path) -> pd.DataFrame:
    """Read and validate a judge-runs JSONL file. Contract fields come first, extras after."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                validate_run(rec)
            except (json.JSONDecodeError, SchemaError) as e:
                raise SchemaError(f"{path}, line {n}: {e}") from None
            rows.append(rec)
    df = pd.DataFrame(rows, columns=None if rows else list(JUDGE_RUN_FIELDS))
    return df[list(JUDGE_RUN_FIELDS) + [c for c in df.columns if c not in JUDGE_RUN_FIELDS]]


# I7 · own labels: labels/own_50_<initials>.csv. An empty own_label means not labeled yet.

OWN_LABEL_COLUMNS = ("episode_index", "own_label", "own_reason", "labeler", "labeled_at")


def read_own_labels(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(df.columns[: len(OWN_LABEL_COLUMNS)]) != OWN_LABEL_COLUMNS:
        raise SchemaError(f"own-label file must start with columns {list(OWN_LABEL_COLUMNS)}")
    _allowed(df["own_label"], ("", *OPERATOR_LABELS), "own_label")
    df["episode_index"] = df["episode_index"].astype(int)
    return df


# I2 · what one rule check says about one episode (computed in checks.py, owner ZP).


@dataclass
class CheckResult:
    name: str  # one of CHECK_NAMES
    column: str  # scan CSV column that holds `score`
    score: float
    flagged: bool
    t_sec: float = math.nan  # worst moment, episode-relative seconds; NaN if there is none
    details: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _allowed([self.name], CHECK_NAMES, "CheckResult.name")
        _allowed([self.column], SCAN_NUMBER_COLUMNS, "CheckResult.column")
        if self.column != CHECK_COLUMNS[self.name][0]:
            raise SchemaError(f"CheckResult {self.name!r} writes {CHECK_COLUMNS[self.name][0]!r}, not {self.column!r}")


# I5 · an issue before its clip and screenshot exist (used in issues.py, owner SP).

ISSUE_COLUMNS = (
    "id", "dataset", "episode_index", "t_sec", "type", "severity", "source", "description",
    "clip_path", "screenshot_path", "status", "created_at", "resolved_at", "resolution_note",
)  # fmt: skip


@dataclass
class Draft:
    dataset: str
    episode_index: int
    t_sec: float  # episode-relative seconds: the check's worst moment, or the last frame
    type: str  # a check name for rule issues, "judge_failure" for judge issues
    severity: float | None
    source: str  # one of ISSUE_SOURCES
    description: str

    def __post_init__(self) -> None:
        _allowed([self.source], ISSUE_SOURCES, "Draft.source")
        if not (math.isfinite(self.t_sec) and self.t_sec >= 0):
            raise SchemaError(f"Draft.t_sec must be a time in the episode, got {self.t_sec}")
