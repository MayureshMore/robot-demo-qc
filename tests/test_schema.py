import json
import math
from pathlib import Path

import pandas as pd
import pytest

from demo_qc.schema import (
    CHECK_COLUMNS,
    CHECK_NAMES,
    CHECK_SEVERITY_COLUMNS,
    CHECK_TIME_COLUMNS,
    JUDGE_RUN_FIELDS,
    SCAN_COLUMNS,
    SCAN_NUMBER_COLUMNS,
    CheckResult,
    Draft,
    SchemaError,
    read_own_labels,
    read_runs,
    read_scan,
    validate_scan,
    write_scan,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def scan() -> pd.DataFrame:
    return read_scan(FIXTURES / "scan.csv")


def test_fixture_scan_follows_the_contract(scan):
    assert tuple(scan.columns[: len(SCAN_COLUMNS)]) == SCAN_COLUMNS
    assert scan["episode_index"].dtype.kind == "i"
    assert scan.loc[0, "flags"] == "" and math.isnan(scan.loc[0, "worst_t_sec"])
    assert math.isnan(scan.loc[3, "camera_frozen"])  # camera not scanned stays empty, not 0


def test_missing_column_fails(scan):
    with pytest.raises(SchemaError, match="missing columns"):
        validate_scan(scan.drop(columns=["jerk"]))


def test_moved_column_fails(scan):
    cols = list(scan.columns)
    cols[5], cols[6] = cols[6], cols[5]
    with pytest.raises(SchemaError, match="column 6 must be 'idle_share'"):
        validate_scan(scan[cols])


def test_new_column_only_after_the_last_contract_column(scan):
    validate_scan(scan.assign(extra=1))
    inserted = scan.copy()
    inserted.insert(3, "extra", 1)
    with pytest.raises(SchemaError, match="column 4 must be 'source'"):
        validate_scan(inserted)


@pytest.mark.parametrize(
    "column, value",
    [
        ("source", "act"),
        ("flags", "jerk;idle"),
        ("flags", "wobble"),
        ("label", "success"),
        ("judge_verdict", "maybe"),
        ("jerk", "high"),
    ],
)
def test_bad_values_fail(scan, column, value):
    scan[column] = scan[column].astype(object)
    scan.loc[1, column] = value
    with pytest.raises(SchemaError):
        validate_scan(scan)


def test_duplicate_episode_fails(scan):
    with pytest.raises(SchemaError, match="more than once"):
        validate_scan(pd.concat([scan, scan.iloc[[0]]]))


def test_write_then_read_round_trips(scan, tmp_path):
    out = write_scan(scan, tmp_path / "out" / "scan.csv")
    pd.testing.assert_frame_equal(read_scan(out), scan)
    assert not list(tmp_path.rglob("*.partial"))


def test_write_refuses_an_invalid_table(scan, tmp_path):
    with pytest.raises(SchemaError):
        write_scan(scan.drop(columns=["flags"]), tmp_path / "scan.csv")
    assert not (tmp_path / "scan.csv").exists()


def test_fixture_runs_follow_the_contract():
    runs = read_runs(FIXTURES / "runs.jsonl")
    assert tuple(runs.columns[: len(JUDGE_RUN_FIELDS)]) == JUDGE_RUN_FIELDS
    assert len(runs) == 3 and runs["verdict"].isna().sum() == 1  # one non-answer


def test_bad_run_names_the_line(tmp_path):
    rec = json.loads((FIXTURES / "runs.jsonl").read_text().splitlines()[0])
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps(rec) + "\n" + json.dumps({**rec, "verdict": "yes"}) + "\n")
    with pytest.raises(SchemaError, match="line 2"):
        read_runs(path)


def test_empty_runs_file_has_the_contract_columns(tmp_path):
    (tmp_path / "runs.jsonl").write_text("")
    assert tuple(read_runs(tmp_path / "runs.jsonl").columns) == JUDGE_RUN_FIELDS


def test_own_labels(tmp_path):
    path = tmp_path / "own_50_mm.csv"
    path.write_text("episode_index,own_label,own_reason,labeler,labeled_at\n3,failure,dropped,MM,2026-11-30\n4,,,MM,\n")
    assert list(read_own_labels(path)["own_label"]) == ["failure", ""]
    path.write_text("episode_index,own_label,own_reason,labeler,labeled_at\n3,fail,,MM,\n")
    with pytest.raises(SchemaError):
        read_own_labels(path)


def test_check_columns_cover_the_scan_contract():
    assert list(CHECK_COLUMNS) == list(CHECK_NAMES)
    filled = [c for cols in CHECK_COLUMNS.values() for c in cols]
    assert len(filled) == len(set(filled)) and set(filled) <= set(SCAN_NUMBER_COLUMNS)
    assert CHECK_TIME_COLUMNS == tuple(f"t_{n}" for n in CHECK_NAMES)
    fixture = pd.read_csv(FIXTURES / "scan.csv")
    assert CHECK_SEVERITY_COLUMNS == tuple(f"sev_{n}" for n in CHECK_NAMES)
    assert list(fixture.columns[len(SCAN_COLUMNS) :]) == ["n_flags", *CHECK_TIME_COLUMNS, *CHECK_SEVERITY_COLUMNS]


def test_shared_types_reject_bad_values():
    CheckResult("idle", "idle_share", 0.4, True, t_sec=2.0)
    with pytest.raises(SchemaError):
        CheckResult("wobble", "idle_share", 0.4, True)
    with pytest.raises(SchemaError):
        CheckResult("idle", "flags", 0.4, True)
    with pytest.raises(SchemaError, match="writes 'idle_share'"):
        CheckResult("idle", "jerk", 0.4, True)  # a real column, but another check's
    Draft("fixture/demo", 1, 12.3, "idle", 0.4, "rule", "Idle for 3.2 s")
    with pytest.raises(SchemaError):
        Draft("fixture/demo", 1, 12.3, "idle", 0.4, "robot", "")
    with pytest.raises(SchemaError):
        Draft("fixture/demo", 1, math.nan, "idle", 0.4, "rule", "")
