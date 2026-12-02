"""Drafts from the scan CSV and judge runs, turned into issues with clips (#18)."""

from pathlib import Path

import pytest

from demo_qc.issues import IssueLog, drafts_from_scan, materialize
from demo_qc.schema import read_runs, read_scan
from demo_qc.testing import FRONT, FakeVideo

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def scan():
    return read_scan(FIXTURES / "scan.csv")


@pytest.fixture
def runs():
    return read_runs(FIXTURES / "runs.jsonl")


def keyed(drafts):
    return {(d.episode_index, d.type, d.source): d for d in drafts}


def test_one_rule_draft_per_flagged_check_at_the_worst_moment(scan):
    rule = keyed(d for d in drafts_from_scan(scan) if d.source == "rule")
    assert sorted(rule) == [
        (1, "idle", "rule"), (1, "jerk", "rule"), (1, "length", "rule"), (1, "regrasp", "rule"),
        (2, "camera", "rule"),
    ]  # fmt: skip
    assert rule[1, "idle", "rule"].t_sec == 12.3
    assert rule[2, "camera", "rule"].t_sec == 6.0
    assert rule[1, "idle", "rule"].dataset == "fixture/demo"


def test_rule_severity_is_the_checks_scan_value(scan):
    rule = keyed(drafts_from_scan(scan))
    assert rule[1, "idle", "rule"].severity == pytest.approx(0.41)
    assert rule[1, "regrasp", "rule"].severity == 3
    assert rule[2, "camera", "rule"].severity == pytest.approx(0.35)  # worse of frozen and dark
    assert "idle_share=0.41" in rule[1, "idle", "rule"].description


def test_a_flag_without_a_worst_moment_points_at_the_end(scan):
    scan.loc[scan.episode_index == 2, "worst_t_sec"] = float("nan")
    assert keyed(drafts_from_scan(scan))[2, "camera", "rule"].t_sec == 14.0


def test_an_unknown_check_still_becomes_a_draft(scan):
    scan.loc[scan["episode_index"] == 2, "flags"] = "camera;new_check"
    new = keyed(drafts_from_scan(scan))[2, "new_check", "rule"]
    assert new.severity is None


def test_judge_failures_from_the_scan_point_at_the_last_frame(scan):
    judge = [d for d in drafts_from_scan(scan) if d.source == "judge"]
    assert [(d.episode_index, d.type, d.t_sec) for d in judge] == [(1, "judge_failure", 22.5)]
    assert "The cube is still on the table" in judge[0].description
    assert "even8" in judge[0].description


def test_judge_failures_from_runs_use_the_chosen_setup(scan, runs):
    (judge,) = [d for d in drafts_from_scan(scan, runs, setup="even8") if d.source == "judge"]
    assert (judge.episode_index, judge.severity) == (1, pytest.approx(0.8))


def test_a_judge_non_answer_is_not_an_issue(scan, runs):
    assert [d for d in drafts_from_scan(scan, runs, setup="skeptic") if d.source == "judge"] == []


def test_runs_with_several_setups_need_a_setup(scan, runs):
    with pytest.raises(ValueError, match="setup"):
        drafts_from_scan(scan, runs)


def test_the_latest_run_of_a_setup_wins(scan, runs):
    newer = runs[(runs.episode_index == 1) & (runs.setup == "even8")].assign(
        verdict="success", created_at="2026-12-01T00:00:00Z"
    )
    both = __import__("pandas").concat([runs, newer], ignore_index=True)
    assert [d for d in drafts_from_scan(scan, both, setup="even8") if d.source == "judge"] == []


@pytest.fixture
def video():
    return FakeVideo({0: 10.0, 1: 22.5, 2: 14.0, 3: 12.0}, fps=10.0)


def test_materialize_writes_media_then_rows(scan, video, tmp_path):
    log = IssueLog(tmp_path / "issues.db")
    durations = dict(zip(scan["episode_index"], scan["length_s"], strict=True))
    ids = materialize(log, drafts_from_scan(scan), video, FRONT, tmp_path / "media", durations)
    rows = log.list()
    assert [r["id"] for r in rows] == ids and len(ids) == 6
    idle = next(r for r in rows if r["type"] == "idle")
    assert idle["clip_path"] == "media/fixture__demo/ep000001_idle_rule.mp4"
    assert idle["screenshot_path"] == "media/fixture__demo/ep000001_idle_rule.jpg"
    assert log.check() == []


def test_materialize_twice_adds_and_encodes_nothing(scan, video, tmp_path):
    log = IssueLog(tmp_path / "issues.db")
    durations = dict(zip(scan["episode_index"], scan["length_s"], strict=True))
    materialize(log, drafts_from_scan(scan), video, FRONT, tmp_path / "media", durations)
    clip = tmp_path / "media" / "fixture__demo" / "ep000001_idle_rule.mp4"
    before = clip.stat().st_mtime_ns
    assert materialize(log, drafts_from_scan(scan), video, FRONT, tmp_path / "media", durations) == []
    assert clip.stat().st_mtime_ns == before


def test_cli_draft_then_list_then_resolve(video, tmp_path, monkeypatch, capsys):
    from demo_qc import issues
    from demo_qc.cli import main

    opened = {}

    def fake_open(repo_id, revision, root):
        opened.update(repo_id=repo_id, revision=revision)
        return video, [FRONT, "observation.images.wrist"]

    monkeypatch.setattr(issues, "_open_video", fake_open)
    db, media = str(tmp_path / "issues.db"), str(tmp_path / "media")
    args = ["issues", "draft", str(FIXTURES / "scan.csv"), "--runs", str(FIXTURES / "runs.jsonl"),
            "--setup", "even8", "--revision", "abc123", "--db", db, "--media", media]  # fmt: skip
    assert main(args) == 0
    assert opened == {"repo_id": "fixture/demo", "revision": "abc123"}
    assert "6 new issues" in capsys.readouterr().out
    assert main(args) == 0
    assert "0 new issues" in capsys.readouterr().out

    assert main(["issues", "list", "--status", "open", "--db", db]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    judge_id = next(line.split("\t")[0] for line in lines if "\tjudge_failure\t" in line)
    assert main(["issues", "resolve", judge_id, "--note", "operator confirmed", "--db", db]) == 0
    assert main(["issues", "list", "--status", "resolved", "--db", db]) == 0
    assert capsys.readouterr().out.startswith(f"{judge_id}\tresolved\t")


def test_cli_draft_refuses_a_scan_with_several_datasets(tmp_path, capsys):
    from demo_qc.cli import main

    scan = read_scan(FIXTURES / "scan.csv")
    scan.loc[0, "dataset"] = "other/set"
    scan.to_csv(tmp_path / "scan.csv", index=False)
    assert main(["issues", "draft", str(tmp_path / "scan.csv"), "--db", str(tmp_path / "x.db")]) == 2
    assert "one dataset" in capsys.readouterr().err


@pytest.fixture
def two_models(runs):
    """The fixture runs plus a newer even8 run of episode 1 by another model that says success."""
    other = runs[(runs.episode_index == 1) & (runs.setup == "even8")].assign(
        model="qwen2.5vl:7b", verdict="success", created_at="2026-12-01T00:00:00Z"
    )
    return __import__("pandas").concat([runs, other], ignore_index=True)


def test_runs_with_several_models_need_a_model(scan, two_models):
    with pytest.raises(ValueError, match="model"):
        drafts_from_scan(scan, two_models, setup="even8")


def test_judge_failures_use_only_the_chosen_model(scan, two_models):
    judge = [d for d in drafts_from_scan(scan, two_models, setup="even8", model="mock") if d.source == "judge"]
    assert [(d.episode_index, d.description) for d in judge] == [
        (1, "Judge (even8, mock): The cube is still on the table in the last frame.")
    ]
    assert [
        d for d in drafts_from_scan(scan, two_models, setup="even8", model="qwen2.5vl:7b") if d.source == "judge"
    ] == []


def test_cli_draft_needs_model_when_runs_hold_several(scan, two_models, video, tmp_path, monkeypatch, capsys):
    from demo_qc import issues
    from demo_qc.cli import main

    monkeypatch.setattr(issues, "_open_video", lambda repo_id, revision, root: (video, [FRONT]))
    runs_path = tmp_path / "runs.jsonl"
    two_models.to_json(runs_path, orient="records", lines=True)
    args = ["issues", "draft", str(FIXTURES / "scan.csv"), "--runs", str(runs_path), "--setup", "even8",
            "--db", str(tmp_path / "issues.db"), "--media", str(tmp_path / "media")]  # fmt: skip
    assert main(args) == 2
    assert "model" in capsys.readouterr().err
    assert main([*args, "--model", "mock"]) == 0
    assert "6 new issues" in capsys.readouterr().out


@pytest.fixture
def two_prompts(runs):
    """The fixture runs plus a newer even8 run of episode 1 under another prompt version, saying success."""
    other = runs[(runs.episode_index == 1) & (runs.setup == "even8")].assign(
        prompts_sha="rejected", verdict="success", created_at="2026-12-01T00:00:00Z"
    )
    return __import__("pandas").concat([runs, other], ignore_index=True)


def test_runs_with_several_prompt_versions_need_one(scan, two_prompts):
    with pytest.raises(ValueError, match="prompts_sha"):
        drafts_from_scan(scan, two_prompts, setup="even8")


def test_judge_failures_use_the_chosen_prompt_version_not_the_newest(scan, two_prompts):
    judge = [
        d for d in drafts_from_scan(scan, two_prompts, setup="even8", prompts_sha="fixture") if d.source == "judge"
    ]
    assert [d.episode_index for d in judge] == [1]  # the newer "rejected" run says success


def test_records_with_the_same_time_keep_file_order(scan, runs):
    retry = runs[(runs.episode_index == 1) & (runs.setup == "even8")].assign(verdict="success")
    both = __import__("pandas").concat([runs, retry], ignore_index=True)  # same created_at, later in the file
    assert [d for d in drafts_from_scan(scan, both, setup="even8") if d.source == "judge"] == []


def test_a_check_with_its_own_time_uses_it(scan):
    scan["t_idle"] = float("nan")
    scan["t_jerk"] = float("nan")
    scan.loc[scan["episode_index"] == 1, "t_jerk"] = 4.0  # per-check times after column 22 (#45)
    rule = keyed(drafts_from_scan(scan))
    assert rule[1, "jerk", "rule"].t_sec == 4.0
    assert rule[1, "idle", "rule"].t_sec == 12.3  # NaN: falls back to worst_t_sec


def test_cli_draft_exits_2_when_a_clip_comes_out_empty(scan, video, tmp_path, monkeypatch, capsys):
    from demo_qc import issues
    from demo_qc.cli import main

    monkeypatch.setattr(issues, "_open_video", lambda repo_id, revision, root: (video, [FRONT]))
    monkeypatch.setattr(
        issues, "write_clip", lambda *a, **k: (tmp_path / "empty.mp4").touch() or tmp_path / "empty.mp4"
    )
    args = [
        "issues",
        "draft",
        str(FIXTURES / "scan.csv"),
        "--db",
        str(tmp_path / "x.db"),
        "--media",
        str(tmp_path / "m"),
    ]
    assert main(args) == 2
    assert "missing or empty" in capsys.readouterr().err
