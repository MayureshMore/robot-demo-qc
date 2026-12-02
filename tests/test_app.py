"""Gradio demo (#20): pick an episode, see its check scores, the judge's verdict and reason, and the clip."""

from pathlib import Path

import pytest

from demo_qc.app import AppData
from demo_qc.issues import IssueLog, drafts_from_scan, materialize
from demo_qc.schema import read_scan
from demo_qc.testing import FRONT, FakeVideo

FIXTURES = Path(__file__).parent / "fixtures"
SCAN = FIXTURES / "scan.csv"


@pytest.fixture
def db(tmp_path) -> Path:
    """Issues with real clips for the fixture scan: 5 rule issues and 1 judge issue."""
    scan = read_scan(SCAN)
    durations = dict(zip(scan["episode_index"], scan["length_s"], strict=True))
    log = IssueLog(tmp_path / "issues.db")
    materialize(log, drafts_from_scan(scan), FakeVideo(durations, fps=10.0), FRONT, tmp_path / "media", durations)
    return log.path


def test_episode_choices_name_task_source_and_flags(db):
    choices = AppData.load(SCAN, db).choices()
    assert [ep for _, ep in choices] == [0, 1, 2, 3]
    assert choices[1][0] == "Episode 1 · Pick up the cube · policy:act · 4 flags"
    assert choices[0][0].endswith("· no flags")


def test_scores_show_every_check_and_mark_the_flagged_ones(db):
    scores = {row[0]: row for row in AppData.load(SCAN, db).view(1).scores}
    assert scores["idle"] == ["idle", "idle_share=0.41", "flagged"]
    assert scores["camera"] == ["camera", "camera_frozen=0, camera_dark=0", ""]
    assert set(scores) == {"idle", "jerk", "regrasp", "length", "camera", "tracking", "limits"}


def test_verdict_shows_setup_verdict_and_reason(db):
    verdict = AppData.load(SCAN, db).view(1).verdict
    assert "failure" in verdict and "even8" in verdict
    assert "The cube is still on the table in the last frame." in verdict
    assert "Not judged" in AppData.load(SCAN, db).view(0).verdict


def test_clip_is_the_worst_open_issue_of_the_episode(db, tmp_path):
    view = AppData.load(SCAN, db).view(1)
    assert view.clip == str(tmp_path / "media" / "fixture__demo" / "ep000001_jerk_rule.mp4")
    assert Path(view.clip).is_file()
    assert [row[2] for row in view.issues][:2] == ["jerk", "regrasp"]
    assert AppData.load(SCAN, db).view(0).clip is None


def test_resolved_issues_are_listed_but_not_played(db):
    log = IssueLog(db)
    jerk = next(r["id"] for r in log.list() if r["type"] == "jerk" and r["episode_index"] == 1)
    log.resolve(jerk, "fine")
    view = AppData.load(SCAN, db).view(1)
    assert view.clip.endswith("ep000001_regrasp_rule.mp4")
    assert any(row[0] == jerk and row[3] == "resolved" for row in view.issues)


def test_without_an_issue_log_there_are_no_issues_or_clips():
    view = AppData.load(SCAN).view(1)
    assert view.issues == [] and view.clip is None


def test_build_app_starts_on_the_first_flagged_episode(db):
    gr = pytest.importorskip("gradio")
    from demo_qc.app import build_app

    demo = build_app(AppData.load(SCAN, db))
    assert isinstance(demo, gr.Blocks)
    picker = next(c for c in demo.blocks.values() if isinstance(c, gr.Dropdown))
    assert picker.value == 1  # episode 0 has no flags
    video = next(c for c in demo.blocks.values() if isinstance(c, gr.Video))
    assert video.value is not None


def test_cli_app_serves_the_media_folder(db, tmp_path, monkeypatch):
    from demo_qc import app
    from demo_qc.cli import main

    launched = {}

    class FakeDemo:
        def launch(self, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(app, "build_app", lambda data: FakeDemo())
    assert main(["app", "--scan", str(SCAN), "--db", str(db), "--port", "7861"]) == 0
    assert launched["server_port"] == 7861
    # Gradio serves only allowed files: the media folders, not the database's folder (.env, code).
    assert launched["allowed_paths"] == [str(tmp_path / "media" / "fixture__demo")]


def test_a_scan_with_two_datasets_is_refused(tmp_path, capsys):
    from demo_qc.cli import main

    scan = read_scan(SCAN)
    scan.loc[0, "dataset"] = "other/set"
    scan.to_csv(tmp_path / "scan.csv", index=False)
    with pytest.raises(ValueError, match="one dataset"):
        AppData.load(tmp_path / "scan.csv")
    assert main(["app", "--scan", str(tmp_path / "scan.csv")]) == 2
    assert "one dataset" in capsys.readouterr().err
