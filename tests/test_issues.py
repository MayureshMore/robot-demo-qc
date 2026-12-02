"""Issue log (I5, D8): no row without media, idempotent drafts, status flow, integrity check."""

import sqlite3

import pytest

from demo_qc.issues import IssueLog, MediaMissing
from demo_qc.schema import ISSUE_COLUMNS, Draft


def draft(**kw) -> Draft:
    fields = dict(
        dataset="fixture/demo", episode_index=1, t_sec=12.3, type="idle", severity=0.4, source="rule", description="x"
    )
    return Draft(**{**fields, **kw})


@pytest.fixture
def log(tmp_path) -> IssueLog:
    return IssueLog(tmp_path / "issues.db")


@pytest.fixture
def media(tmp_path):
    """A non-empty clip and screenshot, given relative to the database's folder."""
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "a.mp4").write_bytes(b"clip")
    (tmp_path / "media" / "a.jpg").write_bytes(b"shot")
    return "media/a.mp4", "media/a.jpg"


def test_table_has_exactly_the_issue_columns(log, tmp_path):
    with sqlite3.connect(tmp_path / "issues.db") as db:
        cols = tuple(r[1] for r in db.execute("PRAGMA table_info(issues)"))
    assert cols == ISSUE_COLUMNS


def test_add_writes_an_open_issue(log, media):
    issue_id = log.add(draft(), *media)
    (row,) = log.list()
    assert row["id"] == issue_id
    assert row["status"] == "open"
    assert (row["dataset"], row["episode_index"], row["type"], row["source"]) == ("fixture/demo", 1, "idle", "rule")
    assert row["clip_path"] == "media/a.mp4"
    assert row["created_at"].endswith("Z") and row["resolved_at"] is None


@pytest.mark.parametrize("which", ["clip", "screenshot"])
def test_add_refuses_missing_or_empty_media(log, media, tmp_path, which):
    clip, shot = media
    target = tmp_path / (clip if which == "clip" else shot)
    target.write_bytes(b"")  # empty counts as missing
    with pytest.raises(MediaMissing, match=which):
        log.add(draft(), clip, shot)
    target.unlink()
    with pytest.raises(MediaMissing, match=which):
        log.add(draft(), clip, shot)
    assert log.list() == []


def test_redrafting_the_same_issue_adds_nothing(log, media):
    first = log.add(draft(), *media)
    log.resolve(first, "fixed the camera")
    assert log.add(draft(description="again"), *media) is None
    (row,) = log.list()
    assert row["status"] == "resolved"  # a re-draft does not reopen it


def test_a_different_type_source_or_episode_is_a_new_issue(log, media):
    log.add(draft(), *media)
    log.add(draft(type="jerk"), *media)
    log.add(draft(source="judge", type="idle"), *media)
    log.add(draft(episode_index=2), *media)
    assert len(log.list()) == 4


def test_human_issues_are_never_deduplicated(log, media):
    log.add(draft(source="human"), *media)
    log.add(draft(source="human"), *media)
    assert len(log.list()) == 2


def test_absolute_media_paths_work_from_anywhere(log, tmp_path, media):
    clip, shot = (str(tmp_path / p) for p in media)
    assert log.add(draft(), clip, shot) is not None


def test_status_moves_open_to_in_progress_to_resolved(log, media):
    issue_id = log.add(draft(), *media)
    log.start(issue_id)
    assert [r["id"] for r in log.list(status="in_progress")] == [issue_id]
    log.resolve(issue_id, "re-recorded the demo")
    (row,) = log.list(status="resolved")
    assert row["resolution_note"] == "re-recorded the demo"
    assert row["resolved_at"].endswith("Z")
    assert log.list(status="open") == []


def test_an_open_issue_can_be_resolved_directly(log, media):
    issue_id = log.add(draft(), *media)
    log.resolve(issue_id, "false alarm")
    assert log.list(status="resolved")[0]["id"] == issue_id


@pytest.mark.parametrize("action", ["start", "resolve"])
def test_a_resolved_issue_cannot_be_started_or_resolved_again(log, media, action):
    issue_id = log.add(draft(), *media)
    log.resolve(issue_id, "done")
    with pytest.raises(ValueError, match="already resolved"):
        log.start(issue_id) if action == "start" else log.resolve(issue_id, "again")
    assert log.list()[0]["resolution_note"] == "done"


@pytest.mark.parametrize("action", ["start", "resolve"])
def test_an_unknown_id_is_an_error(log, action):
    with pytest.raises(KeyError, match="no issue 99"):
        log.start(99) if action == "start" else log.resolve(99, "x")


def test_list_rejects_an_unknown_status(log):
    with pytest.raises(ValueError, match="status"):
        log.list(status="closed")


def test_check_lists_issues_whose_media_went_missing_or_empty(log, media, tmp_path):
    (tmp_path / "media" / "b.mp4").write_bytes(b"clip")
    (tmp_path / "media" / "b.jpg").write_bytes(b"shot")
    ok = log.add(draft(), *media)
    gone = log.add(draft(type="jerk"), "media/b.mp4", "media/b.jpg")
    assert log.check() == []
    (tmp_path / "media" / "b.jpg").unlink()
    (tmp_path / "media" / "a.mp4").write_bytes(b"")
    assert sorted(r["id"] for r in log.check()) == sorted([ok, gone])


def test_cli_list_start_resolve_check(log, media, tmp_path, capsys):
    from demo_qc.cli import main

    db = str(tmp_path / "issues.db")
    issue_id = log.add(draft(description="Idle for 3.2 s"), *media)
    assert main(["issues", "list", "--db", db]) == 0
    out = capsys.readouterr().out
    assert f"{issue_id}\topen\tfixture/demo\t1\t12.3\tidle\trule\tIdle for 3.2 s" in out

    assert main(["issues", "start", str(issue_id), "--db", db]) == 0
    assert main(["issues", "resolve", str(issue_id), "--note", "re-recorded", "--db", db]) == 0
    capsys.readouterr()
    assert main(["issues", "list", "--status", "open", "--db", db]) == 0
    assert capsys.readouterr().out == ""
    assert log.list()[0]["resolution_note"] == "re-recorded"

    assert main(["issues", "check", "--db", db]) == 0
    (tmp_path / media[0]).unlink()
    assert main(["issues", "check", "--db", db]) == 1
    assert f"{issue_id}\t" in capsys.readouterr().out


def test_cli_errors_exit_2_with_a_message(log, media, tmp_path, capsys):
    from demo_qc.cli import main

    db = str(tmp_path / "issues.db")
    assert main(["issues", "resolve", "99", "--note", "x", "--db", db]) == 2
    assert "no issue 99" in capsys.readouterr().err


@pytest.mark.parametrize(("field", "value"), [("dataset", None), ("source", "robot")])
def test_a_bad_row_raises_instead_of_looking_already_logged(log, media, field, value):
    bad = draft()
    setattr(bad, field, value)  # past Draft's own checks: the table is the last guard (D8)
    with pytest.raises(sqlite3.IntegrityError):
        log.add(bad, *media)
    assert log.list() == []


def test_media_paths_are_stored_with_forward_slashes(log, media):
    from pathlib import PureWindowsPath

    clip, shot = (PureWindowsPath(p.replace("/", "\\")) for p in media)  # as built on Windows
    log.add(draft(), clip, shot)
    (row,) = log.list()
    assert (row["clip_path"], row["screenshot_path"]) == media
