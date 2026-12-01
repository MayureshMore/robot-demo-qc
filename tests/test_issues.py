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
