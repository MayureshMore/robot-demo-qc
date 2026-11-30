import sqlite3

import numpy as np
import pandas as pd
import pytest

from demo_qc.clips import clip_window, probe_clip, write_clip, write_screenshot
from demo_qc.issues import Draft, IssueLog, MediaMissing, drafts_from_scan, materialize
from demo_qc.report import shift_report

CAM = "observation.images.front"


def test_clip_window_clamps():
    assert clip_window(12.0, 30.0) == (7.0, 17.0)
    assert clip_window(2.0, 30.0) == (0.0, 7.0)
    assert clip_window(29.0, 30.0) == (24.0, 30.0)
    assert clip_window(float("nan"), 30.0) == (25.0, 30.0)  # no worst moment: end of episode


def test_clip_is_h264_and_starts_at_episode_offset(tmp_path, packed_video):
    clip = write_clip(packed_video, 1, CAM, 0.5, 1.5, tmp_path / "c.mp4", fps=10, max_side=64)
    info = probe_clip(clip)
    assert info["codec"] == "h264" and info["frames"] == 11
    import av

    with av.open(str(clip)) as c:
        first = next(c.decode(video=0)).to_ndarray(format="rgb24")
    assert float(first.mean()) == pytest.approx(25 * 6, abs=6)  # global frame 25 = episode 1 at 0.5 s
    shot = write_screenshot(packed_video, 1, CAM, 1.0, tmp_path / "s.jpg")
    assert shot.stat().st_size > 0
    assert not list(tmp_path.glob("*.partial*"))


def test_issue_needs_media(tmp_path):
    log = IssueLog(tmp_path / "i.db")
    d = Draft("ds", 1, 2.0, "idle", 1.2, "rule", "x")
    with pytest.raises(MediaMissing):
        log.add(d, tmp_path / "nope.mp4", tmp_path / "nope.jpg")
    assert log.list() == []


def test_draft_materialize_list_resolve_check(tmp_path, packed_video):
    scan = pd.DataFrame({
        "dataset": ["local/test"] * 3, "episode_index": [0, 1, 1], "length_s": [1.9, 1.9, 1.9],
        "flags": ["idle;regrasp", "", ""], "worst_t_sec": [1.0, np.nan, np.nan],
        "idle_flag": [True, False, False], "idle_share": [0.6, 0.1, 0.1], "idle_max_pause_s": [1.2, 0, 0],
        "idle_severity": [1.5, 0.2, 0.2], "regrasp_flag": [True, False, False], "regrasps": [2, 0, 0],
        "regrasp_severity": [2.0, 0, 0], "judge_verdict": ["", "failure", ""], "judge_setup": ["", "even8", ""],
        "judge_reason": ["", "ring not on peg", ""],
    }).iloc[:2]
    drafts = drafts_from_scan(scan)
    assert [(d.episode_index, d.type, d.source) for d in drafts] == [(0, "regrasp", "rule"), (1, "judge_failure", "judge")]
    log = IssueLog(tmp_path / "issues.db")
    s = materialize(log, drafts, packed_video, {0: 1.9, 1: 1.9}, 10, CAM, tmp_path / "media")
    assert s["created"] == 2 and s["failed"] == 0
    again = materialize(log, drafts, packed_video, {0: 1.9, 1: 1.9}, 10, CAM, tmp_path / "media")
    assert again["created"] == 0 and again["skipped_existing"] == 2  # idempotent
    rows = log.list(status="open")
    assert len(rows) == 2 and all(r["clip_path"].endswith(".mp4") for r in rows)
    log.set_status(rows[0]["id"], "in_progress")
    log.resolve(rows[1]["id"], "relabelled episode")
    assert {r["status"] for r in log.list()} == {"in_progress", "resolved"}
    assert log.missing_media() == []
    (tmp_path / rows[0]["clip_path"]).unlink() if not rows[0]["clip_path"].startswith("/") else __import__("os").unlink(rows[0]["clip_path"])
    assert [r["id"] for r in log.missing_media()] == [rows[0]["id"]]
    with pytest.raises(sqlite3.IntegrityError):
        with log.conn:
            log.conn.execute("UPDATE issues SET status = 'done' WHERE id = 1")


def test_failed_clip_means_no_issue(tmp_path, packed_video):
    log = IssueLog(tmp_path / "issues.db")
    bad = Draft("local/test", 7, 1.0, "idle", 1.0, "rule", "episode not in the video")
    s = materialize(log, [bad], packed_video, {7: 1.9}, 10, CAM, tmp_path / "media")
    assert s["created"] == 0 and s["failed"] == 1 and log.list() == []


def test_shift_report(tmp_path, packed_video):
    scan = pd.DataFrame({
        "dataset": ["local/test"] * 2, "episode_index": [0, 1], "task": ["t", "t"], "source": ["human", "policy:act"],
        "length_s": [1.9, 1.9], "flags": ["idle", ""], "worst_t_sec": [1.0, np.nan], "idle_flag": [True, False],
        "idle_share": [0.6, 0.1], "idle_max_pause_s": [1.2, 0], "idle_severity": [1.5, 0.2],
        "judge_setup": ["even8", "even8"], "judge_verdict": ["success", "failure"], "judge_reason": ["", "x"],
        "label": ["", ""], "scanned_at": ["2026-11-29T10:00:00", "2026-11-28T10:00:00"],
    })
    scan.to_csv(tmp_path / "scan.csv", index=False)
    log = IssueLog(tmp_path / "issues.db")
    materialize(log, drafts_from_scan(scan), packed_video, {0: 1.9, 1: 1.9}, 10, CAM, tmp_path / "media")
    log.close()
    text = shift_report("2026-11-29T00:00:00", [tmp_path / "scan.csv"], tmp_path / "issues.db", tmp_path / "shift.md").read_text()
    assert "**1** episodes scanned" in text  # the 2026-11-28 row is outside the window
    assert "| Idle time | 1 |" in text and "Top 5 open issues" in text and "[clip](" in text
