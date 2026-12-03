"""HTML report (#15) from a scan CSV, with and without video."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from demo_qc import cli
from demo_qc.report import flag_counts, render_html, strip_times, worst_episodes, worst_severity, write_html
from demo_qc.schema import read_scan
from demo_qc.testing import FakeVideo, make_episode

FIXTURE = Path(__file__).parent / "fixtures" / "scan.csv"
THRESHOLDS = {
    "idle_share": 0.3, "idle_max_pause_s": 1.0, "jerk": 4.0, "regrasps": 0.0, "length_z": 2.0,
    "camera_frozen": 0.1, "camera_dark": 0.1, "tracking_err": 3.0, "joint_limit_share": 0.2,
}  # fmt: skip


def scan():
    return read_scan(FIXTURE)


def test_flag_counts_per_check():
    counts = flag_counts(scan())
    assert counts["idle"] == 1 and counts["camera"] == 1 and counts["tracking"] == 0
    assert list(counts) == ["idle", "jerk", "regrasp", "length", "camera", "tracking", "limits"]


def test_worst_episodes_rank_by_flags_then_severity():
    df = scan()
    worst = worst_episodes(df, THRESHOLDS)
    assert list(worst["episode_index"]) == [1, 2]  # 4 flags, then 1; unflagged episodes left out
    assert worst_severity(df.set_index("episode_index").loc[2], THRESHOLDS) == pytest.approx(0.35 / 0.1)


def test_severity_comes_from_the_scan_and_falls_back_without_it():
    row = scan().set_index("episode_index").loc[1].copy()  # idle;jerk;regrasp;length
    row["sev_regrasp"] = 9.0
    assert worst_severity(row, THRESHOLDS) == 9.0  # the check's own value, not score / threshold
    old = row.drop([c for c in row.index if c.startswith("sev_")])  # a scan from before sev_ columns
    # without them, score / threshold makes any extra close infinitely severe when regrasps' threshold is 0
    assert worst_severity(old, THRESHOLDS) == math.inf


def test_strip_times_put_the_worst_moment_in_the_strip():
    times, i = strip_times(10.0, 6.3)
    assert len(times) == 6 and times[i] == 6.3 and times[0] == 0.0
    times, i = strip_times(10.0, math.nan)
    assert i is None and times[-1] == 10.0


def test_report_without_video_lists_the_worst_episodes(tmp_path):
    path = write_html(scan(), tmp_path / "r.html", THRESHOLDS, "fixture/demo", profile="test")
    page = path.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "Scan report: fixture/demo" in page and "<svg" in page
    assert "Worst 2 episodes" in page and "idle, jerk, regrasp, length" in page
    assert "<b>2</b>with any flag" in page and "<b>2</b>with a flag other than length" in page
    assert "<img" not in page  # no video given


def test_report_thumbnails_mark_the_worst_frame():
    video = FakeVideo({1: 22.5, 2: 14.0})
    episodes = {i: make_episode(i, duration_s=d, video=video) for i, d in ((1, 22.5), (2, 14.0))}
    page = render_html(scan(), THRESHOLDS, "fixture/demo", episode=episodes.__getitem__)
    assert page.count('class="thumb worst"') == 2  # one per strip
    assert page.count("data:image/jpeg;base64,") == 12
    assert "12.3 s · worst" in page


def test_report_survives_an_episode_without_frames():
    def broken(i):
        raise RuntimeError("no video source")

    page = render_html(scan(), THRESHOLDS, "fixture/demo", episode=broken)
    assert "No frames: no video source" in page and "<img" not in page


def test_report_of_an_empty_scan():
    empty = scan().iloc[0:0]
    page = render_html(empty, THRESHOLDS, "empty")
    assert "<b>0</b>episodes" in page and "Worst 0 episodes" in page


def test_scan_command_writes_the_report_with_thumbnails(tmp_path, monkeypatch):
    video = FakeVideo({i: 10.0 for i in range(6)})
    state = np.tile(np.linspace(0, 1, 301)[:, None], (1, 6)) * 40  # one slow sweep
    eps = [make_episode(i, seed=i, video=video) for i in range(5)]
    eps.append(make_episode(5, state=np.vstack([state[:100], np.repeat(state[100:101], 201, 0)]), video=video))

    class FakeDataset:
        revision = "abc"

        def __init__(self, repo_id, episodes=None, revision=None):
            self.eps = eps

        def __iter__(self):
            return iter(self.eps)

    monkeypatch.setattr("demo_qc.load.DemoDataset", FakeDataset)
    config = tmp_path / "t.yaml"
    config.write_text(
        yaml.safe_dump({"profiles": {"p": {"reference": {"repo_id": "fake/x"}, "thresholds": dict(THRESHOLDS)}}})
    )
    html_path = tmp_path / "report.html"
    args = ["scan", "fake/x", "--config", str(config), "--out", str(tmp_path / "s.csv"), "--html", str(html_path)]
    assert cli.main(args) == 0
    page = html_path.read_text(encoding="utf-8")
    assert "Scan report: fake/x" in page and "Profile <code>p</code>" in page
    assert 'class="thumb worst"' in page  # episode 5 stops moving: idle flags it
