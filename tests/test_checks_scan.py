"""`demo-qc scan` (#14): rows that pass the scan CSV contract, worst moments, the command."""

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from demo_qc import cli
from demo_qc.checks import (
    SCAN_EXTRA_COLUMNS,
    THRESHOLD_KEYS,
    DatasetContext,
    QCConfig,
    scan_episodes,
    worst_moment,
)
from demo_qc.schema import CHECK_NAMES, SCAN_COLUMNS, CheckResult, read_scan, write_scan
from demo_qc.testing import FakeVideo, make_episode

FPS = 30.0
THRESHOLDS = {
    "idle_share": 0.5, "idle_max_pause_s": 1.0, "jerk": 10.0, "regrasps": 0.0, "length_z": 2.0,
    "camera_frozen": 0.1, "camera_dark": 0.1, "tracking_err": 50.0, "joint_limit_share": 1.0,
}  # fmt: skip


def paused_state(hold=(4.0, 7.0), duration_s=10.0, seed=0):
    t = np.arange(int(round(duration_s * FPS)) + 1) / FPS
    a, b = hold
    t_eff = np.where(t < a, t, np.where(t < b, a, t - (b - a)))
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, 6)
    return 20 * np.sin(2 * np.pi * 0.2 * t_eff[:, None] + phase)


def result(name, column, flagged, t, severity):
    return CheckResult(name, column, 1.0, flagged, t, {"severity": severity})


def test_worst_moment_is_the_most_severe_flagged_check_with_a_time():
    results = {
        "idle": result("idle", "idle_share", True, 3.0, 1.5),
        "jerk": result("jerk", "jerk", True, 8.0, 4.0),
        "tracking": result("tracking", "tracking_err", False, 1.0, 9.0),  # not flagged: ignored
    }
    assert worst_moment(results) == 8.0


def test_worst_moment_is_nan_without_a_timed_flag():
    assert math.isnan(worst_moment({"length": result("length", "length_z", True, math.nan, 3.0)}))
    assert math.isnan(worst_moment({"idle": result("idle", "idle_share", False, 2.0, 0.5)}))


def scan_df():
    eps = [make_episode(i, seed=i) for i in range(4)]
    eps.append(make_episode(7, state=paused_state(seed=7), info={"policy_type": "act", "success_class": "failure"}))
    cfg = QCConfig(thresholds=dict(THRESHOLDS), profile="test")
    ctx = DatasetContext.from_episodes(eps, cfg)
    return scan_episodes(eps, ctx, cfg, "fake/demos")


def test_scan_rows_follow_the_contract_and_round_trip(tmp_path):
    df = scan_df()
    assert list(df.columns) == [*SCAN_COLUMNS, *SCAN_EXTRA_COLUMNS]
    path = write_scan(df, tmp_path / "scan.csv")  # validates
    back = read_scan(path)
    assert list(back["episode_index"]) == [0, 1, 2, 3, 7]
    assert (back["judge_setup"] == "").all() and (back["dataset"] == "fake/demos").all()


def test_scan_row_holds_flags_worst_moment_and_per_check_times():
    df = scan_df().set_index("episode_index")
    bad = df.loc[7]
    assert bad["source"] == "policy:act" and bad["label"] == "failure"
    assert "idle" in bad["flags"].split(";")
    assert bad["flags"].split(";") == sorted(bad["flags"].split(";"), key=CHECK_NAMES.index)
    assert bad["n_flags"] == len(bad["flags"].split(";"))
    assert bad["idle_max_pause_s"] == pytest.approx(3.0, abs=0.3)  # second column from details
    assert 5.0 < bad["t_idle"] < 6.0
    assert bad["worst_t_sec"] == pytest.approx(bad["t_idle"])
    assert math.isnan(bad["t_length"]) and math.isnan(bad["camera_frozen"])  # no video
    assert bad["profile"] == "test"
    assert bad["sev_idle"] > 1.0  # flagged: past its threshold
    sev = [c for c in bad.index if c.startswith("sev_")]
    assert sev == [f"sev_{n}" for n in CHECK_NAMES] and math.isnan(bad["sev_camera"])  # no video
    clean = df.loc[0]
    assert clean["flags"] == "" and clean["n_flags"] == 0 and math.isnan(clean["worst_t_sec"])
    assert clean["sev_idle"] < 1.0  # not flagged: under its threshold


class FakeDataset:
    """10 human demos and 6 policy rollouts, no download. Records which episodes were asked for."""

    revision = "abc123"
    calls = []

    def __init__(self, repo_id, episodes=None, revision=None):
        FakeDataset.calls.append(episodes)
        human = [make_episode(i, duration_s=10.0 + 0.1 * i, seed=i) for i in range(10)]
        policy = [make_episode(20 + i, info={"policy_type": "act"}, seed=20 + i) for i in range(6)]
        self.eps = [e for e in human + policy if episodes is None or e.index in episodes]

    def __iter__(self):
        return iter(self.eps)


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr("demo_qc.load.DemoDataset", FakeDataset)
    FakeDataset.calls.clear()
    config = tmp_path / "thresholds.yaml"
    config.write_text(
        yaml.safe_dump({"profiles": {"fake": {"reference": {"repo_id": "fake/demos"}, "thresholds": dict(THRESHOLDS)}}})
    )
    rows = [(i, "test" if i % 2 else "tune") for i in (1, 2, 3, 20, 21, 22)]
    sample = tmp_path / "sample.yaml"
    sample.write_text(
        yaml.safe_dump(
            {
                "definition": {"dataset": "fake/demos"},
                "episodes": [
                    {"episode_index": i, "task": "Pick up the cube", "source": "human" if i < 20 else "policy:act",
                     "split": s, "own_label": False}
                    for i, s in rows
                ],
            },
            sort_keys=False,  # read_sample checks the field order
        )
    )  # fmt: skip
    return tmp_path, config, sample


def test_scan_command_scans_one_split_of_the_sample(files):
    tmp, config, sample = files
    out = tmp / "scan.csv"
    args = ["scan", "fake/demos", "--config", str(config), "--sample", str(sample), "--split", "test"]
    assert cli.main(args + ["--exclude-split", "test", "--no-video", "--out", str(out)]) == 0
    df = read_scan(out)
    assert list(df["episode_index"]) == [1, 3, 21]
    assert FakeDataset.calls == [None]  # the whole dataset is loaded for the reference statistics
    assert df["camera_frozen"].isna().all()
    assert (df["profile"] == "fake").all()


def test_scan_command_all_episodes_keeps_the_sample_exclusion(files):
    tmp, config, sample = files
    out = tmp / "all.csv"
    args = ["scan", "fake/demos", "--config", str(config), "--sample", str(sample), "--all-episodes"]
    assert cli.main(args + ["--exclude-split", "test", "--no-video", "--out", str(out)]) == 0
    assert len(read_scan(out)) == 16


def test_scan_command_without_a_profile_fails(files, capsys):
    tmp, _, _ = files
    empty = tmp / "empty.yaml"
    empty.write_text("profiles: {}\n")
    assert cli.main(["scan", "other/data", "--config", str(empty), "--out", str(tmp / "x.csv")]) == 1
    assert "calibrate" in capsys.readouterr().err


def test_every_thresholded_score_has_a_scan_column():
    assert set(THRESHOLD_KEYS) <= set(SCAN_COLUMNS)
    assert pd.Index(SCAN_EXTRA_COLUMNS).is_unique


def test_scan_counts_episodes_whose_video_cannot_be_read():
    broken = FakeVideo({i: 10.0 for i in range(3)}, cameras=("observation.images.wrist",))  # no front camera
    eps = [make_episode(i, seed=i, video=broken) for i in range(3)]
    cfg = QCConfig(thresholds=dict(THRESHOLDS), profile="test")
    df = scan_episodes(eps, DatasetContext.from_episodes(eps, cfg), cfg, "fake/demos")
    assert df.attrs["unreadable_video"] == 3
    assert df["camera_frozen"].isna().all() and not df["flags"].str.contains("camera").any()
