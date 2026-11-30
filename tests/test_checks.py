from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demo_qc.checks import (
    CHECKS,
    SCAN_COLUMNS,
    THRESHOLD_KEYS,
    DatasetContext,
    QCConfig,
    calibrate,
    check_camera,
    check_idle_time,
    check_jerkiness,
    check_joint_limits,
    check_length_outlier,
    check_regrasps,
    check_tracking_error,
    gripper_close_events,
    qc_score,
    read_scan,
    run_checks,
    runs,
    scan_episodes,
    worst_moment,
)
from demo_qc.load import Episode

from .conftest import make_episode, make_cfg

REPO = Path(__file__).resolve().parent.parent


def ctx_for(episodes, ref=None):
    return DatasetContext.from_episodes(episodes, make_cfg(), robot_type="so101_follower", reference=ref)


def test_runs_helper():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert runs(np.array([], bool)) == []


def test_clean_episodes_are_not_flagged(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    for ep in clean_set:
        res = run_checks(ep, ctx, cfg, skip=["camera"])
        assert set(res) == set(CHECKS) - {"camera"}
        assert [k for k, r in res.items() if r.flagged] == [], f"episode {ep.index}"
        assert qc_score(res) > 60


def test_idle_pause_flagged_with_worst_moment(clean_set):
    bad = make_episode(index=99, pause=(3.0, 7.0), seconds=10.0)
    r = check_idle_time(bad, ctx_for(clean_set + [bad]), make_cfg())
    assert r.flagged and r.details["idle_max_pause_s"] >= 3.5
    assert 4.0 < r.t_sec < 6.0  # middle of the pause


def test_jerky_episode_flagged_at_threshold(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    clean = check_jerkiness(clean_set[0], ctx, cfg)
    bad = check_jerkiness(make_episode(index=99, noise=1.5), ctx, cfg)
    assert bad.score > clean.score
    cfg.thresholds["jerk"] = (clean.score + bad.score) / 2
    assert check_jerkiness(make_episode(index=99, noise=1.5), ctx, cfg).flagged
    assert not check_jerkiness(clean_set[0], ctx, cfg).flagged


def test_regrasps_counted_against_typical(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    closes, times = gripper_close_events(clean_set[0], ctx, cfg)
    assert closes == 2 and len(times) == 2  # grasp + back to rest
    assert ctx.typical_closes_by_task["pick the cube"] == 2
    r = check_regrasps(make_episode(index=99, grasps=3), ctx, cfg)
    assert r.flagged and r.score == 2.0 and r.details["closes"] == 4
    assert r.t_sec == pytest.approx(r.details["close_times_s"][2], abs=0.1)  # the first extra close


def test_gripper_flicker_is_ignored(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    ep = make_episode(index=50)
    a = ep.action.copy()
    a[ep.length // 2 : ep.length // 2 + 2, 5] = 1.0
    assert gripper_close_events(Episode(**{**ep.__dict__, "action": a}), ctx, cfg)[0] == gripper_close_events(ep, ctx, cfg)[0]


def test_length_outlier_within_task(clean_set):
    long_ep = make_episode(index=99, seconds=30.0)
    single = make_episode(index=98, seconds=30.0, task="other task")
    ctx, cfg = ctx_for(clean_set + [long_ep, single]), make_cfg()
    r = check_length_outlier(long_ep, ctx, cfg)
    assert r.flagged and r.score > 2.5 and r.t_sec == pytest.approx(long_ep.duration - 1 / 30, abs=0.05)
    assert not check_length_outlier(single, ctx, cfg).flagged


def test_tracking_error_flagged(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    assert check_tracking_error(make_episode(index=99, tracking_offset=12.0), ctx, cfg).flagged
    assert not check_tracking_error(clean_set[0], ctx, cfg).flagged


def test_joint_limit_flagged_but_rest_pose_ignored(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    assert ctx.rest_at_lo[1] and ctx.rest_at_hi[2]
    assert not check_joint_limits(clean_set[0], ctx, cfg).flagged
    r = check_joint_limits(make_episode(index=99, hold_near_limit=(3, 0.4)), ctx, cfg)
    assert r.flagged and r.details["worst_joint"] == "wrist_flex.pos"
    assert 3.0 < r.t_sec < 5.0


class FakeVideo:
    def __init__(self, maker):
        self.maker = maker

    def is_local(self, ep_index, camera):
        return True

    def frames(self, ep_index, camera, times, max_side=None):
        return [self.maker(t) for t in times]


def _with_video(ep, maker):
    return Episode(**{**ep.__dict__, "camera_keys": ["observation.images.front"], "video": FakeVideo(maker)})


def test_camera_frozen_dark_and_error(clean_set):
    ctx, cfg = ctx_for(clean_set), make_cfg()
    rng = np.random.default_rng(0)
    live = _with_video(clean_set[0], lambda t: rng.integers(60, 200, (48, 64, 3), dtype=np.uint8))
    frozen = _with_video(clean_set[1], lambda t: np.full((48, 64, 3), 128, np.uint8))
    dark = _with_video(clean_set[2], lambda t: np.full((48, 64, 3), 5, np.uint8))

    def boom(t):
        raise OSError("corrupt file")

    assert not check_camera(live, ctx, cfg).flagged
    rf = check_camera(frozen, ctx, cfg)
    assert rf.flagged and rf.score > 0.5 and np.isfinite(rf.t_sec)
    rd = check_camera(dark, ctx, cfg)
    assert rd.flagged and rd.details["camera_dark"] == 1.0
    re = check_camera(_with_video(clean_set[3], boom), ctx, cfg)
    assert re.flagged and "error" in re.details["cameras"]["front"]


def test_scan_csv_contract_and_worst_moment(clean_set):
    bad = make_episode(index=99, pause=(3.0, 7.0), seconds=10.0, grasps=3, info={"policy_type": "act", "success_class": "failure"})
    eps = clean_set + [bad]
    df = scan_episodes(eps, ctx_for(eps), make_cfg(), skip=["camera"], workers=2, dataset="local/test")
    assert list(df.columns[: len(SCAN_COLUMNS)]) == SCAN_COLUMNS
    row = df.set_index("episode_index").loc[99]
    assert row["source"] == "policy:act" and row["label"] == "failure"
    assert set(row["flags"].split(";")) >= {"idle", "regrasp"}
    assert np.isfinite(row["worst_t_sec"])
    assert df.set_index("episode_index").loc[0, "source"] == "human"
    assert df["qc_score"].idxmin() == df.index[df["episode_index"] == 99][0]


def test_read_scan_roundtrip(tmp_path, clean_set):
    df = scan_episodes(clean_set, ctx_for(clean_set), make_cfg(), skip=["camera"], dataset="local/test")
    df.to_csv(tmp_path / "scan.csv", index=False)
    back = read_scan(tmp_path / "scan.csv")
    assert back["idle_flag"].dtype == bool and (back["flags"] == "").all()


def test_worst_moment_prefers_flagged():
    from demo_qc.checks import CheckResult

    res = {"a": CheckResult("a", "a", 1, 3.0, False, 1.0), "b": CheckResult("b", "b", 1, 1.5, True, 7.0)}
    assert worst_moment(res) == 7.0


def test_calibrate_p95_with_floors():
    df = pd.DataFrame({k: np.linspace(0, 1, 101) for k in THRESHOLD_KEYS})
    df["camera_frozen"] = 0.0
    df["length_z"] = np.linspace(-3, 3, 101)
    th, dist = calibrate(df, 95, {"camera_frozen": 0.1, "length_z": 2.0})
    assert th["idle_share"] == pytest.approx(0.95)
    assert th["camera_frozen"] == 0.1 and dist["camera_frozen"]["floor_applied"]
    assert th["length_z"] == pytest.approx(np.percentile(np.abs(df["length_z"]), 95))  # p95 of |z|


def test_thresholds_yaml_loads(tmp_path):
    cfg = QCConfig.from_yaml(REPO / "configs" / "thresholds.yaml")
    assert set(cfg.thresholds) == set(THRESHOLD_KEYS)
    p = tmp_path / "t.yaml"
    p.write_text("signal: {idle_speed: 0.05}\ndefault_profile: a\nprofiles:\n  a: {thresholds: {jerk: 9.5}}\n"
                 "  b: {reference: {repo_id: x/y}, thresholds: {jerk: 1.5}}\n")
    assert QCConfig.from_yaml(p).thresholds["jerk"] == 9.5 and QCConfig.from_yaml(p).idle_speed == 0.05
    assert QCConfig.from_yaml(p, repo_id="x/y").thresholds["jerk"] == 1.5
    p.write_text("signal: {not_a_setting: 1}\n")
    with pytest.raises(ValueError):
        QCConfig.from_yaml(p)
