"""Rule checks on synthetic episodes (no dataset download)."""

import math

import numpy as np
import pytest

from demo_qc.checks import CHECKS, DatasetContext, QCConfig, body_joints, gripper_index, run_checks, runs
from demo_qc.schema import CHECK_NAMES, SCAN_COLUMNS, CheckResult
from demo_qc.testing import FakeVideo, make_episode

FPS = 30.0
OPEN, CLOSED = 100.0, 0.0
# Test thresholds only; real ones come from configs/thresholds.yaml (demo-qc calibrate).
THRESHOLDS = {
    "idle_share": 0.5, "idle_max_pause_s": 1.0, "jerk": 0.0, "regrasps": 0.0, "length_z": 2.0,
    "camera_frozen": 0.1, "camera_dark": 0.1, "tracking_err": 3.0, "joint_limit_share": 0.1,
}  # fmt: skip


def motion(duration_s=10.0, hold=None, closes=(), seed=0):
    """(T, 6) SO-101 state: five arm joints on smooth sines, gripper open except during `closes`.

    `hold=(a, b)` freezes the arm from a to b seconds and resumes where it stopped (no jump).
    """
    t = np.arange(int(round(duration_s * FPS)) + 1) / FPS
    t_eff = t.copy()
    if hold:
        a, b = hold
        t_eff = np.where(t < a, t, np.where(t < b, a, t - (b - a)))
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, 5)
    arm = 20 * np.sin(2 * np.pi * 0.2 * t_eff[:, None] + phase)
    grip = np.full(len(t), OPEN)
    for a, b in closes:
        grip[(t >= a) & (t < b)] = CLOSED
    return np.column_stack([arm, grip])


def setup(episodes, reference=None, **thresholds):
    cfg = QCConfig(thresholds={**THRESHOLDS, **thresholds})
    return DatasetContext.from_episodes(episodes, cfg, reference=reference), cfg


def test_joint_helpers_find_the_gripper():
    ep = make_episode(state=motion())
    assert gripper_index(ep) == 5
    assert body_joints(ep) == [0, 1, 2, 3, 4]


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]
    assert runs(np.array([], dtype=bool)) == []


def test_idle_flags_an_interior_pause_and_points_at_it():
    clean = make_episode(0, state=motion(seed=1))
    paused = make_episode(1, state=motion(hold=(4.0, 7.0), seed=1))
    ctx, cfg = setup([clean, paused])

    r = CHECKS["idle"](paused, ctx, cfg)
    assert isinstance(r, CheckResult) and r.column == "idle_share"
    assert r.flagged
    assert r.details["idle_max_pause_s"] == pytest.approx(3.0, abs=0.3)
    assert 5.0 < r.t_sec < 6.0  # middle of the 4-7 s pause
    assert "idle_max_pause_s" in SCAN_COLUMNS  # the second column it fills

    c = CHECKS["idle"](clean, ctx, cfg)
    assert not c.flagged
    assert c.details["idle_max_pause_s"] == 0.0


def test_idle_ignores_rest_at_the_start_and_end():
    state = motion(hold=(0.0, 2.0), seed=2)
    state[-60:] = state[-60]  # last 2 s still
    ep = make_episode(state=state)
    ctx, cfg = setup([ep], idle_share=1.0)
    r = CHECKS["idle"](ep, ctx, cfg)
    assert r.details["idle_max_pause_s"] == 0.0
    assert not r.flagged


def test_jerk_is_higher_for_shaky_motion_and_points_at_the_shake():
    clean = make_episode(0, state=motion(seed=3))
    shaky_state = motion(seed=3)
    window = slice(int(6 * FPS), int(7 * FPS))
    shaky_state[window, :5] += np.random.default_rng(0).normal(0, 2.0, (window.stop - window.start, 5))
    shaky = make_episode(1, state=shaky_state)
    ctx, cfg = setup([clean, shaky])

    smooth_score = CHECKS["jerk"](clean, ctx, cfg).score
    cfg.thresholds["jerk"] = smooth_score + 1.0  # one order of magnitude above the clean demo
    r, c = CHECKS["jerk"](shaky, ctx, cfg), CHECKS["jerk"](clean, ctx, cfg)
    assert r.score > smooth_score + 1.0 and r.flagged
    assert not c.flagged
    assert 5.8 <= r.t_sec <= 7.2
    assert r.details["severity"] > 1.0


def test_jerk_smoothing_damps_quantization_but_keeps_tremor():
    """Rounding to an encoder step (~0.08 units on SO-101) scores lower with smoothing than without,
    while a real 4 Hz or 8 Hz tremor of 0.5 units stays far above it (Shradha's table on #42)."""
    smooth = motion(seed=11)
    quantized = np.round(smooth / 0.08) * 0.08
    t = np.arange(len(smooth))[:, None] / FPS
    tremors = [smooth.copy(), smooth.copy()]
    for tr, hz in zip(tremors, (4.0, 8.0), strict=True):
        tr[:, :5] += 0.5 * np.sin(2 * np.pi * hz * t)
    eps = [make_episode(i, state=st) for i, st in enumerate((smooth, quantized, *tremors))]
    ctx, cfg = setup(eps, jerk=100.0)
    s, q, t4, t8 = (CHECKS["jerk"](e, ctx, cfg).score for e in eps)
    raw = QCConfig(thresholds=cfg.thresholds, jerk_smooth_s=0.0)
    assert q < CHECKS["jerk"](eps[1], ctx, raw).score - 0.5  # smoothing damps the quantization
    assert s < q < min(t4, t8) - 2.0  # log10 units: tremor is far above the encoder floor
    assert CHECKS["jerk"](eps[0], ctx, cfg).t_sec >= 0  # the trimmed window still has a worst moment


def test_jerk_on_a_still_episode_is_nan_and_not_flagged():
    ep = make_episode(state=np.zeros((300, 6)))
    ctx, cfg = setup([ep])
    r = CHECKS["jerk"](ep, ctx, cfg)
    assert math.isnan(r.score) and not r.flagged and math.isnan(r.t_sec)


def test_regrasp_counts_closes_beyond_the_task_typical():
    once = [make_episode(i, state=motion(closes=[(3.0, 5.0)], seed=i)) for i in range(4)]
    twice = make_episode(9, state=motion(closes=[(3.0, 4.0), (6.0, 8.0)], seed=9))
    ctx, cfg = setup([*once, twice])
    assert ctx.typical_closes_by_task["Pick up the cube"] == 1

    r = CHECKS["regrasp"](twice, ctx, cfg)
    assert r.column == "regrasps"
    assert r.score == 1.0 and r.flagged
    assert r.details["closes"] == 2
    assert r.t_sec == pytest.approx(6.0, abs=0.3)  # the second close is the re-grasp

    ok = CHECKS["regrasp"](once[0], ctx, cfg)
    assert ok.score == 0.0 and not ok.flagged and math.isnan(ok.t_sec)


def test_regrasp_without_a_gripper_is_nan():
    ep = make_episode(state=np.random.default_rng(0).normal(size=(100, 3)))
    ctx, cfg = setup([ep])
    r = CHECKS["regrasp"](ep, ctx, cfg)
    assert math.isnan(r.score) and not r.flagged


def test_length_flags_an_episode_far_longer_than_its_task():
    normal = [make_episode(i, duration_s=10.0, state=motion(10.0, seed=i)) for i in range(5)]
    long = make_episode(5, duration_s=30.0, state=motion(30.0, seed=5))
    ctx, cfg = setup([*normal, long])

    r = CHECKS["length"](long, ctx, cfg)
    assert r.column == "length_z"
    assert r.score > 2.0 and r.flagged
    assert math.isnan(r.t_sec)  # no single worst moment
    assert not CHECKS["length"](normal[0], ctx, cfg).flagged


def test_length_needs_three_episodes_of_the_task():
    eps = [make_episode(0, duration_s=5.0), make_episode(1, duration_s=50.0)]
    ctx, cfg = setup(eps)
    assert CHECKS["length"](eps[1], ctx, cfg).score == 0.0


def test_length_statistics_come_from_the_reference_set():
    human = [make_episode(i, duration_s=10.0 + i * 0.1) for i in range(5)]
    long = make_episode(9, duration_s=20.0)
    ctx, cfg = setup([*human, long], reference=human)
    assert ctx.length_by_task["Pick up the cube"][2] == 5
    assert CHECKS["length"](long, ctx, cfg).flagged


def test_run_checks_returns_every_check_in_contract_order():
    eps = [make_episode(i, state=motion(seed=i)) for i in range(3)]
    ctx, cfg = setup(eps, jerk=10.0)
    results = run_checks(eps[0], ctx, cfg)
    assert list(results) == [n for n in CHECK_NAMES if n in CHECKS]
    for name, r in results.items():
        assert r.name == name
        assert "severity" in r.details
    assert "jerk" not in run_checks(eps[0], ctx, cfg, skip=["jerk"])


def test_a_missing_threshold_is_an_error_not_a_default():
    ep = make_episode(state=motion())
    ctx = DatasetContext.from_episodes([ep])
    with pytest.raises(KeyError, match="calibrate"):
        CHECKS["idle"](ep, ctx, QCConfig())


# --- camera, tracking, limits (#12) -----------------------------------------------------------


def frame(value):
    return np.full((48, 64, 3), value, dtype=np.uint8)


def camera_result(pixel=None, cameras=None):
    video = FakeVideo({0: 10.0}, fps=FPS, pixel=pixel, **({"cameras": cameras} if cameras else {}))
    ep = make_episode(0, state=motion(seed=4), video=video)
    ctx, cfg = setup([ep])
    return CHECKS["camera"](ep, ctx, cfg)


def test_camera_passes_a_live_bright_video():
    r = camera_result()
    assert r.column == "camera_frozen"
    assert r.score == 0.0 and r.details["camera_dark"] == 0.0
    assert not r.flagged and math.isnan(r.t_sec)


def test_camera_flags_a_video_that_freezes_while_the_arm_moves():
    r = camera_result(pixel=lambda ep, i: frame(100) if i >= 150 else frame(40 + i % 50))
    assert r.score > 0.3 and r.flagged
    assert r.details["camera_dark"] == 0.0
    assert 5.0 <= r.t_sec <= 7.0  # frozen from 5 s on


def test_camera_flags_a_dark_video_in_its_second_column():
    r = camera_result(pixel=lambda ep, i: frame(2 + i % 20))
    assert r.details["camera_dark"] == 1.0 and r.flagged
    assert r.score == 0.0  # dark, but not frozen
    assert "camera_dark" in SCAN_COLUMNS


def test_camera_worst_moment_is_when_it_goes_black():
    r = camera_result(pixel=lambda ep, i: frame(0) if i >= 150 else frame(40 + i % 50))  # black from 5 s
    assert r.flagged and r.details["camera_dark"] > 0.3 and r.score > 0.3
    assert 5.0 <= r.t_sec < 6.0  # the first dark sample (5.45 s), not the first frozen one (6.36 s)


def test_camera_does_not_flag_a_video_it_cannot_read():
    r = camera_result(cameras=("observation.images.wrist",))  # the episode asks for 'front'
    assert math.isnan(r.score) and math.isnan(r.details["camera_dark"]) and math.isnan(r.t_sec)
    assert not r.flagged  # a read error (often the network) is not a camera fault
    assert r.details["cameras"]["front"]["error"].startswith("KeyError: ") and r.details["unreadable"] == 1


def test_camera_scores_the_cameras_it_can_read():
    video = FakeVideo({0: 10.0}, fps=FPS, pixel=lambda ep, i: frame(100) if i >= 150 else frame(40 + i % 50))
    ep = make_episode(0, state=motion(seed=4), video=video)
    ep.camera_keys = ["observation.images.front", "observation.images.wrist"]  # the video has no wrist
    ctx, cfg = setup([ep])
    r = CHECKS["camera"](ep, ctx, cfg)
    assert r.flagged and r.score > 0.3  # the front camera still freezes at 5 s
    assert r.details["unreadable"] == 1 and "error" in r.details["cameras"]["wrist"]


def test_camera_without_video_is_nan():
    ep = make_episode(state=motion())
    ctx, cfg = setup([ep])
    r = CHECKS["camera"](ep, ctx, cfg)
    assert math.isnan(r.score) and math.isnan(r.details["camera_dark"]) and not r.flagged


def test_tracking_flags_a_follower_that_misses_its_command():
    state = motion(seed=5)
    clean = make_episode(0, state=state)
    action = np.vstack([state[1:], state[-1:]])
    window = slice(int(4 * FPS), int(6 * FPS))
    action[window, :5] += 20.0  # commanded 20 units away from where the arm went
    faulty = make_episode(1, state=state, action=action)
    ctx, cfg = setup([clean, faulty])

    c, r = CHECKS["tracking"](clean, ctx, cfg), CHECKS["tracking"](faulty, ctx, cfg)
    assert c.score == pytest.approx(0.0, abs=1e-9) and not c.flagged
    assert r.column == "tracking_err" and r.score > 3.0 and r.flagged
    assert 3.8 <= r.t_sec <= 6.2


def test_limits_flag_time_spent_at_a_joint_limit():
    state = motion(seed=6)
    state[int(4 * FPS) : int(7 * FPS), 0] = 99.0
    ep = make_episode(0, state=state)
    cfg = QCConfig(thresholds=dict(THRESHOLDS), joint_limits={n: (-100.0, 100.0) for n in ep.joint_names})
    ctx = DatasetContext.from_episodes([ep], cfg)
    r = CHECKS["limits"](ep, ctx, cfg)
    assert r.column == "joint_limit_share"
    assert r.score == pytest.approx(0.3, abs=0.05) and r.flagged
    assert r.t_sec == pytest.approx(5.5, abs=0.2)
    assert r.details["worst_joint"] == "shoulder_pan"


def test_limits_skip_the_stop_the_arm_rests_on():
    state = motion(seed=7)
    state[:, 1] = -99.0  # shoulder_lift folded against its stop the whole time
    ep = make_episode(0, state=state)
    cfg = QCConfig(thresholds=dict(THRESHOLDS), joint_limits={n: (-100.0, 100.0) for n in ep.joint_names})
    ctx = DatasetContext.from_episodes([ep], cfg)
    assert ctx.rest_at_lo[1]
    r = CHECKS["limits"](ep, ctx, cfg)
    assert r.score == 0.0 and not r.flagged


def test_configured_limits_never_narrower_than_the_data():
    ep = make_episode(state=motion(seed=8))
    cfg = QCConfig(thresholds=dict(THRESHOLDS), joint_limits={"shoulder_pan": (-5.0, 5.0)})
    ctx = DatasetContext.from_episodes([ep], cfg)
    assert ctx.limit_lo[0] <= ep.state[:, 0].min() and ctx.limit_hi[0] >= ep.state[:, 0].max()
