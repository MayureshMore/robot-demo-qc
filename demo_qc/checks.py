"""Rule-based quality checks, one function per check.

Every check has the signature ``check(ep, ctx, cfg) -> CheckResult`` and returns

* ``score``     the headline metric (the scan-CSV column named in ``CheckResult.column``),
* ``severity``  score relative to its threshold (1 = at threshold), so checks are comparable,
* ``flagged``   whether the score is above its threshold,
* ``t_sec``     the episode time of the worst moment (used to cut the issue clip),
* ``details``   extra numbers for the report.

Thresholds are not in this file. They live in ``configs/thresholds.yaml``: each one is the
95th percentile of that score on human demos (``demo-qc calibrate``), with a floor where the
percentile can be degenerate (for example 0 frozen frames). `QCConfig.from_yaml` loads them.
How a signal is computed (idle speed, gripper hysteresis, camera sampling) lives in the same
file under ``signal``.
"""

from __future__ import annotations

import datetime as _dt
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .load import Episode, resolve_camera

# Calibrated joint ranges for robots whose LeRobot calibration maps body joints to [-100, 100]
# and the gripper to [0, 100]. Limits are widened to the observed extremes when data goes past
# them, so a wrong table entry cannot produce false "near limit" flags.
ROBOT_JOINT_LIMITS: dict[str, tuple[float, float, float, float]] = {
    "so100_follower": (-100.0, 100.0, 0.0, 100.0),
    "so101_follower": (-100.0, 100.0, 0.0, 100.0),
    "so-101": (-100.0, 100.0, 0.0, 100.0),
    "so101": (-100.0, 100.0, 0.0, 100.0),
    "so100": (-100.0, 100.0, 0.0, 100.0),
}

# Thresholded scores, keyed by their scan-CSV column. `flag when score > threshold`.
THRESHOLD_KEYS = (
    "idle_share", "idle_max_pause_s", "jerk", "regrasps", "length_z",
    "camera_frozen", "camera_dark", "tracking_err", "joint_limit_share",
)

# Used only when no thresholds file is given. `demo-qc calibrate` writes real values to the YAML.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "idle_share": 0.35, "idle_max_pause_s": 1.0, "jerk": 4.08, "regrasps": 0.0, "length_z": 2.0,
    "camera_frozen": 0.1, "camera_dark": 0.1, "tracking_err": 3.75, "joint_limit_share": 0.22,
}

# Lowest allowed threshold per score, applied after the percentile.
DEFAULT_FLOORS: dict[str, float] = {
    "idle_share": 0.10, "idle_max_pause_s": 1.0, "jerk": -np.inf, "regrasps": 0.0, "length_z": 2.0,
    "camera_frozen": 0.10, "camera_dark": 0.10, "tracking_err": 0.0, "joint_limit_share": 0.05,
}


@dataclass
class QCConfig:
    """How signals are computed (`signal` in the YAML) plus the thresholds of one profile."""

    # Idle: a frame is idle when no arm joint moves faster than `idle_speed` joint ranges per
    # second (velocity smoothed over `smooth_s`); a pause is an idle run >= `pause_min_s`.
    idle_speed: float = 0.03
    smooth_s: float = 0.25
    pause_min_s: float = 1.0
    # Gripper hysteresis as a share of the commanded gripper's p5..p95 span. "Open" is low on
    # purpose: releasing an object is a small, brief opening.
    gripper_open_frac: float = 0.35
    gripper_closed_frac: float = 0.2
    gripper_min_hold_s: float = 0.15
    # Camera sampling and what counts as frozen / dark.
    camera_sample_fps: float = 2.0
    camera_max_samples: int = 12
    camera_max_side: int = 160
    frozen_pixel_diff: float = 0.6
    frozen_motion: float = 0.02
    dark_brightness: float = 25.0
    cameras: Sequence[str] | None = None
    # Tracking: compare action[t] with state[t + lag].
    tracking_lag: int = 1
    # Joint limits: within this share of the range from a limit = "near limit".
    limit_margin_frac: float = 0.03
    joint_limits: dict[str, tuple[float, float]] | None = None
    # Thresholds (flag when score > threshold) and where they came from.
    thresholds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    profile: str = "builtin"

    @classmethod
    def from_yaml(cls, path: str | Path, profile: str | None = None, repo_id: str | None = None) -> "QCConfig":
        """Load signal settings and one threshold profile.

        Profile choice: `profile` if given, else the profile whose reference dataset is
        `repo_id`, else `default_profile`.
        """
        import yaml

        doc = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cls()
        names = {f.name for f in fields(cls)}
        for key, value in (doc.get("signal") or {}).items():
            if key not in names or key in ("thresholds", "profile"):
                raise ValueError(f"Unknown signal setting {key!r} in {path}")
            setattr(cfg, key, value)
        profiles = doc.get("profiles") or {}
        explicit = profile is not None
        if profile is None and repo_id:
            profile = next((n for n, p in profiles.items() if (p.get("reference") or {}).get("repo_id") == repo_id), None)
        profile = profile or doc.get("default_profile")
        if profile and profile not in profiles and not explicit:
            profile = None  # default profile not calibrated yet: keep the built-in thresholds
        if profile:
            if profile not in profiles:
                raise ValueError(f"Profile {profile!r} not in {path}; available: {list(profiles)}")
            th = profiles[profile].get("thresholds") or {}
            unknown = set(th) - set(THRESHOLD_KEYS)
            if unknown:
                raise ValueError(f"Unknown thresholds in profile {profile!r}: {sorted(unknown)}")
            cfg.thresholds.update({k: float(v) for k, v in th.items()})
            cfg.profile = profile
        return cfg

    def signal_dict(self) -> dict:
        d = asdict(self)
        d.pop("thresholds")
        d.pop("profile")
        return d


@dataclass
class CheckResult:
    name: str
    column: str  # scan-CSV column holding `score`
    score: float
    severity: float
    flagged: bool
    t_sec: float = float("nan")
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _ratio(score: float, threshold: float) -> float:
    if not np.isfinite(score):
        return float("nan")
    if threshold <= 0:
        return float("inf") if score > threshold else 0.0
    return float(score / threshold)


# ---------------------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------------------


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding."""
    if window <= 1 or len(x) < 2:
        return x
    window = min(window, len(x))
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    xp = np.pad(x, [(pad_l, pad_r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    kernel = np.ones(window) / window
    if x.ndim == 1:
        return np.convolve(xp, kernel, mode="valid")
    return np.stack([np.convolve(xp[:, j], kernel, mode="valid") for j in range(x.shape[1])], axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of consecutive True values."""
    if mask.size == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def normalized_speed(ep: Episode, ctx: "DatasetContext", cfg: QCConfig) -> np.ndarray:
    """Per-frame max |velocity| over arm joints, in joint ranges per second."""
    b = ep.body_joints
    if ep.length < 2 or not b:
        return np.zeros(ep.length)
    pos = ep.state[:, b] / ctx.joint_scale[b]
    pos = moving_average(pos, max(1, int(round(cfg.smooth_s * ep.fps))))
    vel = np.gradient(pos, 1.0 / ep.fps, axis=0)
    return np.abs(vel).max(axis=1)


def active_window(ep: Episode, ctx: "DatasetContext", cfg: QCConfig) -> tuple[int, int]:
    """[start, stop) between the first and last frame where the arm moves."""
    idx = np.flatnonzero(normalized_speed(ep, ctx, cfg) >= cfg.idle_speed)
    if idx.size == 0:
        return 0, 0
    return int(idx[0]), int(idx[-1]) + 1


def gripper_close_events(ep: Episode, ctx: "DatasetContext", cfg: QCConfig) -> tuple[int, list[float]]:
    """Number of open -> closed transitions of the commanded gripper, and their times (s)."""
    g = ep.gripper_index
    if g is None or ep.length == 0:
        return 0, []
    lo, hi = ctx.gripper_closed_level, ctx.gripper_open_level
    sig = moving_average(ep.action[:, g], max(1, int(round(0.1 * ep.fps))))
    min_hold = max(1, int(round(cfg.gripper_min_hold_s * ep.fps)))
    state, candidate, count = None, None, 0
    closes, times = 0, []
    for t, v in enumerate(sig):
        s = "open" if v >= hi else "closed" if v <= lo else None
        if s is None:
            continue
        if s == state:
            candidate, count = None, 0
            continue
        if s == candidate:
            count += 1
        else:
            candidate, count = s, 1
        if count >= min_hold:
            if state == "open" and s == "closed":
                closes += 1
                times.append((t - min_hold + 1) / ep.fps)
            state, candidate, count = s, None, 0
    return closes, times


def jerk_profile(ep: Episode, ctx: "DatasetContext", cfg: QCConfig) -> tuple[float, float]:
    """(log10 mean squared jerk of range-normalized arm joints over the motion, time of peak jerk)."""
    a, b = active_window(ep, ctx, cfg)
    joints = ep.body_joints
    if b - a < 8 or not joints:
        return float("nan"), float("nan")
    pos = ep.state[a:b, joints] / ctx.joint_scale[joints]
    dt = 1.0 / ep.fps
    jerk = np.gradient(np.gradient(np.gradient(pos, dt, axis=0), dt, axis=0), dt, axis=0)
    sq = np.sum(jerk**2, axis=1)
    peak = int(np.argmax(moving_average(sq, max(1, int(round(0.2 * ep.fps))))))
    return float(np.log10(np.mean(sq) + 1e-12)), (a + peak) / ep.fps


def tracking_profile(ep: Episode, ctx: "DatasetContext", cfg: QCConfig) -> tuple[float, float, dict]:
    """(mean |action[t] - state[t+lag]| over arm joints as % of range, time of peak error, details)."""
    lag = cfg.tracking_lag
    joints = ep.body_joints
    a, b = active_window(ep, ctx, cfg)
    b = min(b, ep.length - lag)
    if b - a < 2 or not joints:
        return float("nan"), float("nan"), {}
    err = np.abs(ep.action[a:b, joints] - ep.state[a + lag : b + lag, joints]) / ctx.joint_scale[joints]
    per_joint = err.mean(axis=0) * 100
    worst = int(np.argmax(per_joint))
    peak = int(np.argmax(moving_average(err.max(axis=1), max(1, int(round(0.2 * ep.fps))))))
    return float(err.mean() * 100), (a + peak) / ep.fps, {
        "p95_pct": round(float(np.percentile(err.max(axis=1), 95) * 100), 2),
        "worst_joint": ep.joint_names[joints[worst]],
        "worst_joint_pct": round(float(per_joint[worst]), 2),
    }


# ---------------------------------------------------------------------------------------
# Dataset context
# ---------------------------------------------------------------------------------------


@dataclass
class DatasetContext:
    """Dataset-level numbers the checks need (not thresholds): joint ranges, limits, gripper
    levels, per-task length statistics and the typical number of gripper closes per task."""

    fps: float
    joint_names: list[str]
    joint_scale: np.ndarray
    limit_lo: np.ndarray
    limit_hi: np.ndarray
    rest_at_lo: np.ndarray
    rest_at_hi: np.ndarray
    gripper_closed_level: float
    gripper_open_level: float
    length_by_task: dict[str, tuple[float, float, int]]
    typical_closes_by_task: dict[str, int]

    @classmethod
    def from_episodes(
        cls,
        episodes: Iterable[Episode],
        cfg: QCConfig | None = None,
        robot_type: str | None = None,
        reference: Iterable[Episode] | None = None,
    ) -> "DatasetContext":
        """Joint ranges, limits and gripper levels use every episode. Per-task lengths and the
        typical close count use `reference` when given (e.g. only the human demos)."""
        cfg = cfg or QCConfig()
        eps = list(episodes)
        if not eps:
            raise ValueError("No episodes.")
        ref = list(reference) if reference is not None else eps
        if not ref:
            raise ValueError("Reference set is empty.")
        names = eps[0].joint_names
        state = np.concatenate([e.state for e in eps])
        action = np.concatenate([e.action for e in eps])
        scale = np.maximum(np.percentile(state, 99.5, axis=0) - np.percentile(state, 0.5, axis=0), 1e-6)

        obs_lo, obs_hi = state.min(axis=0), state.max(axis=0)
        lim_lo, lim_hi = obs_lo.copy(), obs_hi.copy()
        table = ROBOT_JOINT_LIMITS.get((robot_type or "").lower())
        g_idx = eps[0].gripper_index
        for j, name in enumerate(names):
            if cfg.joint_limits and name in cfg.joint_limits:
                lim_lo[j], lim_hi[j] = cfg.joint_limits[name]
            elif table is not None:
                lim_lo[j], lim_hi[j] = (table[2], table[3]) if j == g_idx else (table[0], table[1])
        lim_lo = np.minimum(lim_lo, obs_lo)
        lim_hi = np.maximum(lim_hi, obs_hi)
        # Many arms rest folded against hard stops (SO-101: shoulder_lift ~-99, elbow ~+99).
        # Sitting at the stop you rest on is not a strained pose, so that side is not counted.
        rest = np.median(np.stack([e.state[0] for e in eps]), axis=0)
        margin = cfg.limit_margin_frac * (lim_hi - lim_lo)

        if g_idx is not None:
            g = action[:, g_idx]
            g_lo, g_hi = np.percentile(g, 5), np.percentile(g, 95)
            span = max(g_hi - g_lo, 1e-6)
            closed_level, open_level = g_lo + cfg.gripper_closed_frac * span, g_lo + cfg.gripper_open_frac * span
        else:
            closed_level = open_level = float("nan")

        ctx = cls(eps[0].fps, list(names), scale, lim_lo, lim_hi, rest <= lim_lo + margin, rest >= lim_hi - margin,
                  float(closed_level), float(open_level), {}, {})
        by_task: dict[str, list[Episode]] = {}
        for e in ref:
            by_task.setdefault(e.task, []).append(e)
        ref_tasks = set(by_task)
        for e in eps:  # tasks missing from the reference fall back to all their episodes
            if e.task not in ref_tasks:
                by_task.setdefault(e.task, []).append(e)
        for task, group in by_task.items():
            lengths = np.array([e.length for e in group], dtype=float)
            ctx.length_by_task[task] = (float(lengths.mean()), float(lengths.std()), len(group))
            if g_idx is not None:
                counts = Counter(gripper_close_events(e, ctx, cfg)[0] for e in group)
                # Most common count; ties go to the larger count (benefit of the doubt).
                ctx.typical_closes_by_task[task] = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return ctx


# ---------------------------------------------------------------------------------------
# The seven checks
# ---------------------------------------------------------------------------------------


def check_idle_time(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Share of frames where the arm is (nearly) still, plus the longest pause inside the motion."""
    speed = normalized_speed(ep, ctx, cfg)
    idle = speed < cfg.idle_speed
    share = float(idle.mean()) if idle.size else 0.0
    min_len = int(round(cfg.pause_min_s * ep.fps))
    all_runs = runs(idle)
    pauses = [(a, b) for a, b in all_runs if b - a >= min_len]
    # Pauses touching the start or end are getting ready / finishing; hesitation is in the middle.
    interior = [(a, b) for a, b in pauses if a > 0 and b < ep.length]
    longest = max(interior, key=lambda ab: ab[1] - ab[0], default=None)
    longest_s = (longest[1] - longest[0]) / ep.fps if longest else 0.0
    th_share, th_pause = cfg.thresholds["idle_share"], cfg.thresholds["idle_max_pause_s"]
    flagged = share > th_share or longest_s > th_pause
    anchor = longest or max(all_runs, key=lambda ab: ab[1] - ab[0], default=None)
    t = (anchor[0] + anchor[1]) / 2 / ep.fps if anchor else float("nan")
    lead = (pauses[0][1] / ep.fps) if pauses and pauses[0][0] == 0 else 0.0
    trail = ((ep.length - pauses[-1][0]) / ep.fps) if pauses and pauses[-1][1] == ep.length else 0.0
    return CheckResult(
        "idle", "idle_share", share, max(_ratio(share, th_share), _ratio(longest_s, th_pause)), flagged, t,
        {"idle_max_pause_s": round(longest_s, 2), "pauses_over_min": len(interior),
         "idle_at_start_s": round(lead, 2), "idle_at_end_s": round(trail, 2)},
    )


def check_jerkiness(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """log10 mean squared jerk (3rd derivative) of range-normalized joint positions."""
    score, t = jerk_profile(ep, ctx, cfg)
    th = cfg.thresholds["jerk"]
    if not np.isfinite(score):
        return CheckResult("jerk", "jerk", score, float("nan"), False, t, {"note": "too short to measure"})
    # Score is a log, so the ratio of the underlying mean squared jerks is 10 ** (score - th).
    return CheckResult("jerk", "jerk", score, float(10 ** (score - th)), score > th, t)


def check_regrasps(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Gripper close events beyond the typical count for the task (the first extra close is the worst moment)."""
    if ep.gripper_index is None:
        return CheckResult("regrasp", "regrasps", float("nan"), float("nan"), False, details={"note": "no gripper"})
    closes, times = gripper_close_events(ep, ctx, cfg)
    typical = ctx.typical_closes_by_task.get(ep.task, closes)
    extra = max(0, closes - typical)
    th = cfg.thresholds["regrasps"]
    t = times[typical] if extra > 0 and typical < len(times) else float("nan")
    return CheckResult(
        "regrasp", "regrasps", float(extra), extra / (th + 1), extra > th, t,
        {"closes": closes, "typical_closes": typical, "close_times_s": [round(x, 1) for x in times]},
    )


def check_length_outlier(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """z-score of episode length among episodes of the same task (worst moment: the last frame)."""
    mean, std, n = ctx.length_by_task.get(ep.task, (float(ep.length), 0.0, 1))
    z = (ep.length - mean) / std if std > 0 and n >= 3 else 0.0
    th = cfg.thresholds["length_z"]
    return CheckResult(
        "length", "length_z", float(z), _ratio(abs(z), th), abs(z) > th, (ep.length - 1) / ep.fps,
        {"length": ep.length, "duration_s": round(ep.duration, 2), "task_mean_frames": round(mean, 1)},
    )


def check_camera(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Frozen (no pixel change while the arm moves) or dark frames; worst camera wins.

    `score` is the frozen share; the dark share is in details["camera_dark"].
    """
    nan = float("nan")
    if ep.video is None or not ep.camera_keys:
        return CheckResult("camera", "camera_frozen", nan, nan, False, details={"note": "no video", "camera_dark": nan})
    cams = [resolve_camera(c, ep.camera_keys) for c in cfg.cameras] if cfg.cameras else ep.camera_keys
    th_f, th_d = cfg.thresholds["camera_frozen"], cfg.thresholds["camera_dark"]
    per_cam: dict = {}
    worst = {"frozen": 0.0, "dark": 0.0, "sev": 0.0, "t": nan}
    for cam in cams:
        local = ep.video.is_local(ep.index, cam)
        n = int(np.clip(ep.duration * cfg.camera_sample_fps, 3, 600)) if local else cfg.camera_max_samples
        times = ep.frame_times(n)
        short = cam.split(".")[-1]
        try:
            frames = ep.frames(times, camera=cam, max_side=cfg.camera_max_side)
        except Exception as exc:  # an unreadable video is itself a camera problem
            per_cam[short] = {"error": str(exc)[:200]}
            worst.update(frozen=1.0, sev=np.inf, t=0.0)
            continue
        grey = np.stack([f.astype(np.float32).mean(axis=2) for f in frames])
        brightness = grey.mean(axis=(1, 2))
        diffs = np.abs(np.diff(grey, axis=0)).mean(axis=(1, 2))
        idx = np.clip(np.round(times * ep.fps).astype(int), 0, ep.length - 1)
        pos = ep.state[idx][:, ep.body_joints] / ctx.joint_scale[ep.body_joints]
        moved = np.abs(np.diff(pos, axis=0)).max(axis=1) > cfg.frozen_motion
        frozen = (diffs < cfg.frozen_pixel_diff) & moved
        dark = brightness < cfg.dark_brightness
        frozen_share = float(frozen.sum() / max(moved.sum(), 1))
        dark_share = float(dark.mean())
        per_cam[short] = {"frozen": round(frozen_share, 3), "dark": round(dark_share, 3),
                          "brightness": round(float(brightness.mean()), 1), "samples": len(frames)}
        sev = max(_ratio(frozen_share, th_f), _ratio(dark_share, th_d))
        if frozen.any() or dark.any():
            t = float(times[np.flatnonzero(frozen)[0] + 1]) if frozen.any() else float(times[np.flatnonzero(dark)[0]])
            if sev >= worst["sev"]:
                worst.update(sev=sev, t=t)
        worst["sev"] = max(worst["sev"], sev)
        worst["frozen"] = max(worst["frozen"], frozen_share)
        worst["dark"] = max(worst["dark"], dark_share)
    flagged = worst["frozen"] > th_f or worst["dark"] > th_d
    return CheckResult("camera", "camera_frozen", worst["frozen"], worst["sev"], flagged, worst["t"],
                       {"camera_dark": worst["dark"], "cameras": per_cam})


def check_tracking_error(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Gap between the commanded action and the next measured state."""
    score, t, details = tracking_profile(ep, ctx, cfg)
    th = cfg.thresholds["tracking_err"]
    if not np.isfinite(score):
        return CheckResult("tracking", "tracking_err", score, float("nan"), False, t, {"note": "too short to measure"})
    return CheckResult("tracking", "tracking_err", score, _ratio(score, th), score > th, t, details)


def check_joint_limits(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Share of moving frames where some arm joint is within the margin of a limit."""
    a, b = active_window(ep, ctx, cfg)
    joints = ep.body_joints
    if b - a < 1 or not joints:
        return CheckResult("limits", "joint_limit_share", 0.0, 0.0, False, details={"note": "no motion"})
    pos = ep.state[a:b, joints]
    lo, hi = ctx.limit_lo[joints], ctx.limit_hi[joints]
    margin = cfg.limit_margin_frac * (hi - lo)
    near = ((pos <= lo + margin) & ~ctx.rest_at_lo[joints]) | ((pos >= hi - margin) & ~ctx.rest_at_hi[joints])
    any_near = near.any(axis=1)
    share = float(any_near.mean())
    longest = max(runs(any_near), key=lambda ab: ab[1] - ab[0], default=None)
    t = (a + (longest[0] + longest[1]) / 2) / ep.fps if longest else float("nan")
    per_joint = near.mean(axis=0)
    worst = int(np.argmax(per_joint))
    th = cfg.thresholds["joint_limit_share"]
    return CheckResult("limits", "joint_limit_share", share, _ratio(share, th), share > th, t,
                       {"worst_joint": ep.joint_names[joints[worst]], "worst_joint_share": round(float(per_joint[worst]), 3)})


CHECKS: dict[str, Callable[[Episode, DatasetContext, QCConfig], CheckResult]] = {
    "idle": check_idle_time,
    "jerk": check_jerkiness,
    "regrasp": check_regrasps,
    "length": check_length_outlier,
    "camera": check_camera,
    "tracking": check_tracking_error,
    "limits": check_joint_limits,
}

CHECK_LABELS = {
    "idle": "Idle time",
    "jerk": "Jerkiness",
    "regrasp": "Re-grasps",
    "length": "Length outlier",
    "camera": "Frozen/dark camera",
    "tracking": "Tracking error",
    "limits": "Joint limits",
}


def run_checks(ep: Episode, ctx: DatasetContext, cfg: QCConfig | None = None,
               skip: Iterable[str] = ()) -> dict[str, CheckResult]:
    cfg = cfg or QCConfig()
    skip = set(skip)
    return {name: fn(ep, ctx, cfg) for name, fn in CHECKS.items() if name not in skip}


def qc_score(results: dict[str, CheckResult]) -> float:
    """0-100: 100 = every check far below threshold, 50 = on average at threshold."""
    sev = [2.0 if r.severity == np.inf else min(max(r.severity, 0.0), 2.0)
           for r in results.values() if np.isfinite(r.severity) or r.severity == np.inf]
    if not sev:
        return float("nan")
    return float(round(100.0 * (1.0 - np.mean(sev) / 2.0), 1))


def worst_moment(results: dict[str, CheckResult]) -> float:
    """Time of the worst moment of the most severe flagged check (or of the most severe check)."""
    pool = [r for r in results.values() if r.flagged and np.isfinite(r.t_sec)] or \
           [r for r in results.values() if np.isfinite(r.t_sec) and np.isfinite(r.severity)]
    if not pool:
        return float("nan")
    return float(max(pool, key=lambda r: r.severity).t_sec)


# ---------------------------------------------------------------------------------------
# Scan CSV (interface contract: the first columns are fixed; new columns go at the end)
# ---------------------------------------------------------------------------------------

SCAN_COLUMNS = [
    "dataset", "episode_index", "task", "source", "length_s",
    "idle_share", "idle_max_pause_s", "jerk", "regrasps", "length_z", "camera_frozen", "camera_dark",
    "tracking_err", "joint_limit_share", "flags", "worst_t_sec",
    "judge_setup", "judge_verdict", "judge_reason", "label", "scanned_at", "tool_commit",
]


def episode_source(info: dict) -> str:
    pol = info.get("policy_type")
    if not pol or pol == "teleoperated":
        return "human"
    return f"policy:{pol}"


def _r(x, nd=4):
    try:
        return round(float(x), nd) if x is not None and np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def episode_row(ep: Episode, results: dict[str, CheckResult], dataset: str, scanned_at: str, commit: str) -> dict:
    """One scan-CSV row: the contract columns first, then extras."""
    g = results.get
    idle, cam = g("idle"), g("camera")
    row = {
        "dataset": dataset,
        "episode_index": ep.index,
        "task": ep.task,
        "source": episode_source(ep.info),
        "length_s": round(ep.duration, 2),
        "idle_share": _r(idle.score) if idle else np.nan,
        "idle_max_pause_s": idle.details.get("idle_max_pause_s") if idle else np.nan,
        "jerk": _r(g("jerk").score) if g("jerk") else np.nan,
        "regrasps": _r(g("regrasp").score, 0) if g("regrasp") else np.nan,
        "length_z": _r(g("length").score, 3) if g("length") else np.nan,
        "camera_frozen": _r(cam.score, 3) if cam else np.nan,
        "camera_dark": _r(cam.details.get("camera_dark"), 3) if cam else np.nan,
        "tracking_err": _r(g("tracking").score, 3) if g("tracking") else np.nan,
        "joint_limit_share": _r(g("limits").score, 3) if g("limits") else np.nan,
        "flags": ";".join(n for n, r in results.items() if r.flagged),
        "worst_t_sec": _r(worst_moment(results), 2),
        "judge_setup": "", "judge_verdict": "", "judge_reason": "",
        "label": ep.info.get("success_class", "") or "",
        "scanned_at": scanned_at,
        "tool_commit": commit,
    }
    # Extras (after the contract columns).
    row["qc_score"] = qc_score(results)
    row["n_flags"] = sum(r.flagged for r in results.values())
    for name, r in results.items():
        row[f"{name}_flag"] = bool(r.flagged)
        row[f"{name}_severity"] = np.inf if r.severity == np.inf else _r(r.severity, 3)
        row[f"{name}_t_sec"] = _r(r.t_sec, 2)
    if g("regrasp"):
        row["gripper_closes"] = g("regrasp").details.get("closes")
    if g("tracking"):
        row["tracking_worst_joint"] = g("tracking").details.get("worst_joint", "")
    if g("limits"):
        row["limits_worst_joint"] = g("limits").details.get("worst_joint", "")
    if cam:
        row["camera_details"] = repr(cam.details.get("cameras", cam.details.get("note", "")))
    for key in ("policy_type", "success_class", "success"):
        if key in ep.info:
            row[key] = ep.info[key]
    return row


def scan_episodes(
    episodes: Sequence[Episode],
    ctx: DatasetContext,
    cfg: QCConfig | None = None,
    skip: Iterable[str] = (),
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
    dataset: str = "",
):
    """Run every check on every episode. Returns a pandas DataFrame in the scan-CSV schema."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor

    from .provenance import tool_commit

    cfg = cfg or QCConfig()
    skip = tuple(skip)
    scanned_at = _dt.datetime.now().isoformat(timespec="seconds")
    commit = tool_commit()

    def work(ep: Episode) -> dict:
        return episode_row(ep, run_checks(ep, ctx, cfg, skip), dataset, scanned_at, commit)

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, row in enumerate(pool.map(work, episodes), 1):
            rows.append(row)
            if progress:
                progress(i, len(episodes))
    df = pd.DataFrame(rows)
    extras = [c for c in df.columns if c not in SCAN_COLUMNS]
    return df[SCAN_COLUMNS + extras].sort_values("episode_index").reset_index(drop=True)


def read_scan(path: str | Path):
    """Read a scan CSV with the right dtypes (flags as bool, empty strings kept)."""
    import pandas as pd

    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for c in df.columns:
        if c.endswith("_flag"):
            df[c] = df[c].astype(str).str.lower().eq("true")
    for c in ("flags", "judge_setup", "judge_verdict", "judge_reason", "label", "task", "source"):
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    df["episode_index"] = df["episode_index"].astype(int)
    if "n_flags" not in df.columns:
        df["n_flags"] = df["flags"].map(lambda s: len([x for x in s.split(";") if x]))
    return df


# ---------------------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------------------


def calibrate(df, percentile: float = 95.0, floors: dict[str, float] | None = None) -> tuple[dict, dict]:
    """Thresholds = `percentile` of each score over the reference episodes of a scan DataFrame,
    raised to its floor. Returns (thresholds, distribution summary per score)."""
    floors = {**DEFAULT_FLOORS, **(floors or {})}
    thresholds, dist = {}, {}
    for key in THRESHOLD_KEYS:
        if key not in df.columns:
            continue
        col = df[key].astype(float)
        vals = (col.abs() if key == "length_z" else col).dropna().to_numpy()
        if vals.size == 0:
            continue
        p = float(np.percentile(vals, percentile))
        floor = floors.get(key, -np.inf)
        thresholds[key] = round(max(p, floor), 4)
        dist[key] = {f"p{q}": round(float(np.percentile(vals, q)), 4) for q in (50, 90, 95, 99)}
        dist[key].update(max=round(float(vals.max()), 4), n=int(vals.size), floor_applied=bool(p < floor))
    return thresholds, dist
