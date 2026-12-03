"""Rule-based quality checks (M1), one function per check.

Every check has the signature ``check(ep, ctx, cfg) -> CheckResult`` (I2, `demo_qc/schema.py`):

* ``score``    the value written to the scan CSV column ``CheckResult.column``
* ``flagged``  score above its threshold
* ``t_sec``    the worst moment, episode-relative seconds (NaN when the check has none)
* ``details``  extra numbers. ``severity`` (score / threshold, 1 = at threshold) is always there,
  so checks can be compared. A check that fills a second scan column puts it in ``details``
  under that column's name (``idle_max_pause_s`` for idle, ``camera_dark`` for camera); the scan
  copies any ``details`` key that is a scan column.

No threshold lives in this file. ``QCConfig.thresholds`` comes from ``configs/thresholds.yaml``
(written by ``demo-qc calibrate``, D5). The other ``QCConfig`` fields say how a signal is computed
(what counts as idle, gripper hysteresis), not when to flag.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from demo_qc.load import Episode, parse_episode_spec, resolve_camera
from demo_qc.provenance import REPO_ROOT, stamp, tool_commit
from demo_qc.schema import (
    CHECK_NAMES,
    CHECK_SEVERITY_COLUMNS,
    CHECK_TIME_COLUMNS,
    SCAN_COLUMNS,
    SCAN_NUMBER_COLUMNS,
    CheckResult,
    write_scan,
)

NAN = math.nan
THRESHOLDS_PATH = REPO_ROOT / "configs" / "thresholds.yaml"

# Scores with a threshold, keyed by their scan CSV column. A check flags when score > threshold.
THRESHOLD_KEYS = (
    "idle_share", "idle_max_pause_s", "jerk", "regrasps", "length_z",
    "camera_frozen", "camera_dark", "tracking_err", "joint_limit_share",
)  # fmt: skip


@dataclass
class QCConfig:
    """Signal settings plus the thresholds of one profile."""

    thresholds: dict[str, float] = field(default_factory=dict)
    # Idle: a frame is idle when no arm joint moves faster than `idle_speed` joint ranges per second
    # (positions smoothed over `smooth_s`). A pause is an idle run of at least `pause_min_s`.
    idle_speed: float = 0.03
    smooth_s: float = 0.25
    # Jerk: positions are smoothed over this window before the three derivatives (noise floor).
    jerk_smooth_s: float = 0.1
    pause_min_s: float = 1.0
    # Gripper hysteresis, as a share of the commanded gripper's p5..p95 span over the dataset.
    # "Open" is low on purpose: releasing an object is a small, brief opening.
    gripper_open_frac: float = 0.35
    gripper_closed_frac: float = 0.20
    gripper_min_hold_s: float = 0.15
    # Camera: frames sampled per episode, and what counts as frozen or dark.
    camera_sample_fps: float = 2.0
    camera_max_samples: int = 12
    camera_max_side: int = 160
    frozen_pixel_diff: float = 0.6  # mean |diff| on 0-255 below which two samples are identical
    frozen_motion: float = 0.02  # ...while some arm joint moved more than this share of its range
    dark_brightness: float = 25.0  # mean grey level on 0-255
    cameras: list[str] | None = None  # None: every camera of the episode
    # Tracking: compare action[t] with state[t + lag].
    tracking_lag: int = 1
    # Joint limits: per joint (lo, hi) from the YAML; joints not listed use the dataset's observed
    # min and max. "Near a limit" is within `limit_margin_frac` of the joint's range.
    joint_limits: dict[str, tuple[float, float]] | None = None
    limit_margin_frac: float = 0.03

    profile: str = ""  # which thresholds profile was loaded ("" = none)
    # The profile's joint ranges and gripper levels, so a scan scores in the units its thresholds
    # were set in (None: take them from the loaded episodes). Written by `demo-qc calibrate`.
    normalization: dict | None = None

    @classmethod
    def from_yaml(cls, path: str | Path = THRESHOLDS_PATH, profile: str | None = None, repo_id: str | None = None):
        """Signal settings plus one profile's thresholds from `configs/thresholds.yaml`.

        Profile: `profile` if given, else the one whose reference dataset is `repo_id`, else
        `default_profile`. A profile that is not calibrated yet leaves the thresholds empty.
        """
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)} - {"thresholds", "profile", "normalization"}
        signal = doc.get("signal") or {}
        unknown = set(signal) - known
        if unknown:
            raise ValueError(f"unknown signal settings in {path}: {sorted(unknown)}")
        cfg = cls(**signal)
        profiles = doc.get("profiles") or {}
        if profile is not None and profile not in profiles:
            raise ValueError(f"profile {profile!r} not in {path}; have {list(profiles)}")
        if profile is None and repo_id:
            profile = next((n for n, p in profiles.items() if p.get("reference", {}).get("repo_id") == repo_id), None)
        profile = profile or doc.get("default_profile")
        if profile in profiles:
            th = profiles[profile].get("thresholds") or {}
            unknown = set(th) - set(THRESHOLD_KEYS)
            if unknown:
                raise ValueError(f"unknown thresholds in profile {profile!r}: {sorted(unknown)}")
            cfg.thresholds, cfg.profile = {k: float(v) for k, v in th.items()}, profile
            cfg.normalization = profiles[profile].get("normalization")
        return cfg

    def threshold(self, key: str) -> float:
        if key not in self.thresholds:
            raise KeyError(f"no threshold for {key!r}; run `demo-qc calibrate` or pass it in QCConfig.thresholds")
        return float(self.thresholds[key])


def _ratio(score: float, threshold: float) -> float:
    """score / threshold, so 1 means at the threshold."""
    if not math.isfinite(score):
        return NAN
    if threshold <= 0:
        return math.inf if score > threshold else 0.0
    return float(score / threshold)


# --- Joints -----------------------------------------------------------------------------------


def gripper_index(ep: Episode) -> int | None:
    """Index of the gripper joint (the joint whose name contains 'gripper'), or None."""
    return next((j for j, n in enumerate(ep.joint_names) if "gripper" in n.lower()), None)


def body_joints(ep: Episode) -> list[int]:
    """Every arm joint except the gripper."""
    g = gripper_index(ep)
    return [j for j in range(len(ep.joint_names)) if j != g]


# --- Signal helpers ---------------------------------------------------------------------------


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0, padding with the edge values."""
    if window <= 1 or len(x) < 2:
        return x
    window = min(window, len(x))
    left = window // 2
    xp = np.pad(x, [(left, window - 1 - left)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    kernel = np.ones(window) / window
    if x.ndim == 1:
        return np.convolve(xp, kernel, mode="valid")
    return np.stack([np.convolve(xp[:, j], kernel, mode="valid") for j in range(x.shape[1])], axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of each run of consecutive True values."""
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def normalized_speed(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> np.ndarray:
    """Per frame, the fastest arm joint's speed in joint ranges per second."""
    b = body_joints(ep)
    if ep.length < 2 or not b:
        return np.zeros(ep.length)
    pos = moving_average(ep.state[:, b] / ctx.joint_scale[b], max(1, round(cfg.smooth_s * ep.fps)))
    return np.abs(np.gradient(pos, 1.0 / ep.fps, axis=0)).max(axis=1)


def active_window(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> tuple[int, int]:
    """[start, stop) from the first to the last frame where the arm moves."""
    idx = np.flatnonzero(normalized_speed(ep, ctx, cfg) >= cfg.idle_speed)
    return (int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0)


def gripper_close_times(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> list[float]:
    """Times (s) of each open -> closed transition of the commanded gripper.

    Hysteresis: the gripper is "open" above `ctx.gripper_open_level`, "closed" below
    `ctx.gripper_closed_level`, and a state counts only after it holds for `gripper_min_hold_s`.
    """
    g = gripper_index(ep)
    if g is None or ep.length == 0 or not math.isfinite(ctx.gripper_open_level):
        return []
    sig = moving_average(ep.action[:, g], max(1, round(0.1 * ep.fps)))
    hold = max(1, round(cfg.gripper_min_hold_s * ep.fps))
    state, candidate, count, times = None, None, 0, []
    for t, v in enumerate(sig):
        s = "open" if v >= ctx.gripper_open_level else "closed" if v <= ctx.gripper_closed_level else None
        if s is None or s == state:
            candidate, count = (None, 0) if s == state else (candidate, count)
            continue
        candidate, count = s, (count + 1 if s == candidate else 1)
        if count >= hold:
            if state == "open" and s == "closed":
                times.append((t - hold + 1) / ep.fps)
            state, candidate, count = s, None, 0
    return times


# --- Dataset context --------------------------------------------------------------------------


@dataclass
class DatasetContext:
    """Dataset-level numbers the checks need (none of them thresholds)."""

    joint_scale: np.ndarray  # (D,) p0.5..p99.5 range of each joint over the dataset
    gripper_closed_level: float
    gripper_open_level: float
    length_by_task: dict[str, tuple[float, float, int]]  # task -> (mean frames, std frames, n)
    typical_closes_by_task: dict[str, int]
    limit_lo: np.ndarray | None = None  # (D,) joint limits
    limit_hi: np.ndarray | None = None
    rest_at_lo: np.ndarray | None = None  # (D,) bool: the arm rests against this limit
    rest_at_hi: np.ndarray | None = None
    normalization_source: str = "episodes"  # "profile" when the ranges came from the calibration

    def normalization(self, joint_names: Sequence[str]) -> dict:
        """The joint ranges and gripper levels, as stored in a thresholds profile."""
        return {
            "joint_names": list(joint_names),
            "joint_scale": [round(float(x), 6) for x in self.joint_scale],
            "gripper_closed_level": round(float(self.gripper_closed_level), 6),
            "gripper_open_level": round(float(self.gripper_open_level), 6),
        }

    @classmethod
    def from_episodes(
        cls, episodes: Iterable[Episode], cfg: QCConfig | None = None, reference: Iterable[Episode] | None = None
    ) -> DatasetContext:
        """Joint ranges and gripper levels use every episode, unless `cfg.normalization` (from the
        thresholds profile) has them for the same joints: then those are used, so scores stay in
        the units the thresholds were calibrated in whichever episodes are loaded. Per-task length
        statistics and the typical number of gripper closes use `reference` when given (for example
        the human demos only); a task missing from the reference falls back to all of its episodes."""
        cfg = cfg or QCConfig()
        eps = list(episodes)
        if not eps:
            raise ValueError("no episodes")
        ref = list(reference) if reference is not None else eps
        state = np.concatenate([e.state for e in eps])
        scale = np.maximum(np.percentile(state, 99.5, axis=0) - np.percentile(state, 0.5, axis=0), 1e-6)

        g = gripper_index(eps[0])
        closed = opened = NAN
        if g is not None:
            cmd = np.concatenate([e.action[:, g] for e in eps])
            lo, hi = np.percentile(cmd, 5), np.percentile(cmd, 95)
            span = max(hi - lo, 1e-6)
            closed, opened = lo + cfg.gripper_closed_frac * span, lo + cfg.gripper_open_frac * span
        source = "episodes"
        norm = cfg.normalization
        if norm:
            if list(norm.get("joint_names", [])) == list(eps[0].joint_names):
                scale = np.asarray(norm["joint_scale"], dtype=float)
                closed, opened = float(norm["gripper_closed_level"]), float(norm["gripper_open_level"])
                source = "profile"
            else:
                warnings.warn(
                    f"profile {cfg.profile!r} was calibrated on joints {norm.get('joint_names')}, this dataset has "
                    f"{eps[0].joint_names}; using joint ranges from the loaded episodes",
                    stacklevel=2,
                )
        ctx = cls(scale, float(closed), float(opened), {}, {}, normalization_source=source)

        # Limits from the config where given, never narrower than what the data reached, so a
        # wrong config entry cannot make every frame "near a limit".
        lo, hi = state.min(axis=0), state.max(axis=0)
        for j, name in enumerate(eps[0].joint_names):
            if cfg.joint_limits and name in cfg.joint_limits:
                lo[j], hi[j] = min(cfg.joint_limits[name][0], lo[j]), max(cfg.joint_limits[name][1], hi[j])
        margin = cfg.limit_margin_frac * (hi - lo)
        # Many arms rest folded against a hard stop (SO-101: shoulder_lift and elbow_flex). Sitting
        # on the stop you rest on is not a strained pose, so that side of that joint is not counted.
        rest = np.median(np.stack([e.state[0] for e in eps]), axis=0)
        ctx.limit_lo, ctx.limit_hi = lo, hi
        ctx.rest_at_lo, ctx.rest_at_hi = rest <= lo + margin, rest >= hi - margin

        by_task: dict[str, list[Episode]] = {}
        for e in ref:
            by_task.setdefault(e.task, []).append(e)
        known = set(by_task)
        for e in eps:
            if e.task not in known:
                by_task.setdefault(e.task, []).append(e)
        for task, group in by_task.items():
            lengths = np.array([e.length for e in group], dtype=float)
            ctx.length_by_task[task] = (float(lengths.mean()), float(lengths.std()), len(group))
            if g is not None:
                counts = Counter(len(gripper_close_times(e, ctx, cfg)) for e in group)
                # Most common count; a tie goes to the larger count (benefit of the doubt).
                ctx.typical_closes_by_task[task] = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return ctx


# --- Joint-data checks (#11) ------------------------------------------------------------------


def check_idle(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Share of frames where the arm is still, and the longest pause inside the motion.

    Score `idle_share`; `details["idle_max_pause_s"]` fills the second column. Pauses touching the
    start or end are getting ready or finishing, so only interior pauses count as hesitation.
    Worst moment: the middle of the longest interior pause (else of the longest idle run).
    """
    idle = normalized_speed(ep, ctx, cfg) < cfg.idle_speed
    share = float(idle.mean()) if idle.size else 0.0
    all_runs = runs(idle)
    min_len = round(cfg.pause_min_s * ep.fps)
    interior = [(a, b) for a, b in all_runs if b - a >= min_len and a > 0 and b < ep.length]
    longest = max(interior, key=lambda r: r[1] - r[0], default=None)
    pause_s = (longest[1] - longest[0]) / ep.fps if longest else 0.0
    th_share, th_pause = cfg.threshold("idle_share"), cfg.threshold("idle_max_pause_s")
    anchor = longest or max(all_runs, key=lambda r: r[1] - r[0], default=None)
    return CheckResult(
        "idle",
        "idle_share",
        share,
        share > th_share or pause_s > th_pause,
        (anchor[0] + anchor[1]) / 2 / ep.fps if anchor else NAN,
        {
            "idle_max_pause_s": round(pause_s, 3),
            "severity": max(_ratio(share, th_share), _ratio(pause_s, th_pause)),
            "interior_pauses": len(interior),
        },
    )


def check_jerk(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """log10 of the mean squared jerk (third derivative) of range-normalized arm joints.

    Measured over the active window only, so resting at the start or end does not dilute it.
    Positions are smoothed over `jerk_smooth_s` (0.1 s) first, since three derivatives amplify
    encoder quantization (about 0.08 units per step on SO-101). 0.1 s keeps a 4-8 Hz tremor; 0.25 s
    averaged a 4 Hz tremor away. The frames the smoothing's edge padding touches are left out, so
    the episode's own ends add no artificial kink. The score is a log, so severity is
    10 ** (score - threshold). Worst moment: peak smoothed jerk.
    """
    a, b = active_window(ep, ctx, cfg)
    joints = body_joints(ep)
    k = max(1, round(cfg.jerk_smooth_s * ep.fps))
    a, b = max(a, k + 2), min(b, ep.length - k - 2)  # past the padded ends, and the 3 derivatives' reach
    if b - a < 8 or not joints:
        return CheckResult("jerk", "jerk", NAN, False, NAN, {"severity": NAN, "note": "too short to measure"})
    dt = 1.0 / ep.fps
    pos = moving_average(ep.state[:, joints] / ctx.joint_scale[joints], k)
    jerk = np.gradient(np.gradient(np.gradient(pos, dt, axis=0), dt, axis=0), dt, axis=0)[a:b]
    sq = np.sum(jerk**2, axis=1)
    score = float(np.log10(np.mean(sq) + 1e-12))
    peak = int(np.argmax(moving_average(sq, max(1, round(0.2 * ep.fps)))))
    th = cfg.threshold("jerk")
    return CheckResult("jerk", "jerk", score, score > th, (a + peak) / ep.fps, {"severity": float(10 ** (score - th))})


def check_regrasp(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Gripper closes beyond the typical count for the episode's task.

    A pick-and-place closes once; a second close is a re-grasp. "Typical" is the most common
    close count among the task's reference episodes, so multi-grasp tasks are not penalized.
    Worst moment: the first extra close.
    """
    if gripper_index(ep) is None:
        return CheckResult("regrasp", "regrasps", NAN, False, NAN, {"severity": NAN, "note": "no gripper"})
    times = gripper_close_times(ep, ctx, cfg)
    typical = ctx.typical_closes_by_task.get(ep.task, len(times))
    extra = max(0, len(times) - typical)
    th = cfg.threshold("regrasps")
    return CheckResult(
        "regrasp",
        "regrasps",
        float(extra),
        extra > th,
        times[typical] if extra > 0 else NAN,
        {"severity": extra / (th + 1), "closes": len(times), "typical_closes": typical},
    )


def check_length(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """z-score of the episode's length among episodes of the same task; flags |z| > threshold.

    Needs at least 3 episodes of the task, else z = 0. No single worst moment: t_sec is NaN.
    """
    mean, std, n = ctx.length_by_task.get(ep.task, (float(ep.length), 0.0, 1))
    z = (ep.length - mean) / std if std > 0 and n >= 3 else 0.0
    th = cfg.threshold("length_z")
    return CheckResult(
        "length", "length_z", float(z), abs(z) > th, NAN, {"severity": _ratio(abs(z), th), "task_mean_frames": mean}
    )


# --- Camera, tracking and joint-limit checks (#12) ---------------------------------------------


def check_camera(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Frozen frames (no pixel change while the arm moves) and dark frames; the worst camera wins.

    Score `camera_frozen`: share of sampled steps where the arm moved but the image did not.
    `details["camera_dark"]` fills the second column: share of samples darker than
    `dark_brightness`. Worst moment: the earlier of the first frozen and the first dark sample of
    the worst camera. NaN everywhere when there is no video. A camera whose frames can't be read (often a
    network error while streaming) is left out and its error goes in `details["cameras"]`; when no
    camera can be read the scores are NaN and nothing is flagged, so a lost connection never opens
    a camera issue. `details["unreadable"]` counts the cameras that failed.
    """
    if ep.video is None or not ep.camera_keys:
        return CheckResult("camera", "camera_frozen", NAN, False, NAN, {"camera_dark": NAN, "severity": NAN})
    cams = [resolve_camera(c, ep.camera_keys) for c in cfg.cameras] if cfg.cameras else list(ep.camera_keys)
    th_f, th_d = cfg.threshold("camera_frozen"), cfg.threshold("camera_dark")
    n = int(np.clip(round(ep.duration * cfg.camera_sample_fps), 3, cfg.camera_max_samples))
    times = np.linspace(0.0, ep.duration, n)
    idx = np.clip(np.round(times * ep.fps).astype(int), 0, ep.length - 1)
    joints = body_joints(ep)
    pos = ep.state[idx][:, joints] / ctx.joint_scale[joints]
    moved = np.abs(np.diff(pos, axis=0)).max(axis=1) > cfg.frozen_motion
    worst = {"frozen": 0.0, "dark": 0.0, "severity": 0.0, "t": NAN}
    per_cam = {}
    for cam in cams:
        short = cam.split(".")[-1]
        try:
            frames = ep.frames(times, camera=cam, max_side=cfg.camera_max_side)
        except Exception as exc:  # unreadable: say so, but don't score it as a camera fault
            per_cam[short] = {"error": f"{type(exc).__name__}: {exc}"[:200]}  # the type tells a bug from the network
            continue
        grey = np.stack([f.astype(np.float32).mean(axis=2) for f in frames])
        frozen = (np.abs(np.diff(grey, axis=0)).mean(axis=(1, 2)) < cfg.frozen_pixel_diff) & moved
        dark = grey.mean(axis=(1, 2)) < cfg.dark_brightness
        f_share, d_share = float(frozen.sum() / max(moved.sum(), 1)), float(dark.mean())
        per_cam[short] = {"frozen": round(f_share, 3), "dark": round(d_share, 3)}
        sev = max(_ratio(f_share, th_f), _ratio(d_share, th_d))
        if (frozen.any() or dark.any()) and sev >= worst["severity"]:
            onsets = [times[np.flatnonzero(frozen)[0] + 1]] if frozen.any() else []
            onsets += [times[np.flatnonzero(dark)[0]]] if dark.any() else []
            first = min(onsets)  # a camera that goes black is dark before it reads as frozen
            worst["t"] = float(first)
        worst.update(
            severity=max(worst["severity"], sev), frozen=max(worst["frozen"], f_share), dark=max(worst["dark"], d_share)
        )
    unreadable = sum("error" in v for v in per_cam.values())
    if unreadable == len(cams):
        details = {"camera_dark": NAN, "severity": NAN, "cameras": per_cam, "unreadable": unreadable}
        return CheckResult("camera", "camera_frozen", NAN, False, NAN, details)
    return CheckResult(
        "camera",
        "camera_frozen",
        worst["frozen"],
        worst["frozen"] > th_f or worst["dark"] > th_d,
        worst["t"],
        {"camera_dark": worst["dark"], "severity": worst["severity"], "cameras": per_cam, "unreadable": unreadable},
    )


def check_tracking(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Mean gap between the commanded action and the measured state `tracking_lag` frames later.

    In % of each arm joint's range, over the active window. A follower that lags or misses its
    target (calibration or motor fault) shows a large gap. Worst moment: peak smoothed gap.
    """
    lag, joints = cfg.tracking_lag, body_joints(ep)
    a, b = active_window(ep, ctx, cfg)
    b = min(b, ep.length - lag)
    if b - a < 2 or not joints:
        return CheckResult("tracking", "tracking_err", NAN, False, NAN, {"severity": NAN, "note": "too short"})
    err = np.abs(ep.action[a:b, joints] - ep.state[a + lag : b + lag, joints]) / ctx.joint_scale[joints] * 100
    score = float(err.mean())
    peak = int(np.argmax(moving_average(err.max(axis=1), max(1, round(0.2 * ep.fps)))))
    worst_joint = joints[int(np.argmax(err.mean(axis=0)))]
    th = cfg.threshold("tracking_err")
    return CheckResult(
        "tracking",
        "tracking_err",
        score,
        score > th,
        (a + peak) / ep.fps,
        {"severity": _ratio(score, th), "worst_joint": ep.joint_names[worst_joint]},
    )


def check_limits(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> CheckResult:
    """Share of moving frames where some arm joint is within the margin of a joint limit.

    The side of a joint that the arm rests against is skipped (see `DatasetContext`).
    Worst moment: the middle of the longest near-limit run.
    """
    a, b = active_window(ep, ctx, cfg)
    joints = body_joints(ep)
    if b - a < 1 or not joints:
        return CheckResult("limits", "joint_limit_share", 0.0, False, NAN, {"severity": 0.0, "note": "no motion"})
    lo, hi = ctx.limit_lo[joints], ctx.limit_hi[joints]
    margin = cfg.limit_margin_frac * (hi - lo)
    pos = ep.state[a:b, joints]
    near = ((pos <= lo + margin) & ~ctx.rest_at_lo[joints]) | ((pos >= hi - margin) & ~ctx.rest_at_hi[joints])
    any_near = near.any(axis=1)
    share = float(any_near.mean())
    longest = max(runs(any_near), key=lambda r: r[1] - r[0], default=None)
    th = cfg.threshold("joint_limit_share")
    return CheckResult(
        "limits",
        "joint_limit_share",
        share,
        share > th,
        (a + (longest[0] + longest[1]) / 2) / ep.fps if longest else NAN,
        {"severity": _ratio(share, th), "worst_joint": ep.joint_names[joints[int(np.argmax(near.mean(axis=0)))]]},
    )


CHECKS: dict[str, Callable[[Episode, DatasetContext, QCConfig], CheckResult]] = {
    "idle": check_idle,
    "jerk": check_jerk,
    "regrasp": check_regrasp,
    "length": check_length,
    "camera": check_camera,
    "tracking": check_tracking,
    "limits": check_limits,
}


def run_checks(ep: Episode, ctx: DatasetContext, cfg: QCConfig, skip: Iterable[str] = ()) -> dict[str, CheckResult]:
    """Every check not in `skip`, in CHECK_NAMES order."""
    skip = set(skip)
    return {name: fn(ep, ctx, cfg) for name, fn in CHECKS.items() if name not in skip}


# --- Calibration (#13) ------------------------------------------------------------------------


def score_episodes(episodes: Sequence[Episode], ctx: DatasetContext, cfg: QCConfig, skip: Iterable[str] = ()):
    """One row per episode with every thresholded score (both columns of idle and camera).

    Runs with every threshold at +inf: calibration needs the scores, not the flags.
    """
    open_cfg = replace(cfg, thresholds={k: math.inf for k in THRESHOLD_KEYS})
    rows = []
    for ep in episodes:
        row = {"episode_index": ep.index, "task": ep.task, "source": ep.source}
        for r in run_checks(ep, ctx, open_cfg, skip).values():
            row[r.column] = r.score
            row.update({k: v for k, v in r.details.items() if k in THRESHOLD_KEYS})
        rows.append(row)
    return pd.DataFrame(rows)


def calibrate(scores: pd.DataFrame, percentile: float, floors: dict[str, float]) -> tuple[dict, dict]:
    """Threshold per score = its `percentile` over the reference rows, raised to its floor (D5).

    `length_z` uses |z|, since it flags both too short and too long. Scores missing or all-NaN
    get no threshold. Returns (thresholds, distribution summary per score).
    """
    thresholds, dist = {}, {}
    for key in THRESHOLD_KEYS:
        if key not in scores:
            continue
        vals = scores[key].astype(float).dropna().to_numpy()
        vals = np.abs(vals) if key == "length_z" else vals
        if vals.size == 0:
            continue
        p = float(np.percentile(vals, percentile))
        floor = float(floors.get(key, -math.inf))
        thresholds[key] = round(max(p, floor), 4)
        dist[key] = {f"p{q}": round(float(np.percentile(vals, q)), 4) for q in (50, 90, 95, 99)}
        dist[key].update(max=round(float(vals.max()), 4), n=int(vals.size), floor_applied=bool(p < floor))
    return thresholds, dist


def write_profile(path: str | Path, name: str, profile: dict) -> None:
    """Replace one profile in the thresholds YAML, keeping the file's other settings and its header."""
    import yaml

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    doc = yaml.safe_load(text) or {}
    doc["profiles"] = {**(doc.get("profiles") or {}), name: profile}
    header = "".join(line for line in text.splitlines(True) if line.startswith("#"))
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    tmp.replace(path)


def _calibrate_command(args: argparse.Namespace) -> int:
    import yaml

    from demo_qc.load import DemoDataset

    doc = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    percentile, floors = float(doc.get("percentile", 95)), doc.get("floors") or {}
    cfg = QCConfig.from_yaml(args.config)
    ds = DemoDataset(args.repo_id, episodes=parse_episode_spec(args.episodes), revision=args.revision)
    eps = list(ds)
    exclude = set(parse_episode_spec(args.exclude) or [])
    reference = [e for e in eps if e.source == "human" and e.index not in exclude]
    if not reference:
        print("demo-qc calibrate: no human reference episodes", file=sys.stderr)
        return 1
    print(f"{len(reference)} reference episodes of {len(eps)} loaded from {args.repo_id}", file=sys.stderr)
    cfg = replace(cfg, normalization=None)  # calibration sets the ranges; it doesn't reuse another profile's
    ctx = DatasetContext.from_episodes(eps, cfg, reference=reference)
    skip = ("camera",) if args.no_video else ()
    scores = score_episodes(reference, ctx, cfg, skip)
    thresholds, dist = calibrate(scores, percentile, floors)
    for key in THRESHOLD_KEYS:  # a skipped score keeps its floor, so the profile stays complete
        if key not in thresholds and key in floors:
            thresholds[key] = float(floors[key])
            dist[key] = {"note": "not measured (check skipped); floor used"}
    revision = ds.revision or args.revision
    write_profile(
        args.config,
        args.profile,
        {
            "reference": {
                "repo_id": args.repo_id,
                "revision": revision,
                "episodes": args.episodes,
                "excluded": args.exclude,
                "n_episodes": len(reference),
                "skipped_checks": list(skip),
            },
            "percentile": percentile,
            "calibrated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool_commit": tool_commit(),
            "thresholds": thresholds,
            "distribution": dist,
            "normalization": ctx.normalization(eps[0].joint_names),
        },
    )
    out = Path(args.results) / f"{args.profile}_scores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False)
    config = {"dataset": args.repo_id, "revision": revision, "percentile": percentile, "profile": args.profile}
    lines = [stamp("demo-qc calibrate", config), "", f"Profile `{args.profile}`: {len(reference)} human demos.", ""]
    lines += ["| score | threshold | p50 | p95 | max | floor applied |", "|---|---|---|---|---|---|"]
    for key, d in dist.items():
        cells = [d.get(c, "") for c in ("p50", "p95", "max", "floor_applied")]
        lines.append(f"| {key} | {thresholds[key]} | " + " | ".join(map(str, cells)) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote profile {args.profile!r} to {args.config} and scores to {out}", file=sys.stderr)
    return 0


# --- Scan (#14) -------------------------------------------------------------------------------

# Appended after the 22 contract columns (I3): number of flags, then each check's worst moment,
# which SP's issue drafts use to cut one clip per flagged check (#18).
SCAN_EXTRA_COLUMNS = ("n_flags", *CHECK_TIME_COLUMNS, *CHECK_SEVERITY_COLUMNS, "profile")


def _severity(r: CheckResult) -> float:
    s = r.details.get("severity", NAN)
    return -math.inf if s is None or (isinstance(s, float) and math.isnan(s)) else float(s)


def _severity_value(r: CheckResult) -> float:
    """`details["severity"]` as a float for the scan CSV; NaN when the check couldn't score."""
    s = r.details.get("severity", NAN)
    return NAN if s is None else float(s)


def worst_moment(results: dict[str, CheckResult]) -> float:
    """The episode's worst moment: `t_sec` of the most severe flagged check that has one.

    Severity is score / threshold, so checks on different scales compare. NaN when no flagged
    check has a moment (nothing flagged, or only `length`, which has none).
    """
    pool = [r for r in results.values() if r.flagged and math.isfinite(r.t_sec)]
    return float(max(pool, key=_severity).t_sec) if pool else NAN


def scan_row(ep: Episode, results: dict[str, CheckResult], dataset: str, scanned_at: str, commit: str, profile: str):
    """One scan CSV row: the 22 contract columns, then SCAN_EXTRA_COLUMNS."""
    row = {c: NAN for c in SCAN_NUMBER_COLUMNS}
    row.update(dataset=dataset, episode_index=ep.index, task=ep.task, source=ep.source, length_s=ep.duration)
    for r in results.values():
        row[r.column] = r.score
        row.update({k: v for k, v in r.details.items() if k in SCAN_NUMBER_COLUMNS and k != "episode_index"})
    flagged = [n for n in CHECK_NAMES if n in results and results[n].flagged]
    row.update(
        flags=";".join(flagged),
        worst_t_sec=worst_moment(results),
        judge_setup="",
        judge_verdict="",
        judge_reason="",
        label=ep.label,
        scanned_at=scanned_at,
        tool_commit=commit,
        n_flags=len(flagged),
        profile=profile,
    )
    row.update({f"t_{n}": results[n].t_sec if n in results else NAN for n in CHECK_NAMES})
    row.update({f"sev_{n}": _severity_value(results[n]) if n in results else NAN for n in CHECK_NAMES})
    return row


def scan_episodes(
    episodes: Iterable[Episode],
    ctx: DatasetContext,
    cfg: QCConfig,
    dataset: str,
    skip: Iterable[str] = (),
    progress: Callable[[int], None] | None = None,
) -> pd.DataFrame:
    """Run every check on every episode; a DataFrame that passes `validate_scan`.

    `df.attrs["unreadable_video"]` counts the episodes with a camera whose frames couldn't be read.
    """
    scanned_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit, rows, unreadable = tool_commit(), [], 0
    for i, ep in enumerate(episodes, 1):
        results = run_checks(ep, ctx, cfg, skip)
        unreadable += bool("camera" in results and results["camera"].details.get("unreadable"))
        rows.append(scan_row(ep, results, dataset, scanned_at, commit, cfg.profile))
        if progress:
            progress(i)
    df = pd.DataFrame(rows, columns=[*SCAN_COLUMNS, *SCAN_EXTRA_COLUMNS])
    numbers = [c for c in (*SCAN_NUMBER_COLUMNS, *SCAN_EXTRA_COLUMNS) if c not in ("episode_index", "profile")]
    df[numbers] = df[numbers].astype(float).round(4)
    df["episode_index"] = df["episode_index"].astype(int)
    df["n_flags"] = df["n_flags"].astype(int)
    df = df.sort_values("episode_index", kind="stable").reset_index(drop=True)
    df.attrs["unreadable_video"] = unreadable
    return df


def _scan_command(args: argparse.Namespace) -> int:
    from demo_qc.load import DemoDataset

    cfg = QCConfig.from_yaml(args.config, profile=args.profile, repo_id=args.repo_id)
    if not cfg.thresholds:
        print(
            f"demo-qc scan: no calibrated thresholds profile for {args.repo_id}; run demo-qc calibrate", file=sys.stderr
        )
        return 1
    targets, exclude = parse_episode_spec(args.episodes), set()
    if args.sample:
        from demo_qc.labels import read_sample

        sample, _ = read_sample(args.sample)
        chosen = sample if args.split is None else sample[sample["split"] == args.split]
        targets = None if args.all_episodes else sorted(int(i) for i in chosen["episode_index"])
        if args.exclude_split:
            exclude = {int(i) for i in sample.loc[sample["split"] == args.exclude_split, "episode_index"]}
    # Joint data for every episode (no video), so length and grasp statistics see the whole dataset.
    ds = DemoDataset(args.repo_id, episodes=None if args.sample else targets, revision=args.revision)
    eps = list(ds)
    reference = [e for e in eps if e.source == "human" and e.index not in exclude]
    ctx = DatasetContext.from_episodes(eps, cfg, reference=reference or None)
    print(f"joint ranges from the {ctx.normalization_source}", file=sys.stderr)
    scan = [e for e in eps if targets is None or e.index in set(targets)]
    print(f"scanning {len(scan)} episodes of {args.repo_id} with profile {cfg.profile!r}", file=sys.stderr)

    def progress(i: int) -> None:
        if i % 50 == 0 or i == len(scan):
            print(f"  {i}/{len(scan)}", file=sys.stderr)

    df = scan_episodes(scan, ctx, cfg, args.repo_id, ("camera",) if args.no_video else (), progress)
    out = Path(args.out or REPO_ROOT / "results" / "scan" / f"{args.repo_id.split('/')[-1]}.csv")
    write_scan(df, out)
    print(f"wrote {out}: {len(df)} episodes, {(df['n_flags'] > 0).sum()} with at least one flag", file=sys.stderr)
    if df.attrs.get("unreadable_video"):
        print(
            f"  {df.attrs['unreadable_video']} episodes had video that couldn't be read (not flagged)", file=sys.stderr
        )
    if args.html:
        from demo_qc.report import write_html

        by_index = {e.index: e for e in scan}
        page = write_html(
            df,
            args.html,
            cfg.thresholds,
            args.repo_id,
            profile=cfg.profile,
            episode=None if args.no_video else by_index.__getitem__,
        )
        print(f"wrote {page}", file=sys.stderr)
    return 0


def register(sub) -> None:
    """`demo-qc calibrate` (#13) and `demo-qc scan` (#14) for the CLI (I8)."""
    p = sub.add_parser("calibrate", help="Set check thresholds from human demos (#13)")
    p.add_argument("repo_id", help="dataset with the human reference demos")
    p.add_argument("--profile", required=True, help="profile name to write, e.g. svla_so101")
    p.add_argument("--revision", help="pinned dataset revision (commit SHA)")
    p.add_argument("--episodes", help="episodes to load, e.g. '0-49' (default: all)")
    p.add_argument("--exclude", help="episodes kept out of the reference, e.g. the test split")
    p.add_argument("--no-video", action="store_true", help="skip the camera check (its thresholds keep the floor)")
    p.add_argument("--config", default=str(THRESHOLDS_PATH))
    p.add_argument("--results", default=str(REPO_ROOT / "results" / "calibration"))
    p.set_defaults(func=_calibrate_command)

    s = sub.add_parser("scan", help="Score every episode and write the scan CSV (#14)")
    s.add_argument("repo_id")
    s.add_argument("--revision", help="pinned dataset revision (commit SHA)")
    s.add_argument("--profile", help="thresholds profile (default: the one calibrated on this dataset)")
    s.add_argument("--episodes", help="episodes to scan, e.g. '0-49' (default: all)")
    s.add_argument("--sample", help="scan only the episodes of this sample file, e.g. configs/sample.yaml")
    s.add_argument("--split", choices=("tune", "test"), help="with --sample: only this split")
    s.add_argument("--exclude-split", help="keep this split of --sample out of the length/grasp reference")
    s.add_argument("--all-episodes", action="store_true", help="with --sample: scan every episode anyway")
    s.add_argument("--no-video", action="store_true", help="skip the camera check (camera columns stay empty)")
    s.add_argument("--config", default=str(THRESHOLDS_PATH))
    s.add_argument("--out", help="scan CSV path (default: results/scan/<dataset name>.csv)")
    s.add_argument("--html", help="also write the HTML report here (#15); thumbnails need video")
    s.set_defaults(func=_scan_command)
