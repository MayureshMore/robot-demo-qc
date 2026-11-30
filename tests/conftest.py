"""Synthetic episodes and a tiny packed video, so tests need no network."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest

from demo_qc.checks import QCConfig
from demo_qc.load import Episode, VideoSource

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
FPS = 30.0

# Fixed thresholds for tests (the real ones come from configs/thresholds.yaml).
TEST_THRESHOLDS = {
    "idle_share": 0.45, "idle_max_pause_s": 2.0, "jerk": 6.0, "regrasps": 0.0, "length_z": 2.5,
    "camera_frozen": 0.2, "camera_dark": 0.2, "tracking_err": 8.0, "joint_limit_share": 0.15,
}


def make_cfg() -> QCConfig:
    return QCConfig(thresholds=dict(TEST_THRESHOLDS), profile="test")


def make_episode(
    index: int = 0,
    seconds: float = 8.0,
    seed: int = 0,
    pause: tuple[float, float] | None = None,
    noise: float = 0.0,
    grasps: int = 1,
    tracking_offset: float = 0.0,
    hold_near_limit: tuple[int, float] | None = None,
    task: str = "pick the cube",
    info: dict | None = None,
) -> Episode:
    """A smooth pick-and-place-like motion that starts and ends at the rest pose.

    The gripper opens and closes `grasps` times then returns to rest, so a normal episode has
    `grasps + 1` close events. `pause=(t0, t1)` freezes the arm; `noise` adds jitter;
    `tracking_offset` offsets action from state; `hold_near_limit=(joint, frac)` pins a joint
    at +99.5 for `frac` of the episode.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    t = np.arange(n) / FPS
    envelope = np.sin(np.pi * np.clip(t / seconds, 0, 1)) ** 2
    rest = np.array([0.0, -98.0, 98.0, 60.0, -50.0, 1.0])
    amps = np.array([60.0, 70.0, -70.0, 25.0, 30.0])  # shoulder up / elbow down: away from the rest stops
    state = np.zeros((n, 6))
    for j in range(5):
        wave = np.sin(2 * np.pi * (0.5 + 0.1 * j) * t / seconds * 2 + j)
        if j in (1, 2):
            wave = 0.5 + 0.5 * wave
        state[:, j] = rest[j] + amps[j] * envelope * wave
    if pause is not None:
        a, b = int(pause[0] * FPS), int(pause[1] * FPS)
        state[a:b, :5] = state[a, :5]
    if hold_near_limit is not None:
        j, frac = hold_near_limit
        m = int(n * frac)
        state[n // 2 - m // 2 : n // 2 - m // 2 + m, j] = 99.5
    grip = np.full(n, 1.0)
    edges = np.linspace(0.15, 0.85, 2 * grasps + 2)
    for k in range(grasps + 1):
        grip[int(edges[2 * k] * n) : int(edges[2 * k + 1] * n)] = 25.0
    state[:, 5] = grip
    if noise:
        state[:, :5] += rng.normal(0, noise, size=(n, 5))
    action = np.roll(state, -1, axis=0)
    action[-1] = state[-1]
    action[:, :5] += tracking_offset
    return Episode(index, task, FPS, t, state, action, JOINTS, [], dict(info or {}))


@pytest.fixture
def clean_set() -> list[Episode]:
    return [make_episode(index=i, seed=i, seconds=8.0 + 0.2 * (i % 5)) for i in range(20)]


@pytest.fixture
def packed_video(tmp_path: Path) -> VideoSource:
    """LeRobot-v3-style packed video: 2 episodes in one MP4 at 10 fps; each frame's grey
    level encodes its global index (i * 6), so tests can tell which frame they got."""
    fps = 10
    rel = "videos/observation.images.front/chunk-000/file-000.mp4"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.gop_size = 5
        for i in range(40):  # episode 0: frames 0-19, episode 1: frames 20-39
            for pkt in stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 6, np.uint8), format="rgb24")):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    meta = pd.DataFrame({
        "episode_index": [0, 1],
        "length": [20, 20],
        "videos/observation.images.front/chunk_index": [0, 0],
        "videos/observation.images.front/file_index": [0, 0],
        "videos/observation.images.front/from_timestamp": [0.0, 2.0],
        "videos/observation.images.front/to_timestamp": [2.0, 4.0],
    })
    return VideoSource("local/test", meta, "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                       fps, root=tmp_path)
