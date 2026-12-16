"""Episodes, video access (I1) and the dataset loader.

`DemoDataset` turns a LeRobot dataset into `Episode`s. LeRobot (and with it PyTorch) is only
imported when a dataset is opened, so the rest of the package installs without it:
`pip install -e ".[lerobot]"` adds it. The video reader is `demo_qc.video.PackedVideo`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
ACTION_KEY = "action"
INFO_COLUMNS = ("success", "success_class", "policy_type", "policy_repo_id")  # ArmnetBench, D1


def episode_source(policy_type) -> str:
    """Scan CSV `source` from ArmnetBench's policy_type: 'human' for teleoperation (or none), else 'policy:<name>'."""
    p = (
        ""
        if policy_type is None or (pd.api.types.is_scalar(policy_type) and pd.isna(policy_type))
        else str(policy_type)
    )
    return "human" if p in ("", "teleoperated") else f"policy:{p}"


def first_task(tasks) -> str:
    """The task text in a meta/episodes `tasks` cell, which may be a list, an array or a string."""
    if tasks is None or (pd.api.types.is_scalar(tasks) and pd.isna(tasks)):
        return ""
    if isinstance(tasks, str):
        return tasks
    tasks = list(tasks)
    return str(tasks[0]) if tasks else ""


@runtime_checkable
class VideoSource(Protocol):
    """Frames from one dataset's videos.

    Times are episode-relative seconds and frames are RGB uint8 arrays (H, W, 3). LeRobot v3.0
    packs many episodes into one video file; an implementation adds the episode's offset in that
    file (decision D3), so callers never do.
    """

    def frames(
        self, ep_index: int, camera: str, times: Sequence[float], max_side: int | None = None
    ) -> list[np.ndarray]:
        """The frame nearest to each time, in the order of `times`."""
        ...

    def iter_range(
        self, ep_index: int, camera: str, t_start: float, t_end: float, max_side: int | None = None
    ) -> Iterator[tuple[float, np.ndarray]]:
        """(time, frame) for every frame with t_start <= time <= t_end."""
        ...


@dataclass
class Episode:
    """One human demo or policy rollout."""

    index: int
    task: str
    fps: float
    timestamps: np.ndarray  # (T,) seconds from the start of the episode
    state: np.ndarray  # (T, D) measured joint positions
    action: np.ndarray  # (T, D) commanded joint positions
    joint_names: list[str]
    camera_keys: list[str]
    info: dict = field(default_factory=dict)  # success_class, policy_type, ... when the dataset has them
    video: VideoSource | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        n = len(self.timestamps)
        if self.state.shape[0] != n or self.action.shape[0] != n:
            raise ValueError(f"episode {self.index}: state, action and timestamps differ in length")
        if self.state.shape[1] != len(self.joint_names):
            raise ValueError(
                f"episode {self.index}: {len(self.joint_names)} joint names for {self.state.shape[1]} joints"
            )

    @property
    def length(self) -> int:
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0]) if self.length else 0.0

    @property
    def source(self) -> str:
        """Scan CSV `source`: 'human' for teleoperation, else 'policy:<name>' (D1)."""
        return episode_source(self.info.get("policy_type"))

    @property
    def label(self) -> str:
        """Scan CSV `label`: the operator's success_class, or '' if the dataset has none (D1)."""
        return str(self.info.get("success_class") or "")

    def frames(self, times: Sequence[float], camera: str | None = None, max_side: int | None = None):
        """Frames at episode-relative `times` from `camera` (full key or suffix; default: a third-person view)."""
        if self.video is None:
            raise RuntimeError(f"episode {self.index} has no video source")
        return self.video.frames(self.index, resolve_camera(camera, self.camera_keys), times, max_side)


def default_camera(camera_keys: Sequence[str]) -> str:
    """A third-person view if there is one: wrist cameras rarely show whether the task succeeded."""
    if not camera_keys:
        raise ValueError("the dataset has no cameras")
    for preferred in ("front", "side", "top", "up"):
        for key in camera_keys:
            if key.endswith(preferred):
                return key
    return next((k for k in camera_keys if "wrist" not in k), camera_keys[0])


def resolve_camera(name: str | None, camera_keys: Sequence[str]) -> str:
    """Accept a full key (`observation.images.front`) or its suffix (`front`)."""
    if name is None:
        return default_camera(camera_keys)
    for key in camera_keys:
        if key == name or key.endswith("." + name):
            return key
    raise ValueError(f"camera {name!r} not found; available: {list(camera_keys)}")


def parse_episode_spec(spec: str | None) -> list[int] | None:
    """'0-9,15,20-22' -> [0..9, 15, 20, 21, 22]; None or '' -> None (all episodes)."""
    if not spec:
        return None
    out: set[int] = set()
    for part in (p.strip() for p in spec.split(",")):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


class DemoDataset:
    """A LeRobot dataset as a list of `Episode`s.

    `episodes` loads only a subset. Videos are not downloaded by default: `PackedVideo` streams the
    frames it needs from the Hub. Without a `revision`, LeRobot picks one from the repo's version
    tags; ArmnetBench's tags make that check raise, so the loader then retries with "main" (D4).
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: Iterable[int] | None = None,
        download_videos: bool = False,
        revision: str | None = None,
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        from demo_qc.video import PackedVideo

        kwargs = dict(root=root, episodes=None if episodes is None else list(episodes), download_videos=download_videos)
        try:
            ds = LeRobotDataset(repo_id, revision=revision, **kwargs)
        except NotImplementedError:
            if revision is not None:
                raise
            logger.warning("version-tag check failed for %s; loading revision 'main'", repo_id)
            ds = LeRobotDataset(repo_id, revision="main", **kwargs)
        meta = ds.meta
        names = meta.features[STATE_KEY].get("names")
        if isinstance(names, dict):  # some datasets nest names, e.g. {"motors": [...]}
            names = next(iter(names.values()), None)
        cams = list(meta.video_keys)
        eps = meta.episodes.select_columns([c for c in meta.episodes.column_names if not c.startswith("stats/")])
        eps = eps.to_pandas()
        hf = ds.hf_dataset.with_format("numpy")
        self._build(
            repo_id,
            float(meta.fps),
            eps,
            hf["episode_index"],
            hf["timestamp"],
            hf[STATE_KEY],
            hf[ACTION_KEY],
            joint_names=list(names or []),
            camera_keys=cams,
            video=PackedVideo(repo_id, eps, meta.video_path, meta.fps, meta.root, ds.revision) if cams else None,
        )
        self.revision, self.robot_type = ds.revision, meta.robot_type

    @classmethod
    def from_arrays(cls, repo_id: str, fps: float, episodes_meta: pd.DataFrame, *columns, **kwargs) -> DemoDataset:
        """Build from frame columns (episode_index, timestamp, state, action) without LeRobot."""
        self = cls.__new__(cls)
        self._build(repo_id, fps, episodes_meta, *columns, **kwargs)
        self.revision, self.robot_type = None, None
        return self

    def _build(
        self,
        repo_id: str,
        fps: float,
        episodes_meta: pd.DataFrame,
        episode_index,
        timestamps,
        state,
        action,
        joint_names: Sequence[str] = (),
        camera_keys: Sequence[str] = (),
        video: VideoSource | None = None,
    ) -> None:
        ep = np.asarray(episode_index, dtype=np.int64).reshape(-1)
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        order = np.lexsort((ts, ep))  # each episode one contiguous span, in time order
        self._ep, self._ts = ep[order], ts[order]
        self._state = np.asarray(state, dtype=np.float64)[order]
        self._action = np.asarray(action, dtype=np.float64)[order]
        ids, starts = np.unique(self._ep, return_index=True)
        stops = np.append(starts[1:], len(self._ep))
        self._spans = {int(i): (int(a), int(b)) for i, a, b in zip(ids, starts, stops, strict=True)}
        self.repo_id, self.fps, self.video = repo_id, float(fps), video
        self.episode_ids = [int(i) for i in ids]
        self.camera_keys = list(camera_keys)
        self.joint_names = list(joint_names) or [f"joint_{i}" for i in range(self._state.shape[1])]
        self.episodes_meta = episodes_meta
        self._meta = episodes_meta.set_index("episode_index", drop=False)

    def __len__(self) -> int:
        return len(self.episode_ids)

    def __iter__(self) -> Iterator[Episode]:
        return (self.episode(i) for i in self.episode_ids)

    def task_of(self, ep_index: int) -> str:
        return first_task(self._meta.loc[ep_index].get("tasks"))

    def info_of(self, ep_index: int) -> dict:
        row = self._meta.loc[ep_index]
        return {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in INFO_COLUMNS if c in row.index}

    def episode(self, ep_index: int) -> Episode:
        a, b = self._spans[ep_index]
        return Episode(
            index=ep_index,
            task=self.task_of(ep_index),
            fps=self.fps,
            timestamps=self._ts[a:b] - self._ts[a],
            state=self._state[a:b],
            action=self._action[a:b],
            joint_names=self.joint_names,
            camera_keys=self.camera_keys,
            info=self.info_of(ep_index),
            video=self.video,
        )


def open_video_source(repo_id: str, revision: str | None = None, root: str | Path | None = None):
    """(PackedVideo, episodes metadata, fps, camera keys) from metadata only: no joint data, no video."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    from demo_qc.video import PackedVideo

    try:
        meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    except NotImplementedError:
        if revision is not None:
            raise
        meta = LeRobotDatasetMetadata(repo_id, root=root, revision="main")
    eps = meta.episodes.select_columns([c for c in meta.episodes.column_names if not c.startswith("stats/")])
    eps = eps.to_pandas()
    video = PackedVideo(repo_id, eps, meta.video_path, meta.fps, root=meta.root, revision=meta.revision)
    return video, eps, float(meta.fps), list(meta.video_keys)
