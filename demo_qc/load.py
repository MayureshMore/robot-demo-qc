"""Load LeRobot datasets episode by episode.

`DemoDataset` wraps `lerobot.datasets.lerobot_dataset.LeRobotDataset` and turns it into
`Episode` objects: joint states, actions, timestamps, per-episode metadata, and lazy access
to camera frames.

Camera frames are decoded straight from the dataset's packed MP4 files with PyAV. If a video
file is not on local disk (for example when the dataset was opened with
``download_videos=False``), frames are streamed from the Hugging Face Hub with HTTP range
reads, so pulling three key frames from a 100 MB video costs a few MB, not the whole file.
`VideoSource` has no LeRobot dependency, so the Gradio Space can reuse it without torch.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
ACTION_KEY = "action"

# Columns of meta/episodes that carry labels or provenance (ArmnetBench adds these).
INFO_COLUMNS = ("success", "success_class", "policy_type", "policy_repo_id")


@dataclass
class Episode:
    """One demonstration or rollout."""

    index: int
    task: str
    fps: float
    timestamps: np.ndarray  # (T,) seconds from the start of the episode
    state: np.ndarray  # (T, D) measured joint positions
    action: np.ndarray  # (T, D) commanded joint positions
    joint_names: list[str]
    camera_keys: list[str]
    info: dict = field(default_factory=dict)
    video: "VideoSource | None" = field(default=None, repr=False)

    @property
    def length(self) -> int:
        return int(self.state.shape[0])

    @property
    def duration(self) -> float:
        return self.length / self.fps

    @property
    def gripper_index(self) -> int | None:
        for i, name in enumerate(self.joint_names):
            if "gripper" in name.lower():
                return i
        return None

    @property
    def body_joints(self) -> list[int]:
        """Indices of the arm joints, i.e. every joint except the gripper."""
        g = self.gripper_index
        return [i for i in range(len(self.joint_names)) if i != g]

    def frame_times(self, n: int) -> np.ndarray:
        """`n` evenly spaced times (s) covering the episode, first and last frame included."""
        last = max(self.length - 1, 0) / self.fps
        if n <= 1:
            return np.array([last])
        return np.linspace(0.0, last, n)

    def frames(
        self,
        times: Sequence[float],
        camera: str | None = None,
        max_side: int | None = None,
    ) -> list[np.ndarray]:
        """RGB uint8 frames (H, W, 3) at episode-relative `times` for one camera."""
        if self.video is None:
            raise RuntimeError("This episode has no video source attached.")
        cam = camera or default_camera(self.camera_keys)
        return self.video.frames(self.index, cam, times, max_side=max_side)


def default_camera(camera_keys: Sequence[str]) -> str:
    """Pick a third-person view if there is one; wrist cameras rarely show task success."""
    if not camera_keys:
        raise ValueError("Dataset has no cameras.")
    for preferred in ("front", "side", "top", "up"):
        for key in camera_keys:
            if key.endswith(preferred):
                return key
    for key in camera_keys:
        if "wrist" not in key:
            return key
    return camera_keys[0]


def resolve_camera(name: str | None, camera_keys: Sequence[str]) -> str:
    """Accept a full key (`observation.images.front`) or its suffix (`front`)."""
    if name is None:
        return default_camera(camera_keys)
    for key in camera_keys:
        if key == name or key.endswith("." + name):
            return key
    raise ValueError(f"Camera {name!r} not found. Available: {list(camera_keys)}")


class VideoSource:
    """Decode frames for (episode, camera, time) from LeRobot v3 packed MP4 files.

    Needs only the per-episode metadata table and the dataset's `video_path` template.
    Local files under `root` are used when present; otherwise the file is opened on the
    Hugging Face Hub through `HfFileSystem` and read with HTTP range requests.
    """

    def __init__(
        self,
        repo_id: str,
        episodes_meta: pd.DataFrame,
        video_path_template: str,
        fps: float,
        root: str | Path | None = None,
        revision: str | None = None,
        max_open: int = 8,
    ):
        self.repo_id = repo_id
        self.meta = episodes_meta.set_index("episode_index", drop=False)
        self.template = video_path_template
        self.fps = float(fps)
        self.root = Path(root) if root else None
        self.revision = revision
        self._open: OrderedDict[str, _OpenVideo] = OrderedDict()
        self._max_open = max_open
        self._lock = threading.Lock()

    # -- file handling -------------------------------------------------------------------
    def relative_path(self, ep_index: int, camera: str) -> str:
        row = self.meta.loc[ep_index]
        return self.template.format(
            video_key=camera,
            chunk_index=int(row[f"videos/{camera}/chunk_index"]),
            file_index=int(row[f"videos/{camera}/file_index"]),
        )

    def is_local(self, ep_index: int, camera: str) -> bool:
        return bool(self.root and (self.root / self.relative_path(ep_index, camera)).exists())

    def _entry(self, rel_path: str) -> "_OpenVideo":
        """Open (or reuse) a container. Call with `self._lock` held."""
        if rel_path in self._open:
            self._open.move_to_end(rel_path)
            return self._open[rel_path]
        entry = _OpenVideo(rel_path)
        self._open[rel_path] = entry
        # Evict least recently used files that no thread is decoding right now.
        for key in list(self._open):
            if len(self._open) <= self._max_open:
                break
            old = self._open[key]
            if old is not entry and not old.lock.locked():
                self._open.pop(key).close()
        return entry

    def _ensure_open(self, entry: "_OpenVideo") -> None:
        """Open the file behind `entry`. Call with `entry.lock` held."""
        if entry.container is not None:
            return
        import av

        local = self.root / entry.rel_path if self.root else None
        if local is not None and local.exists():
            entry.container = av.open(str(local))
        else:
            from huggingface_hub import HfFileSystem

            rev = f"@{self.revision}" if self.revision else ""
            entry.handle = HfFileSystem().open(
                f"datasets/{self.repo_id}{rev}/{entry.rel_path}", "rb", block_size=2**20
            )
            entry.container = av.open(entry.handle)

    def close(self) -> None:
        with self._lock:
            for entry in self._open.values():
                with entry.lock:
                    entry.close()
            self._open.clear()

    # -- decoding ------------------------------------------------------------------------
    def frames(
        self,
        ep_index: int,
        camera: str,
        times: Sequence[float],
        max_side: int | None = None,
        reseek_gap_s: float = 1.5,
    ) -> list[np.ndarray]:
        """Frames nearest to each episode-relative time in `times` (returned in input order).

        Targets are visited in time order. The decoder seeks to the first target and decodes
        forward; when the next target is more than `reseek_gap_s` ahead it seeks again, so
        dense sampling decodes sequentially and sparse sampling only touches a few GOPs.
        """
        if len(times) == 0:
            return []
        row = self.meta.loc[ep_index]
        t0 = float(row[f"videos/{camera}/from_timestamp"])
        t_end = float(row[f"videos/{camera}/to_timestamp"])
        half = 0.5 / self.fps
        order = np.argsort(times)
        targets = [min(t0 + max(float(times[i]), 0.0), t_end - half) for i in order]
        out: list[np.ndarray | None] = [None] * len(times)

        with self._lock:
            entry = self._entry(self.relative_path(ep_index, camera))
            entry.lock.acquire()
        try:
            self._ensure_open(entry)
            container = entry.container
            stream = container.streams.video[0]
            tb = float(stream.time_base)

            def seek(t: float):
                container.seek(int(max(t - half, 0.0) / tb), stream=stream, backward=True, any_frame=False)
                return container.decode(stream)

            k = 0
            decoder = seek(targets[0])
            last_frame = None
            while k < len(targets):
                try:
                    frame = next(decoder)
                except StopIteration:
                    break
                ft = frame.time if frame.time is not None else float(frame.pts) * tb
                last_frame = frame
                # Take this frame for every target it is the closest match to.
                while k < len(targets) and ft >= targets[k] - half:
                    out[order[k]] = _to_rgb(frame, max_side)
                    k += 1
                if k < len(targets) and targets[k] - ft > reseek_gap_s:
                    decoder = seek(targets[k])
            # Targets past the last decodable frame get the last frame.
            while k < len(targets) and last_frame is not None:
                out[order[k]] = _to_rgb(last_frame, max_side)
                k += 1
        finally:
            entry.lock.release()
        if any(f is None for f in out):
            raise RuntimeError(f"Could not decode frames for episode {ep_index}, camera {camera}.")
        return out  # type: ignore[return-value]


def _iter_range(self: "VideoSource", ep_index: int, camera: str, t_start: float, t_end: float,
                max_side: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (episode-relative time, RGB frame) for every frame in [t_start, t_end].

    Times are relative to the episode start; the episode's offset inside the packed video
    (`from_timestamp`) is added here, so callers never deal with absolute file times.
    """
    row = self.meta.loc[ep_index]
    t0 = float(row[f"videos/{camera}/from_timestamp"])
    t_ep_end = float(row[f"videos/{camera}/to_timestamp"])
    half = 0.5 / self.fps
    a = t0 + max(t_start, 0.0)
    b = min(t0 + t_end, t_ep_end - half)
    with self._lock:
        entry = self._entry(self.relative_path(ep_index, camera))
        entry.lock.acquire()
    try:
        self._ensure_open(entry)
        container = entry.container
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        container.seek(int(max(a - half, 0.0) / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            ft = frame.time if frame.time is not None else float(frame.pts) * tb
            if ft < a - half:
                continue
            if ft > b + half:
                break
            yield ft - t0, _to_rgb(frame, max_side)
    finally:
        entry.lock.release()


VideoSource.iter_range = _iter_range  # type: ignore[attr-defined]


def open_video_source(repo_id: str, revision: str | None = None, root: str | Path | None = None):
    """(VideoSource, episodes metadata DataFrame, fps, camera keys) from dataset metadata only.

    Lighter than `DemoDataset`: downloads `meta/` but no joint data and no video.
    """
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    try:
        meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    except NotImplementedError:
        if revision is not None:
            raise
        meta = LeRobotDatasetMetadata(repo_id, root=root, revision="main")
    cols = [c for c in meta.episodes.column_names if not c.startswith("stats/")]
    eps = meta.episodes.select_columns(cols).to_pandas()
    src = VideoSource(repo_id, eps, meta.video_path, meta.fps, root=meta.root, revision=meta.revision)
    return src, eps, float(meta.fps), list(meta.video_keys)


class _OpenVideo:
    """One open video file. Decoding through it is serialized by `lock`."""

    def __init__(self, rel_path: str):
        self.rel_path = rel_path
        self.lock = threading.Lock()
        self.container = None
        self.handle = None

    def close(self) -> None:
        if self.container is not None:
            self.container.close()
        if self.handle is not None:
            self.handle.close()
        self.container = self.handle = None


def _to_rgb(frame, max_side: int | None) -> np.ndarray:
    if max_side and max(frame.width, frame.height) > max_side:
        scale = max_side / max(frame.width, frame.height)
        w = max(2, int(round(frame.width * scale / 2)) * 2)
        h = max(2, int(round(frame.height * scale / 2)) * 2)
        return frame.to_ndarray(format="rgb24", width=w, height=h)
    return frame.to_ndarray(format="rgb24")


def parse_episode_spec(spec: str | None) -> list[int] | None:
    """'0-9,15,20-22' -> [0..9, 15, 20, 21, 22]; None/'' -> None (all episodes)."""
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


class DemoDataset:
    """A LeRobot dataset viewed as a list of `Episode`s.

    Parameters mirror `LeRobotDataset`: pass `episodes` to download and load only a subset,
    and `download_videos=False` to skip video downloads (frames are then streamed on demand).
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: Iterable[int] | None = None,
        download_videos: bool = True,
        revision: str | None = None,
    ):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.repo_id = repo_id
        kwargs = dict(
            root=root,
            episodes=list(episodes) if episodes is not None else None,
            download_videos=download_videos,
        )
        try:
            self.ds = LeRobotDataset(repo_id, revision=revision, **kwargs)
        except NotImplementedError:
            # LeRobot picks a revision from the repo's version tags. Repos whose tags are
            # release numbers (e.g. ArmnetBench's "v1.0") trip its compatibility check
            # (it raises NotImplementedError from inside BackwardCompatibilityError).
            # A branch name skips that check.
            if revision is not None:
                raise
            logger.warning("Version-tag check failed for %s; loading revision 'main' instead.", repo_id)
            self.ds = LeRobotDataset(repo_id, revision="main", **kwargs)
        meta = self.ds.meta
        self.fps = float(meta.fps)
        self.robot_type = meta.robot_type
        self.camera_keys = list(meta.video_keys)
        self.joint_names = list(meta.features[STATE_KEY]["names"] or [])
        cols = [c for c in meta.episodes.column_names if not c.startswith("stats/")]
        self.episodes_meta = meta.episodes.select_columns(cols).to_pandas()

        hf = self.ds.hf_dataset.with_format("numpy")
        ep_col = np.asarray(hf["episode_index"]).astype(np.int64)
        self._state = np.asarray(hf[STATE_KEY], dtype=np.float64)
        self._action = np.asarray(hf[ACTION_KEY], dtype=np.float64)
        self._ts = np.asarray(hf["timestamp"], dtype=np.float64).reshape(-1)
        if not self.joint_names:
            self.joint_names = [f"joint_{i}" for i in range(self._state.shape[1])]

        # Rows of one episode are contiguous; remember each episode's [start, stop).
        order = np.argsort(ep_col, kind="stable")
        if not np.all(order == np.arange(len(order))):
            ep_col, self._state, self._action, self._ts = (
                ep_col[order], self._state[order], self._action[order], self._ts[order]
            )
        ids, starts = np.unique(ep_col, return_index=True)
        stops = np.append(starts[1:], len(ep_col))
        self._spans = {int(i): (int(a), int(b)) for i, a, b in zip(ids, starts, stops)}
        self.episode_ids = [int(i) for i in ids]

        self.video = (
            VideoSource(repo_id, self.episodes_meta, meta.video_path, self.fps, meta.root, self.ds.revision)
            if self.camera_keys and meta.video_path
            else None
        )
        self._meta_by_ep = self.episodes_meta.set_index("episode_index", drop=False)

    def __len__(self) -> int:
        return len(self.episode_ids)

    def task_of(self, ep_index: int) -> str:
        tasks = self._meta_by_ep.loc[ep_index].get("tasks")
        if tasks is None:
            return ""
        if isinstance(tasks, str):
            return tasks
        tasks = list(tasks)
        return str(tasks[0]) if tasks else ""

    def info_of(self, ep_index: int) -> dict:
        row = self._meta_by_ep.loc[ep_index]
        info = {}
        for col in INFO_COLUMNS:
            if col in row.index:
                val = row[col]
                info[col] = val.item() if hasattr(val, "item") else val
        return info

    def episode(self, ep_index: int) -> Episode:
        a, b = self._spans[ep_index]
        ts = self._ts[a:b]
        return Episode(
            index=ep_index,
            task=self.task_of(ep_index),
            fps=self.fps,
            timestamps=ts - ts[0],
            state=self._state[a:b],
            action=self._action[a:b],
            joint_names=self.joint_names,
            camera_keys=self.camera_keys,
            info=self.info_of(ep_index),
            video=self.video,
        )

    def __iter__(self) -> Iterator[Episode]:
        for i in self.episode_ids:
            yield self.episode(i)
