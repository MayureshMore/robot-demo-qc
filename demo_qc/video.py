"""Decode frames from LeRobot v3.0 packed MP4 files (the real VideoSource, I1).

LeRobot v3.0 stores many episodes back to back in one MP4 per camera. Each episode's row in
`meta/episodes` gives its file (`videos/<camera>/chunk_index`, `file_index`) and where it starts
and ends in that file (`from_timestamp`, `to_timestamp`). `PackedVideo` adds `from_timestamp`
here, once (decision D3), so every caller works in episode-relative seconds.

Local files are used when present; otherwise the file is opened on the Hugging Face Hub and read
with HTTP range requests, so three frames from a large video cost a few MB, not the whole file.
No LeRobot import: the Space can use this without PyTorch.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd


class PackedVideo:
    """VideoSource over one dataset's packed MP4 files."""

    def __init__(
        self,
        repo_id: str,
        episodes_meta: pd.DataFrame,
        video_path_template: str,
        fps: float,
        root: str | Path | None = None,
        revision: str | None = None,
        max_open: int = 8,
    ) -> None:
        self.repo_id, self.revision = repo_id, revision
        self.meta = episodes_meta.set_index("episode_index", drop=False)
        self.template = video_path_template
        self.fps = float(fps)
        self.root = Path(root) if root else None
        self._open: OrderedDict[str, _OpenFile] = OrderedDict()
        self._max_open = max_open
        self._lock = threading.Lock()

    def relative_path(self, ep_index: int, camera: str) -> str:
        row = self.meta.loc[ep_index]
        return self.template.format(
            video_key=camera,
            chunk_index=int(row[f"videos/{camera}/chunk_index"]),
            file_index=int(row[f"videos/{camera}/file_index"]),
        )

    def _span(self, ep_index: int, camera: str) -> tuple[float, float]:
        row = self.meta.loc[ep_index]
        return float(row[f"videos/{camera}/from_timestamp"]), float(row[f"videos/{camera}/to_timestamp"])

    def _acquire(self, ep_index: int, camera: str) -> _OpenFile:
        """The open file for this episode and camera, locked for the caller. Least recently used
        files that no thread is decoding are closed beyond `max_open`."""
        rel = self.relative_path(ep_index, camera)
        with self._lock:
            entry = self._open.get(rel)
            if entry is None:
                entry = self._open[rel] = _OpenFile(rel)
            self._open.move_to_end(rel)
            for key in list(self._open):
                if len(self._open) <= self._max_open:
                    break
                old = self._open[key]
                if old is not entry and not old.lock.locked():
                    self._open.pop(key).close()
            entry.lock.acquire()
        try:
            entry.ensure_open(self.root, self.repo_id, self.revision)
        except BaseException:
            entry.lock.release()
            raise
        return entry

    def close(self) -> None:
        with self._lock:
            for entry in self._open.values():
                with entry.lock:
                    entry.close()
            self._open.clear()

    def frames(
        self,
        ep_index: int,
        camera: str,
        times: Sequence[float],
        max_side: int | None = None,
        reseek_gap_s: float = 1.5,
    ) -> list[np.ndarray]:
        """The frame nearest to each episode-relative time, in the order of `times`.

        Targets are visited in time order: seek to the first, decode forward, and seek again only
        when the next target is more than `reseek_gap_s` ahead. Dense sampling decodes in one
        pass; sparse sampling touches only a few keyframe groups.
        """
        if len(times) == 0:
            return []
        _require_times(ep_index, camera, times)
        t0, t_end = self._span(ep_index, camera)
        half = 0.5 / self.fps
        order = np.argsort(times, kind="stable")
        targets = [min(t0 + max(float(times[i]), 0.0), t_end - half) for i in order]
        out: list[np.ndarray | None] = [None] * len(times)
        entry = self._acquire(ep_index, camera)
        try:
            stream = entry.container.streams.video[0]
            tb = float(stream.time_base)
            decoder = entry.seek(targets[0] - half)
            k, last = 0, None
            while k < len(targets):
                frame = next(decoder, None)
                if frame is None:
                    break
                ft = frame.time if frame.time is not None else float(frame.pts) * tb
                last = frame
                while k < len(targets) and ft >= targets[k] - half:
                    out[order[k]] = _to_rgb(frame, max_side)
                    k += 1
                if k < len(targets) and targets[k] - ft > reseek_gap_s:
                    decoder = entry.seek(targets[k] - half)
            while k < len(targets) and last is not None:  # past the last decodable frame
                out[order[k]] = _to_rgb(last, max_side)
                k += 1
        finally:
            entry.lock.release()
        if any(f is None for f in out):
            raise RuntimeError(f"could not decode episode {ep_index}, camera {camera}")
        return out  # type: ignore[return-value]

    def iter_range(
        self, ep_index: int, camera: str, t_start: float, t_end: float, max_side: int | None = None
    ) -> Iterator[tuple[float, np.ndarray]]:
        """(episode-relative time, frame) for every frame with t_start <= time <= t_end.

        Stops at the episode's last frame, one frame before `to_timestamp`: the next episode's
        first frame sits at exactly `to_timestamp` and is never returned.
        The file stays locked until the iteration ends or the iterator is closed.
        """
        _require_times(ep_index, camera, (t_start, t_end))
        t0, ep_end = self._span(ep_index, camera)
        half = 0.5 / self.fps
        a, b = t0 + max(t_start, 0.0), min(t0 + t_end, ep_end - 1.0 / self.fps)
        entry = self._acquire(ep_index, camera)
        try:
            tb = float(entry.container.streams.video[0].time_base)
            for frame in entry.seek(a - half):
                ft = frame.time if frame.time is not None else float(frame.pts) * tb
                if ft < a - half:
                    continue
                if ft > b + half:
                    break
                yield ft - t0, _to_rgb(frame, max_side)
        finally:
            entry.lock.release()


class _OpenFile:
    """One open video file. Decoding through it is serialized by `lock`."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.lock = threading.Lock()
        self.container = None
        self.handle = None

    def ensure_open(self, root: Path | None, repo_id: str, revision: str | None) -> None:
        if self.container is not None:
            return
        import av

        local = root / self.rel_path if root else None
        if local is not None and local.exists():
            self.container = av.open(str(local))
        else:
            from huggingface_hub import HfFileSystem

            rev = f"@{revision}" if revision else ""
            self.handle = HfFileSystem().open(f"datasets/{repo_id}{rev}/{self.rel_path}", "rb", block_size=2**20)
            self.container = av.open(self.handle)

    def seek(self, t: float):
        """Decoder positioned at the keyframe at or before file time `t` (seconds)."""
        stream = self.container.streams.video[0]
        self.container.seek(int(max(t, 0.0) / float(stream.time_base)), stream=stream, backward=True)
        return self.container.decode(stream)

    def close(self) -> None:
        if self.container is not None:
            self.container.close()
        if self.handle is not None:
            self.handle.close()
        self.container = self.handle = None


def _require_times(ep_index: int, camera: str, times: Sequence[float]) -> None:
    """Raise on a NaN time, naming the episode, rather than failing later inside `seek`."""
    bad = [i for i, t in enumerate(times) if np.isnan(float(t))]
    if bad:
        raise ValueError(f"episode {ep_index}, camera {camera}: time at position {bad[0]} is NaN")


def _to_rgb(frame, max_side: int | None) -> np.ndarray:
    if max_side and max(frame.width, frame.height) > max_side:
        scale = max_side / max(frame.width, frame.height)
        w = max(2, int(round(frame.width * scale / 2)) * 2)
        h = max(2, int(round(frame.height * scale / 2)) * 2)
        return frame.to_ndarray(format="rgb24", width=w, height=h)
    return frame.to_ndarray(format="rgb24")
