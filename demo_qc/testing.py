"""Test helpers for every workstream: synthetic episodes and an in-memory video source.

Use these instead of downloading a dataset. FakeVideo packs episodes back to back, like one
LeRobot v3.0 video file, and each frame encodes its global frame number, so a test can check
which frame came back with `frame_number(frame)`. For a real encoded file, use the
`packed_video` fixture (tests/conftest.py, built by `packed_mp4`) and `grey_index(frame)`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np

from demo_qc.load import Episode

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FRONT = "observation.images.front"


def make_episode(
    index: int = 0,
    *,
    task: str = "Pick up the cube",
    fps: float = 30.0,
    duration_s: float = 10.0,
    state: np.ndarray | None = None,
    action: np.ndarray | None = None,
    info: dict | None = None,
    video=None,
    seed: int = 0,
) -> Episode:
    """A smooth synthetic episode. Pass `state` (T, D) to shape the motion yourself.

    `action` defaults to the next frame's state: the commanded position leads the measured one.
    """
    if state is None:
        t = np.arange(int(round(duration_s * fps)) + 1) / fps
        phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(SO101_JOINTS))
        state = 20 * np.sin(2 * np.pi * 0.2 * t[:, None] + phase)
    state = np.asarray(state, dtype=float)
    action = np.vstack([state[1:], state[-1:]]) if action is None else np.asarray(action, dtype=float)
    d = state.shape[1]
    return Episode(
        index=index,
        task=task,
        fps=fps,
        timestamps=np.arange(len(state)) / fps,
        state=state,
        action=action,
        joint_names=SO101_JOINTS if d == len(SO101_JOINTS) else [f"joint_{i}" for i in range(d)],
        camera_keys=[FRONT],
        info=dict(info or {}),
        video=video,
    )


class FakeVideo:
    """In-memory VideoSource. Episodes sit back to back in one 'file' per camera.

    `pixel(ep_index, frame_in_episode)` can return your own (H, W, 3) frame, for example to fake
    a frozen or dark camera.

    Like `make_episode`, an episode of d seconds has round(d * fps) + 1 frames, from 0 to d
    inclusive. A real packed episode of d seconds has one frame fewer: it ends at d - 1 / fps,
    and the next episode's first frame sits at d. So the fake cannot catch an off-by-one at
    the end of an episode; test that on a real packed MP4.
    """

    def __init__(
        self,
        durations: dict[int, float],
        fps: float = 30.0,
        size: tuple[int, int] = (48, 64),
        cameras: Sequence[str] = (FRONT,),
        pixel: Callable[[int, int], np.ndarray] | None = None,
    ) -> None:
        self.fps, self.size, self.cameras, self.pixel = fps, size, tuple(cameras), pixel
        self.n_frames = {ep: int(round(d * fps)) + 1 for ep, d in sorted(durations.items())}
        self.offset, n = {}, 0
        for ep, k in self.n_frames.items():
            self.offset[ep], n = n, n + k

    def _frame(self, ep: int, camera: str, i: int, max_side: int | None) -> np.ndarray:
        if camera not in self.cameras:
            raise KeyError(f"no camera {camera!r}; have {self.cameras}")
        if self.pixel is not None:
            img = np.asarray(self.pixel(ep, i), dtype=np.uint8)
        else:
            g = self.offset[ep] + i
            img = np.empty((*self.size, 3), dtype=np.uint8)
            img[..., 0], img[..., 1], img[..., 2] = g % 256, g // 256 % 256, 128
        if max_side and max(img.shape[:2]) > max_side:
            step = int(np.ceil(max(img.shape[:2]) / max_side))
            img = img[::step, ::step]
        return img

    def frames(
        self, ep_index: int, camera: str, times: Sequence[float], max_side: int | None = None
    ) -> list[np.ndarray]:
        last = self.n_frames[ep_index] - 1
        return [self._frame(ep_index, camera, int(np.clip(round(t * self.fps), 0, last)), max_side) for t in times]

    def iter_range(
        self, ep_index: int, camera: str, t_start: float, t_end: float, max_side: int | None = None
    ) -> Iterator[tuple[float, np.ndarray]]:
        first = max(0, int(np.ceil(t_start * self.fps - 1e-9)))
        last = min(self.n_frames[ep_index] - 1, int(np.floor(t_end * self.fps + 1e-9)))
        for i in range(first, last + 1):
            yield i / self.fps, self._frame(ep_index, camera, i, max_side)


def frame_number(frame: np.ndarray) -> int:
    """The global frame number a FakeVideo frame encodes."""
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


GREY_STEP = 6  # in packed_mp4, file frame i is solid grey i * GREY_STEP


def grey_index(frame: np.ndarray) -> int:
    """The file frame number of a `packed_mp4` frame, read back from its grey level."""
    return round(float(frame.mean()) / GREY_STEP)


def packed_mp4(root, camera: str = FRONT, fps: int = 10):
    """A real PackedVideo: one MP4 under `root` laid out like LeRobot v3.0, two episodes back to back.

    Episode 0 is file frames 0-19 (0-2 s), episode 1 is frames 20-39 (2-4 s), and file frame i is
    solid grey i * GREY_STEP, so `grey_index` tells which frame came back. Use the `packed_video`
    fixture in tests/conftest.py rather than calling this directly.
    """
    from pathlib import Path

    import av
    import pandas as pd

    from demo_qc.video import PackedVideo

    path = Path(root) / f"videos/{camera}/chunk-000/file-000.mp4"
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)  # FFmpeg's own encoder: present in every PyAV build
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.gop_size = 5
        # At the default bit rate grey levels drift by up to 4.7 (measured), too close to GREY_STEP / 2.
        stream.bit_rate = 2_000_000
        for i in range(40):
            img = np.full((48, 64, 3), i * GREY_STEP, np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    meta = pd.DataFrame(
        {
            "episode_index": [0, 1],
            f"videos/{camera}/chunk_index": [0, 0],
            f"videos/{camera}/file_index": [0, 0],
            f"videos/{camera}/from_timestamp": [0.0, 2.0],
            f"videos/{camera}/to_timestamp": [2.0, 4.0],
        }
    )
    template = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    return PackedVideo("local/test", meta, template, fps, root=root)
