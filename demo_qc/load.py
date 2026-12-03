"""Episodes and video access (I1). The real dataset loader and video reader arrive in #3."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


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
        policy = str(self.info.get("policy_type") or "teleoperated")
        return "human" if policy == "teleoperated" else f"policy:{policy}"

    @property
    def label(self) -> str:
        """Scan CSV `label`: the operator's success_class, or '' if the dataset has none (D1)."""
        return str(self.info.get("success_class") or "")
