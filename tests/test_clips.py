"""Clips and screenshots for issues (I6): window, frames, H.264 output, atomic writes."""

import math

import av
import numpy as np
import pytest

from demo_qc.clips import clip_window, write_screenshot
from demo_qc.testing import FRONT, FakeVideo

FPS = 10.0
STEP = 5  # frame i of episode ep is solid grey 100 * ep + STEP * i, which survives lossy encoding


def grey_video(**kw) -> FakeVideo:
    """Episode 0 is 1 s (11 frames), episode 1 is 2 s (21 frames), packed back to back."""
    pixel = lambda ep, i: np.full((48, 64, 3), 100 * ep + STEP * i, np.uint8)  # noqa: E731
    return FakeVideo({0: 1.0, 1: 2.0}, fps=FPS, pixel=pixel, **kw)


def frame_in_episode(frame: np.ndarray, ep: int) -> int:
    return round((float(frame.mean()) - 100 * ep) / STEP)


def decode(path) -> list[np.ndarray]:
    with av.open(str(path)) as f:
        return [fr.to_ndarray(format="rgb24") for fr in f.decode(video=0)]


@pytest.mark.parametrize(
    ("t_sec", "duration", "window"),
    [
        (10.0, 30.0, (5.0, 15.0)),  # room on both sides
        (2.0, 30.0, (0.0, 7.0)),  # clamped at the start
        (28.0, 30.0, (23.0, 30.0)),  # clamped at the end
        (4.0, 6.0, (0.0, 6.0)),  # episode shorter than the window
        (-3.0, 30.0, (0.0, 5.0)),  # a time before the episode counts as its start
        (99.0, 30.0, (25.0, 30.0)),  # a time after it counts as its end
    ],
)
def test_clip_window_is_5s_each_side_clamped_to_the_episode(t_sec, duration, window):
    assert clip_window(t_sec, duration) == pytest.approx(window)


def test_clip_window_without_a_time_shows_the_end():
    # A judge failure has no worst moment; a missing scan time reads as NaN. Both show the end.
    assert clip_window(math.nan, 30.0) == pytest.approx((25.0, 30.0))


def test_clip_window_custom_margins():
    assert clip_window(10.0, 30.0, before=2.0, after=1.0) == pytest.approx((8.0, 11.0))


def test_screenshot_is_a_jpeg_of_the_frame_at_t_sec(tmp_path):
    out = write_screenshot(grey_video(), 1, FRONT, 1.5, tmp_path / "shots" / "ep1.jpg")
    assert out == tmp_path / "shots" / "ep1.jpg"
    assert out.read_bytes()[:2] == b"\xff\xd8"  # JPEG start-of-image marker
    (frame,) = decode(out)
    assert frame.shape == (48, 64, 3)
    assert frame_in_episode(frame, 1) == 15
    assert list(tmp_path.glob("**/*.partial")) == []
