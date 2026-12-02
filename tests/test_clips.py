"""Clips and screenshots for issues (I6): window, frames, H.264 output, atomic writes."""

import math

import av
import numpy as np
import pytest
from test_video import CAM, grey_index
from test_video import video as packed_video  # noqa: F401  (fixture: a real packed v3.0 MP4)

from demo_qc.clips import clip_window, h264_encoder, write_clip, write_screenshot
from demo_qc.testing import FRONT, FakeVideo

FPS = 10.0
STEP = 5  # frame i of episode ep is solid grey 100 * ep + STEP * i, which survives lossy encoding


# Clip logic is tested with any encoder this PyAV build has; only the H.264 test needs H.264.
CODEC = h264_encoder() or "mpeg4"
needs_h264 = pytest.mark.skipif(h264_encoder() is None, reason="this PyAV build has no H.264 encoder")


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


def test_clip_has_every_frame_of_the_window_at_the_video_fps(tmp_path):
    out = write_clip(grey_video(), 1, FRONT, 0.5, 1.2, tmp_path / "c" / "ep1.mp4", codec=CODEC)
    assert out == tmp_path / "c" / "ep1.mp4"
    assert [frame_in_episode(f, 1) for f in decode(out)] == list(range(5, 13))
    with av.open(str(out)) as f:
        assert f.streams.video[0].average_rate == FPS
    assert list(tmp_path.glob("**/*.partial")) == []


@needs_h264
def test_default_clip_is_browser_playable_h264_mp4(tmp_path):
    out = write_clip(grey_video(), 0, FRONT, 0.0, 1.0, tmp_path / "ep0.mp4")
    with av.open(str(out)) as f:
        stream = f.streams.video[0]
        assert "mp4" in f.format.name
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
    data = out.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")  # +faststart: playback starts before download ends


def test_odd_frame_size_is_cropped_to_even(tmp_path):
    video = FakeVideo({0: 1.0}, fps=FPS, pixel=lambda ep, i: np.full((49, 63, 3), 50, np.uint8))
    (first, *_) = decode(write_clip(video, 0, FRONT, 0.0, 0.5, tmp_path / "odd.mp4", codec=CODEC))
    assert first.shape == (48, 62, 3)


class BrokenVideo(FakeVideo):
    def iter_range(self, *args, **kwargs):
        for k, item in enumerate(super().iter_range(*args, **kwargs)):
            if k == 3:
                raise OSError("network dropped")
            yield item


def test_failed_clip_leaves_no_file(tmp_path):
    out = tmp_path / "ep0.mp4"
    with pytest.raises(OSError, match="network dropped"):
        write_clip(BrokenVideo({0: 1.0}, fps=FPS), 0, FRONT, 0.0, 1.0, out, codec=CODEC)
    assert list(tmp_path.iterdir()) == []


def test_window_with_no_frames_raises(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        write_clip(grey_video(), 0, FRONT, 0.52, 0.58, tmp_path / "ep0.mp4", codec=CODEC)
    assert list(tmp_path.iterdir()) == []


def test_one_frame_window_still_makes_a_clip(tmp_path):
    out = write_clip(grey_video(), 0, FRONT, 0.5, 0.5, tmp_path / "one.mp4", codec=CODEC)
    assert [frame_in_episode(f, 0) for f in decode(out)] == [5]
    with av.open(str(out)) as f:
        assert f.streams.video[0].average_rate == FPS  # the source's rate, not a guess


def test_clip_and_screenshot_from_a_packed_file_use_episode_time(packed_video, tmp_path):  # noqa: F811
    # Episode 1 starts 2 s into the file (frames 20-39); its 0.5-0.8 s are file frames 25-28.
    clip = write_clip(packed_video, 1, CAM, 0.5, 0.8, tmp_path / "ep1.mp4", codec=CODEC)
    direct = [f.mean() for _, f in packed_video.iter_range(1, CAM, 0.5, 0.8)]
    assert [grey_index(f) for _, f in packed_video.iter_range(1, CAM, 0.5, 0.8)] == [25, 26, 27, 28]
    # Re-encoding shifts grey by about 2 (measured), so compare with the frames read directly:
    # each clip frame is within half a step (3) of its source frame, not of a neighbour.
    got = [f.mean() for f in decode(clip)]
    assert len(got) == len(direct)
    assert all(abs(g - d) < 3 for g, d in zip(got, direct, strict=True))
    shot = write_screenshot(packed_video, 1, CAM, 1.0, tmp_path / "ep1.jpg")
    assert [grey_index(f) for f in decode(shot)] == [30]
