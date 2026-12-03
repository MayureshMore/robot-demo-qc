"""PackedVideo on a real MP4 laid out like LeRobot v3.0: two episodes back to back in one file."""

import av
import numpy as np
import pandas as pd
import pytest

from demo_qc.load import VideoSource
from demo_qc.video import PackedVideo

CAM = "observation.images.front"
FPS = 10
STEP = 6  # frame i is solid grey i * STEP, so a test can tell which frame it got


def grey_index(frame: np.ndarray) -> int:
    return round(float(frame.mean()) / STEP)


@pytest.fixture
def video(tmp_path) -> PackedVideo:
    rel = f"videos/{CAM}/chunk-000/file-000.mp4"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)  # FFmpeg's own encoder: present in every PyAV build
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.gop_size = 5
        # At the default bit rate grey levels drift by up to 4.7 (measured), too close to STEP / 2.
        stream.bit_rate = 2_000_000
        for i in range(40):  # episode 0: frames 0-19, episode 1: frames 20-39
            img = np.full((48, 64, 3), i * STEP, np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    meta = pd.DataFrame(
        {
            "episode_index": [0, 1],
            f"videos/{CAM}/chunk_index": [0, 0],
            f"videos/{CAM}/file_index": [0, 0],
            f"videos/{CAM}/from_timestamp": [0.0, 2.0],
            f"videos/{CAM}/to_timestamp": [2.0, 4.0],
        }
    )
    template = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    return PackedVideo("local/test", meta, template, FPS, root=tmp_path)


def test_is_a_video_source(video):
    assert isinstance(video, VideoSource)


def test_frames_add_the_episode_offset_and_keep_input_order(video):
    times = [1.5, 0.0, 0.5, 1.9]  # out of order on purpose; 0.0 -> 1.9 needs a re-seek
    assert [grey_index(f) for f in video.frames(1, CAM, times)] == [35, 20, 25, 39]
    assert [grey_index(f) for f in video.frames(0, CAM, [0.0, 1.0])] == [0, 10]


def test_times_outside_the_episode_clamp_to_its_ends(video):
    assert [grey_index(f) for f in video.frames(0, CAM, [-1.0, 9.0])] == [0, 19]


def test_iter_range_gives_episode_relative_times(video):
    got = [(round(t, 2), grey_index(f)) for t, f in video.iter_range(1, CAM, 0.5, 0.8)]
    assert got == [(0.5, 25), (0.6, 26), (0.7, 27), (0.8, 28)]


def test_iter_range_stops_at_the_episode_end(video):
    # Episode 1's first frame (file frame 20) sits at exactly episode 0's to_timestamp.
    assert [grey_index(f) for _, f in video.iter_range(0, CAM, 1.5, 9.0)] == [15, 16, 17, 18, 19]
    assert [round(t, 2) for t, _ in video.iter_range(0, CAM, 1.8, 2.0)] == [1.8, 1.9]
    assert [grey_index(f) for _, f in video.iter_range(1, CAM, 1.5, 9.0)] == [35, 36, 37, 38, 39]


def test_a_nan_time_names_the_episode(video):
    with pytest.raises(ValueError, match="episode 0, .* position 1 is NaN"):
        video.frames(0, CAM, [0.5, float("nan")])
    with pytest.raises(ValueError, match="episode 1, .* position 0 is NaN"):
        next(video.iter_range(1, CAM, float("nan"), 1.0))


def test_max_side_scales_down(video):
    (frame,) = video.frames(0, CAM, [0.0], max_side=32)
    assert frame.shape == (24, 32, 3)


def test_files_are_reused_and_closed(video):
    video.frames(0, CAM, [0.0])
    video.frames(1, CAM, [0.0])
    assert len(video._open) == 1  # both episodes live in one file
    video.close()
    assert not video._open
