import numpy as np
import pandas as pd
import pytest

from demo_qc.load import (
    DemoDataset,
    Episode,
    VideoSource,
    default_camera,
    parse_episode_spec,
    resolve_camera,
)
from demo_qc.testing import FRONT, FakeVideo, frame_number, make_episode


def test_make_episode_shapes_and_timing():
    ep = make_episode(duration_s=2.0, fps=10.0)
    assert ep.length == 21 and ep.duration == pytest.approx(2.0)
    assert ep.state.shape == ep.action.shape == (21, 6)
    np.testing.assert_allclose(ep.action[:-1], ep.state[1:])  # commanded leads measured by one frame


def test_episode_rejects_mismatched_lengths():
    ep = make_episode(duration_s=1.0)
    with pytest.raises(ValueError):
        Episode(0, "t", 30.0, ep.timestamps[:-1], ep.state, ep.action, ep.joint_names, [FRONT])


@pytest.mark.parametrize(
    "info, source, label",
    [
        ({}, "human", ""),
        ({"policy_type": "teleoperated", "success_class": "successful"}, "human", "successful"),
        ({"policy_type": "act", "success_class": "failure"}, "policy:act", "failure"),
    ],
)
def test_source_and_label_for_the_scan_csv(info, source, label):
    ep = make_episode(info=info)
    assert (ep.source, ep.label) == (source, label)


def test_fake_video_is_a_video_source():
    assert isinstance(FakeVideo({0: 1.0}), VideoSource)


def test_frames_use_the_episode_offset_in_the_packed_file():
    video = FakeVideo({0: 2.0, 1: 3.0}, fps=10.0)  # episode 0 has 21 frames: global 0..20
    first, mid = video.frames(1, FRONT, [0.0, 1.0])
    assert frame_number(first) == 21 and frame_number(mid) == 31
    assert [frame_number(f) for f in video.frames(0, FRONT, [5.0, -1.0])] == [20, 0]  # clamped


def test_iter_range_yields_episode_relative_times():
    video = FakeVideo({0: 2.0, 1: 3.0}, fps=10.0)
    got = [(t, frame_number(f)) for t, f in video.iter_range(1, FRONT, 0.5, 0.8)]
    assert got == [(0.5, 26), (0.6, 27), (0.7, 28), (0.8, 29)]


def test_max_side_and_custom_pixels():
    dark = FakeVideo({0: 1.0}, size=(100, 200), pixel=lambda ep, i: np.zeros((100, 200, 3)))
    (frame,) = dark.frames(0, FRONT, [0.5], max_side=50)
    assert max(frame.shape[:2]) <= 50 and frame.max() == 0
    with pytest.raises(KeyError):
        dark.frames(0, "observation.images.top", [0.0])


def _meta():
    return pd.DataFrame(
        {
            "episode_index": [3, 7],
            "tasks": [["Pick up the cube"], ["Put the cube in the bowl"]],
            "success_class": ["successful", "failure"],
            "policy_type": ["teleoperated", "act"],
        }
    )


def test_from_arrays_slices_unsorted_rows_into_episodes():
    # rows arrive shuffled: episode 7 first, episode 3's frames out of order
    ep_col = [7, 7, 3, 3, 3]
    ts = [10.0, 10.1, 5.2, 5.0, 5.1]
    state = np.array([[70.0], [71.0], [32.0], [30.0], [31.0]])
    ds = DemoDataset.from_arrays("local/test", 10.0, _meta(), ep_col, ts, state, state + 0.5)
    assert ds.episode_ids == [3, 7] and len(ds) == 2
    ep = ds.episode(3)
    np.testing.assert_allclose(ep.timestamps, [0.0, 0.1, 0.2])  # sorted and starting at 0
    np.testing.assert_allclose(ep.state[:, 0], [30.0, 31.0, 32.0])
    assert ep.joint_names == ["joint_0"] and ep.task == "Pick up the cube"
    assert (ep.source, ep.label) == ("human", "successful")
    assert (ds.episode(7).source, ds.episode(7).label) == ("policy:act", "failure")
    assert [e.index for e in ds] == [3, 7]


def test_cameras_and_episode_specs():
    keys = ["observation.images.wrist", "observation.images.front"]
    assert default_camera(keys) == "observation.images.front"
    assert default_camera(["observation.images.wrist", "observation.images.cam2"]) == "observation.images.cam2"
    assert resolve_camera("wrist", keys) == "observation.images.wrist"
    with pytest.raises(ValueError):
        resolve_camera("top", keys)
    assert parse_episode_spec("0-2, 5,4") == [0, 1, 2, 4, 5] and parse_episode_spec("") is None


def test_episode_frames_need_a_video_and_resolve_the_camera():
    with pytest.raises(RuntimeError):
        make_episode().frames([0.0])
    ep = make_episode(index=1, video=FakeVideo({0: 1.0, 1: 1.0}, fps=10.0), fps=10.0, duration_s=1.0)
    (frame,) = ep.frames([0.0], camera="front")
    assert frame_number(frame) == 11
