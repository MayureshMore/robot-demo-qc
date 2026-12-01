"""Clips and screenshots for issues (I6): window, frames, H.264 output, atomic writes."""

import math

import pytest

from demo_qc.clips import clip_window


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
