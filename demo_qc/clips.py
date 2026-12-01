"""Clips and screenshots for issues (I6).

Every time here is episode-relative seconds; the VideoSource adds the episode's offset in a
packed file (decision D3). Clips are H.264 MP4 (yuv420p, `+faststart`) so browsers play them,
and screenshots are JPEG. Both go through PyAV, with no system ffmpeg, and are written to
`<name>.partial` and renamed, so a crash never leaves a half file under the final name.
"""

from __future__ import annotations

import math


def clip_window(t_sec: float, duration_s: float, before: float = 5.0, after: float = 5.0) -> tuple[float, float]:
    """(start, end) around `t_sec`, clamped to [0, duration_s]. NaN means the episode's end."""
    t = duration_s if math.isnan(t_sec) else min(max(t_sec, 0.0), duration_s)
    return max(0.0, t - before), min(duration_s, t + after)
