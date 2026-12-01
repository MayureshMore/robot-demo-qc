"""Clips and screenshots for issues (I6).

Every time here is episode-relative seconds; the VideoSource adds the episode's offset in a
packed file (decision D3). Clips are H.264 MP4 (yuv420p, `+faststart`) so browsers play them,
and screenshots are JPEG. Both go through PyAV, with no system ffmpeg, and are written to
`<name>.partial` and renamed, so a crash never leaves a half file under the final name.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from demo_qc.load import VideoSource
from demo_qc.schema import _atomic_write


def clip_window(t_sec: float, duration_s: float, before: float = 5.0, after: float = 5.0) -> tuple[float, float]:
    """(start, end) around `t_sec`, clamped to [0, duration_s]. NaN means the episode's end."""
    t = duration_s if math.isnan(t_sec) else min(max(t_sec, 0.0), duration_s)
    return max(0.0, t - before), min(duration_s, t + after)


def write_screenshot(video: VideoSource, ep_index: int, camera: str, t_sec: float, out_path: Path) -> Path:
    """JPEG of the frame nearest `t_sec`."""
    (rgb,) = video.frames(ep_index, camera, [t_sec])
    return _write_or_clean(out_path, lambda tmp: tmp.write_bytes(_jpeg(rgb)))


def _jpeg(rgb: np.ndarray) -> bytes:
    ctx = av.CodecContext.create("mjpeg", "w")
    ctx.height, ctx.width = rgb.shape[:2]
    ctx.pix_fmt, ctx.time_base = "yuvj420p", Fraction(1, 1)
    ctx.qmin = ctx.qmax = 2  # near-lossless; a screenshot is small either way
    packets = ctx.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")) + ctx.encode(None)
    return b"".join(bytes(p) for p in packets)


def _write_or_clean(out_path: Path, write: Callable[[Path], object]) -> Path:
    """`schema._atomic_write`, plus: a failed write leaves no `.partial` behind."""
    out_path = Path(out_path)
    try:
        return _atomic_write(out_path, write)
    except BaseException:
        out_path.with_name(out_path.name + ".partial").unlink(missing_ok=True)
        raise
