"""Clips and screenshots for issues (I6).

Every time here is episode-relative seconds; the VideoSource adds the episode's offset in a
packed file (decision D3). Clips are H.264 MP4 (yuv420p, `+faststart`) so browsers play them,
and screenshots are JPEG. Both go through PyAV, with no system ffmpeg, and are written to
`<name>.partial` and renamed, so a crash never leaves a half file under the final name.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from contextlib import closing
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


H264_ENCODERS = ("libx264", "libopenh264", "h264_videotoolbox")  # in order of preference


def h264_encoder() -> str | None:
    """The first H.264 encoder this PyAV build has, or None."""
    for name in H264_ENCODERS:
        try:
            av.codec.Codec(name, "w")
            return name
        except av.codec.codec.UnknownCodecError:
            continue
    return None


def write_clip(
    video: VideoSource,
    ep_index: int,
    camera: str,
    t_start: float,
    t_end: float,
    out_path: Path,
    *,
    codec: str | None = None,
) -> Path:
    """MP4 of every frame with t_start <= time <= t_end, at the video's frame rate.

    `codec` defaults to H.264 (`h264_encoder()`); tests may pass another encoder. Odd frame
    sizes are cropped by one pixel, since yuv420p needs even sizes.
    """
    codec = codec or h264_encoder()
    if codec is None:
        raise RuntimeError("this PyAV build has no H.264 encoder")
    with closing(video.iter_range(ep_index, camera, t_start, t_end)) as frames:
        head = list(itertools.islice(frames, 2))  # two frame times give the frame rate
        if not head:
            raise ValueError(f"no frames in episode {ep_index}, {camera}, {t_start}-{t_end} s")
        if len(head) == 2:
            rate = Fraction(1 / (head[1][0] - head[0][0])).limit_denominator(1001)
        else:  # one frame: the source's rate if it says (PackedVideo and FakeVideo do), else 30
            rate = Fraction(getattr(video, "fps", None) or 30).limit_denominator(1001)
        h, w = (d - d % 2 for d in head[0][1].shape[:2])

        def write(tmp: Path) -> None:
            with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as out:
                stream = out.add_stream(codec, rate=rate, options={"preset": "veryfast"} if codec == "libx264" else {})
                stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
                for i, (_, rgb) in enumerate(itertools.chain(head, frames)):
                    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb[:h, :w]), format="rgb24")
                    frame.pts, frame.time_base = i, 1 / rate
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())

        return _write_or_clean(out_path, write)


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
