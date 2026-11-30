"""Cut issue clips and screenshots from LeRobot v3 packed videos.

Uses PyAV, which bundles FFmpeg with the dav1d AV1 decoder and the x264 H.264 encoder, so no
system ffmpeg is needed. Clips are re-encoded to H.264 (`preset veryfast`, yuv420p,
`+faststart`) so every browser can play them. Files are written to a temporary name and
renamed into place, so a crash never leaves a half-written clip behind under its final name.
"""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import numpy as np

H264_ENCODERS = ("libx264", "h264_videotoolbox", "libopenh264")


def pick_encoder() -> str:
    import av

    for name in H264_ENCODERS:
        try:
            av.codec.Codec(name, "w")
            return name
        except Exception:
            continue
    raise RuntimeError("No H.264 encoder available in this PyAV build.")


def clip_window(t_sec: float, duration_s: float, before: float = 5.0, after: float = 5.0) -> tuple[float, float]:
    """[start, end] around `t_sec`, clamped to the episode."""
    if not np.isfinite(t_sec):
        t_sec = duration_s
    t = float(np.clip(t_sec, 0.0, duration_s))
    return max(0.0, t - before), min(duration_s, t + after)


def _even(x: int) -> int:
    return max(2, x - x % 2)


def write_clip(video, ep_index: int, camera: str, t_start: float, t_end: float, out_path: str | Path,
               fps: float, max_side: int = 640, crf: int = 23) -> Path:
    """Re-encode episode-relative [t_start, t_end] of one camera to an H.264 MP4."""
    import av

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    encoder = pick_encoder()
    n = 0
    try:
        with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as out:
            stream = None
            for _, rgb in video.iter_range(ep_index, camera, t_start, t_end, max_side=max_side):
                if stream is None:
                    stream = out.add_stream(encoder, rate=Fraction(round(fps * 1000), 1000))
                    stream.width, stream.height = _even(rgb.shape[1]), _even(rgb.shape[0])
                    stream.pix_fmt = "yuv420p"
                    if encoder == "libx264":
                        stream.options = {"preset": "veryfast", "crf": str(crf)}
                img = rgb[: stream.height, : stream.width]
                for pkt in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")):
                    out.mux(pkt)
                n += 1
            if stream is not None:
                for pkt in stream.encode():
                    out.mux(pkt)
        if n == 0:
            raise RuntimeError(f"No frames decoded for episode {ep_index} between {t_start:.2f} and {t_end:.2f} s")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


def write_screenshot(video, ep_index: int, camera: str, t_sec: float, out_path: str | Path, max_side: int = 960) -> Path:
    from PIL import Image

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = video.frames(ep_index, camera, [max(float(t_sec), 0.0)], max_side=max_side)[0]
    tmp = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    Image.fromarray(frame).save(tmp, format="JPEG", quality=88)
    os.replace(tmp, out_path)
    return out_path


def media_ok(path: str | Path | None) -> bool:
    return bool(path) and Path(path).is_file() and Path(path).stat().st_size > 0


def probe_clip(path: str | Path) -> dict:
    """Codec, size, frame count and duration of a clip (for checks and tests)."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        n = sum(1 for _ in c.decode(s))
        return {"codec": s.codec_context.name, "width": s.width, "height": s.height, "frames": n,
                "duration_s": float(c.duration / 1e6) if c.duration else None}
