"""The scan's HTML report (#15): one self-contained file, no external assets.

Charts are inline SVG and thumbnails are base64 JPEGs, so the report can be committed as an
example, attached to an issue or opened offline. Everything in it comes from the scan CSV and
the thresholds profile the scan used; frames come from the dataset's videos.
"""

from __future__ import annotations

import base64
import html
import io
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from demo_qc.schema import CHECK_NAMES

CHECK_LABELS = {
    "idle": "Idle time",
    "jerk": "Jerkiness",
    "regrasp": "Re-grasps",
    "length": "Length outlier",
    "camera": "Frozen/dark camera",
    "tracking": "Tracking error",
    "limits": "Joint limits",
}
# Scan columns with a threshold, per check (a check flags when any of its columns is over).
CHECK_SCORES = {
    "idle": ("idle_share", "idle_max_pause_s"),
    "jerk": ("jerk",),
    "regrasp": ("regrasps",),
    "length": ("length_z",),
    "camera": ("camera_frozen", "camera_dark"),
    "tracking": ("tracking_err",),
    "limits": ("joint_limit_share",),
}


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def flag_counts(scan: pd.DataFrame) -> dict[str, int]:
    """Episodes flagged by each check."""
    lists = scan["flags"].fillna("").map(lambda s: s.split(";") if s else [])
    return {name: int(lists.map(lambda f, n=name: n in f).sum()) for name in CHECK_NAMES}


def worst_severity(row: pd.Series, thresholds: dict[str, float]) -> float:
    """Largest severity over the row's flagged checks; 0 if none.

    Read from the scan's `sev_<check>` columns, the checks' own severity (which handles jerk's
    log scale and regrasp's extra closes). A scan without them falls back to score / threshold
    (|z| for length).
    """
    flagged = [f for f in str(row.get("flags") or "").split(";") if f]
    if flagged and all(f"sev_{name}" in row.index for name in flagged):
        sev = [float(row[f"sev_{name}"]) for name in flagged]
        return max((s for s in sev if not math.isnan(s)), default=0.0)
    best = 0.0
    for name in flagged:
        for col in CHECK_SCORES[name]:
            v, th = row.get(col), thresholds.get(col)
            if v is None or th is None or not math.isfinite(float(v)):
                continue
            v = abs(float(v)) if col == "length_z" else float(v)
            best = max(best, v / th if th > 0 else (math.inf if v > th else 0.0))
    return best


def worst_episodes(scan: pd.DataFrame, thresholds: dict[str, float], n: int = 10) -> pd.DataFrame:
    """The `n` flagged episodes with the most flags, ties broken by the worst severity."""
    df = scan[scan["flags"].fillna("") != ""].copy()
    df["n_flags_"] = df["flags"].map(lambda s: len(s.split(";")))
    df["severity_"] = [worst_severity(row, thresholds) for _, row in df.iterrows()]
    return df.sort_values(["n_flags_", "severity_", "episode_index"], ascending=[False, False, True]).head(n)


def bar_chart_svg(counts: dict[str, int], total: int, width: int = 520) -> str:
    """Horizontal bars: episodes flagged per check, with count and share at the bar end."""
    row_h, gap, left, right = 22, 8, 150, 90
    height = len(counts) * (row_h + gap)
    top = max(max(counts.values(), default=0), 1)
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Episodes flagged per check">']
    for i, (name, v) in enumerate(counts.items()):
        y = i * (row_h + gap)
        w = 0 if v == 0 else max(3.0, (width - left - right) * v / top)
        pct = 100.0 * v / total if total else 0.0
        label = CHECK_LABELS[name]
        parts.append(f"<g><title>{_esc(f'{label}: {v} of {total} episodes ({pct:.1f}%)')}</title>")
        parts.append(f'<text x="{left - 10}" y="{y + row_h / 2}" dy="0.35em" text-anchor="end">{_esc(label)}</text>')
        parts.append(f'<rect class="bar" x="{left}" y="{y}" width="{w:.1f}" height="{row_h}" rx="3"/>')
        parts.append(f'<text x="{left + w + 8:.1f}" y="{y + row_h / 2}" dy="0.35em">{v} ({pct:.0f}%)</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def jpeg_data_uri(frame: np.ndarray, quality: int = 70) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def strip_times(duration: float, worst_t: float, n: int = 6) -> tuple[list[float], int | None]:
    """`n` evenly spaced times; the one nearest `worst_t` is replaced by it. Returns (times, its index)."""
    times = [float(t) for t in np.linspace(0.0, duration, n)]
    if not math.isfinite(worst_t):
        return times, None
    i = int(np.argmin([abs(t - worst_t) for t in times]))
    times[i] = float(worst_t)
    return times, i


def thumbnail_strip(ep, worst_t: float, n: int = 6, max_side: int = 160) -> str:
    """HTML for one episode's strip; the frame at the worst moment gets the `worst` class."""
    times, worst_i = strip_times(ep.duration, worst_t, n)
    frames = ep.frames(times, max_side=max_side)
    cells = []
    for i, (t, f) in enumerate(zip(times, frames, strict=True)):
        cls, note = ("thumb worst", " · worst") if i == worst_i else ("thumb", "")
        cells.append(
            f'<figure class="{cls}"><img src="{jpeg_data_uri(f)}" alt="frame at {t:.1f} s">'
            f"<figcaption>{t:.1f} s{note}</figcaption></figure>"
        )
    return '<div class="strip">' + "".join(cells) + "</div>"


def _fmt(v, spec: str = ".2f") -> str:
    try:
        return "–" if v is None or not math.isfinite(float(v)) else format(float(v), spec)
    except (TypeError, ValueError):
        return _esc(v)


CSS = """
:root{--fg:#1d1d1f;--muted:#6e6e73;--bg:#fff;--card:#f5f5f7;--bar:#4a6fa5;--worst:#c0392b;--line:#d2d2d7}
@media (prefers-color-scheme:dark){:root{--fg:#f5f5f7;--muted:#a1a1a6;--bg:#161617;--card:#232325;
--bar:#7aa2dc;--worst:#ff6b5b;--line:#3a3a3c}}
body{font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0 auto;
max-width:1100px;padding:24px 16px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.15rem;margin:32px 0 8px}.muted{color:var(--muted)}
.stats{display:flex;gap:12px;flex-wrap:wrap}.stat{background:var(--card);border-radius:8px;padding:10px 14px}
.stat b{display:block;font-size:1.4rem}.chart{width:100%;max-width:560px}.chart text{fill:var(--fg);font-size:12px}
.bar{fill:var(--bar)}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}
.wrap{overflow-x:auto}.strip{display:flex;gap:6px;overflow-x:auto;margin:6px 0 18px}
.thumb{margin:0;flex:0 0 auto;border:3px solid transparent;border-radius:6px}.thumb img{display:block;border-radius:3px}
.thumb.worst{border-color:var(--worst)}figcaption{font-size:12px;color:var(--muted);text-align:center}
code{background:var(--card);padding:1px 4px;border-radius:4px}
"""


def render_html(
    scan: pd.DataFrame,
    thresholds: dict[str, float],
    title: str,
    profile: str = "",
    episode: Callable[[int], object] | None = None,
    n_worst: int = 10,
) -> str:
    """The report page. `episode(index)` returns an Episode with video for the thumbnails; without
    it (or when its video fails) the strip is left out and the table still lists the episode."""
    total = len(scan)
    flags = scan["flags"].fillna("")
    any_flag = int((flags != "").sum())
    no_length = int(flags.map(lambda s: bool(set(s.split(";")) - {"length", ""})).sum())
    counts = flag_counts(scan)
    worst = worst_episodes(scan, thresholds, n_worst)

    rows, strips = [], []
    for _, r in worst.iterrows():
        flag_list = _esc(r["flags"].replace(";", ", "))
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{c}</td>"
                for c in (
                    int(r["episode_index"]),
                    _esc(r["task"]),
                    _esc(r["source"]),
                    _esc(r.get("label", "")) or "–",
                    flag_list,
                    _fmt(r["worst_t_sec"], ".1f"),
                    _fmt(r["length_s"], ".1f"),
                )
            )
            + "</tr>"
        )
        if episode is not None:
            try:
                strip = thumbnail_strip(episode(int(r["episode_index"])), float(r["worst_t_sec"]))
            except Exception as exc:  # no video for this episode: keep the row, skip the strip
                strip = f'<p class="muted">No frames: {_esc(str(exc)[:120])}</p>'
            strips.append(f"<h3>Episode {int(r['episode_index'])} <span class='muted'>· {flag_list}</span></h3>{strip}")

    th_rows = "".join(
        f"<tr><td><code>{_esc(k)}</code></td><td>{_fmt(v, '.4g')}</td></tr>" for k, v in thresholds.items()
    )
    commit = _esc(scan["tool_commit"].iloc[0]) if total else ""
    scanned = _esc(scan["scanned_at"].iloc[0]) if total else ""
    thumbs_head = (
        "<h2>Thumbnails</h2><p class='muted'>Six frames per episode; the outlined one is the worst moment.</p>"
        if strips
        else ""
    )
    th_table = (
        '<div class="wrap"><table><thead><tr><th>Score</th><th>Flag when above</th></tr></thead>'
        f"<tbody>{th_rows}</tbody></table></div>"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scan report: {_esc(title)}</title><style>{CSS}</style></head><body>
<h1>Scan report: {_esc(title)}</h1>
<p class="muted">Profile <code>{_esc(profile) or "–"}</code> · scanned {scanned} · tool commit <code>{commit}</code></p>
<div class="stats">
<div class="stat"><b>{total}</b>episodes</div>
<div class="stat"><b>{any_flag}</b>with any flag</div>
<div class="stat"><b>{no_length}</b>with a flag other than length</div>
</div>
<h2>Episodes flagged per check</h2>
{bar_chart_svg(counts, total)}
<h2>Worst {len(worst)} episodes</h2>
<p class="muted">Most flags first, ties broken by how far the worst score is past its threshold.</p>
<div class="wrap"><table><thead><tr><th>Episode</th><th>Task</th><th>Source</th><th>Label</th><th>Flags</th>
<th>Worst moment (s)</th><th>Length (s)</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
{thumbs_head}
{"".join(strips)}
<h2>Thresholds</h2>
<p class="muted">p95 of each score on the profile's human demos, raised to a floor (D5, D16).</p>
{th_table}
</body></html>
"""


def write_html(scan: pd.DataFrame, path: str | Path, thresholds: dict[str, float], title: str, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(render_html(scan, thresholds, title, **kwargs), encoding="utf-8")
    tmp.replace(path)
    return path


__all__: Sequence[str] = ("render_html", "write_html", "worst_episodes", "flag_counts", "strip_times")
