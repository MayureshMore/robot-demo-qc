"""CSV + self-contained HTML report for a dataset scan.

The HTML file has no external assets: charts are inline SVG, thumbnails are base64 JPEGs,
so it can be committed, emailed or opened offline.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from jinja2 import Environment

from .checks import CHECK_LABELS, CHECKS, DatasetContext, QCConfig

# How each check is computed and what its threshold is, for the report's methods table.
def methods_rows(cfg: QCConfig) -> list[dict]:
    th = cfg.thresholds
    return [
        {"name": "Idle time", "how": f"Share of frames where no arm joint moves faster than {cfg.idle_speed:.0%} of its range per second; pauses = idle runs of {cfg.pause_min_s:g} s or more inside the motion.",
         "flag": f"idle share > {th['idle_share']:.0%} or a pause > {th['idle_max_pause_s']:.1f} s", "catches": "Hesitation, operator distraction"},
        {"name": "Jerkiness", "how": "log10 mean squared jerk (3rd derivative) of range-normalized arm joint positions during the motion.",
         "flag": f"log10 MSJ > {th['jerk']:.2f}", "catches": "Shaky, uneven demos"},
        {"name": "Re-grasps", "how": "Open-to-closed transitions of the commanded gripper (hysteresis, flickers under "
                                     f"{cfg.gripper_min_hold_s:g} s ignored), minus the most common count for the task.",
         "flag": f"more than {th['regrasps']:g} extra close(s)", "catches": "Failed or repeated grasps"},
        {"name": "Length outlier", "how": "z-score of episode length among episodes of the same task.",
         "flag": f"|z| > {th['length_z']:.2f}", "catches": "Episodes far too short or long"},
        {"name": "Frozen/dark camera", "how": "Sampled frames per camera: pixel change between samples while the arm moved, and mean brightness.",
         "flag": f"frozen share > {th['camera_frozen']:.0%} or dark share > {th['camera_dark']:.0%}", "catches": "Camera dropouts, lighting problems"},
        {"name": "Tracking error", "how": f"Mean |action[t] - state[t+{cfg.tracking_lag}]| over arm joints, as % of each joint's range.",
         "flag": f"> {th['tracking_err']:.2f}% of range", "catches": "Calibration or motor problems"},
        {"name": "Joint limits", "how": f"Share of moving frames with an arm joint within {cfg.limit_margin_frac:.0%} of its range from a limit (not counting the stop the arm rests on).",
         "flag": f"> {th['joint_limit_share']:.0%} of moving frames", "catches": "Unsafe or strained poses"},
    ]


# ---------------------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------------------


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------------------
# Plain-language reasons
# ---------------------------------------------------------------------------------------


def _flagged(row, name: str) -> bool:
    v = row.get(f"{name}_flag")
    return bool(v) and str(v).lower() == "true"


def reasons(row: pd.Series) -> list[str]:
    """One short sentence per flagged check."""
    out = []
    if _flagged(row, "idle"):
        out.append(f"Idle {float(row['idle_share']):.0%} of the time; longest pause {float(row.get('idle_max_pause_s') or 0):.1f} s")
    if _flagged(row, "jerk"):
        out.append(f"Jerky motion (log10 MSJ {float(row['jerk']):.2f})")
    if _flagged(row, "regrasp"):
        closes = row.get("gripper_closes")
        out.append(f"{int(float(row['regrasps']))} extra gripper close(s)" + (f", {int(float(closes))} in total" if closes not in (None, "") else ""))
    if _flagged(row, "length"):
        z = float(row["length_z"])
        out.append(f"Unusually {'long' if z > 0 else 'short'}: {float(row['length_s']):.1f} s (z = {z:+.1f})")
    if _flagged(row, "camera"):
        out.append(f"Camera frozen in {float(row.get('camera_frozen') or 0):.0%} or dark in {float(row.get('camera_dark') or 0):.0%} of samples")
    if _flagged(row, "tracking"):
        out.append(f"Tracking error {float(row['tracking_err']):.1f}% of range (worst: {row.get('tracking_worst_joint', '?')})")
    if _flagged(row, "limits"):
        out.append(f"Near a joint limit {float(row['joint_limit_share']):.0%} of moving frames ({row.get('limits_worst_joint', '?')})")
    t = row.get("worst_t_sec")
    try:
        if out and t is not None and np.isfinite(float(t)):
            out.append(f"Worst moment at {float(t):.1f} s")
    except (TypeError, ValueError):
        pass
    return out


# ---------------------------------------------------------------------------------------
# Inline SVG charts
# ---------------------------------------------------------------------------------------


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def bar_chart_svg(labels: Sequence[str], values: Sequence[float], total: int, width: int = 460) -> str:
    """Horizontal bars: episodes flagged per check. Value labels sit at the bar end."""
    row_h, gap, left, right, top = 22, 8, 132, 78, 4
    h = top + len(labels) * (row_h + gap)
    vmax = max(max(values, default=0), 1)
    plot_w = width - left - right
    parts = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="Episodes flagged per check">']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = top + i * (row_h + gap)
        w = 0 if v == 0 else max(4.0, plot_w * v / vmax)
        pct = (100.0 * v / total) if total else 0.0
        tip = f"{lab}: {int(v)} of {total} episodes ({pct:.1f}%)"
        parts.append(f'<g class="bar-row"><title>{_esc(tip)}</title>')
        parts.append(f'<rect class="hit" x="0" y="{y - gap / 2}" width="{width}" height="{row_h + gap}"/>')
        parts.append(f'<text class="axis-label" x="{left - 12}" y="{y + row_h / 2}" dy="0.35em" text-anchor="end">{_esc(lab)}</text>')
        parts.append(f'<line class="baseline" x1="{left}" x2="{left}" y1="{y}" y2="{y + row_h}"/>')
        if w > 0:
            parts.append(f'<path class="bar" d="{_rounded_right(left, y, w, row_h, 4)}"/>')
        parts.append(f'<text class="value-label" x="{left + w + 8}" y="{y + row_h / 2}" dy="0.35em">{int(v)} <tspan class="muted">({pct:.0f}%)</tspan></text></g>')
    parts.append("</svg>")
    return "".join(parts)


def _rounded_right(x: float, y: float, w: float, h: float, r: float) -> str:
    """Bar path square at the baseline (left), rounded at the data end (right)."""
    r = min(r, w / 2, h / 2)
    return (f"M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} "
            f"Q{x + w},{y + h} {x + w - r},{y + h} H{x} Z")


def histogram_svg(values: Sequence[float], width: int = 460, bin_w: float = 5.0) -> str:
    """QC score distribution, 0-100 in bins of `bin_w`."""
    vals = np.asarray([v for v in values if np.isfinite(v)])
    edges = np.arange(0, 100 + bin_w, bin_w)
    counts, _ = np.histogram(vals, bins=edges)
    left, right, top, bottom = 40, 12, 10, 34
    h = 236
    plot_w, plot_h = width - left - right, h - top - bottom
    cmax = max(int(counts.max()) if counts.size else 0, 1)
    nice = _nice_max(cmax)
    bw = plot_w / len(counts)
    parts = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="QC score distribution">']
    for t in np.linspace(0, nice, 3):
        y = top + plot_h * (1 - t / nice)
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y}" y2="{y}"/>')
        parts.append(f'<text class="tick" x="{left - 8}" y="{y}" dy="0.35em" text-anchor="end">{int(t)}</text>')
    for i, c in enumerate(counts):
        x = left + i * bw
        bh = plot_h * c / nice
        tip = f"QC score {edges[i]:.0f}-{edges[i + 1]:.0f}: {int(c)} episode(s)"
        parts.append(f'<g class="bar-col"><title>{_esc(tip)}</title>')
        parts.append(f'<rect class="hit" x="{x}" y="{top}" width="{bw}" height="{plot_h}"/>')
        if c > 0:
            parts.append(f'<path class="bar" d="{_rounded_top(x + 1, top + plot_h - bh, bw - 2, bh, 4)}"/>')
        parts.append("</g>")
    parts.append(f'<line class="baseline" x1="{left}" x2="{width - right}" y1="{top + plot_h}" y2="{top + plot_h}"/>')
    for t in range(0, 101, 20):
        x = left + plot_w * t / 100
        parts.append(f'<text class="tick" x="{x}" y="{top + plot_h + 18}" text-anchor="middle">{t}</text>')
    parts.append(f'<text class="tick" x="{left + plot_w / 2}" y="{h - 2}" text-anchor="middle">QC score (100 = clean)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _rounded_top(x: float, y: float, w: float, h: float, r: float) -> str:
    r = min(r, w / 2, h)
    return (f"M{x},{y + h} V{y + r} Q{x},{y} {x + r},{y} H{x + w - r} "
            f"Q{x + w},{y} {x + w},{y + r} V{y + h} Z")


def _nice_max(v: int) -> int:
    for step in (2, 4, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if v <= step * 2:
            return int(np.ceil(v / step) * step) if v > step else step
    return int(np.ceil(v / 1000) * 1000)


# ---------------------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------------------


def jpeg_data_uri(frame: np.ndarray, quality: int = 72) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def thumbnail_strip(ep, n: int = 6, camera: str | None = None, max_side: int = 200,
                    worst_t: float | None = None) -> list[dict]:
    """`n` evenly spaced frames; if `worst_t` is given, the frame at the worst moment replaces the
    nearest one and is marked."""
    times = list(ep.frame_times(n))
    worst_i = None
    if worst_t is not None and np.isfinite(worst_t):
        worst_i = int(np.argmin([abs(t - worst_t) for t in times]))
        times[worst_i] = float(worst_t)
    frames = ep.frames(times, camera=camera, max_side=max_side)
    return [{"src": jpeg_data_uri(f), "t": f"{t:.1f} s" + (" · worst" if i == worst_i else ""), "worst": i == worst_i}
            for i, (f, t) in enumerate(zip(frames, times))]


# ---------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demo QC Report</title>
<style>
:root {
  color-scheme: light;
  --surface-0: #f6f5f2; --surface-1: #fcfcfb; --border: #e3e1db;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #77756f;
  --series-1: #2a78d6; --grid: #ebe9e4; --hover: rgba(42,120,214,.08);
  --critical: #d03b3b; --critical-bg: #fbeaea; --good: #0a7d0a;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface-0: #121211; --surface-1: #1a1a19; --border: #2f2f2c;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #9a998f;
    --series-1: #3987e5; --grid: #2a2a27; --hover: rgba(57,135,229,.14);
    --critical: #e66767; --critical-bg: #3a2020; --good: #0ca30c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-0: #121211; --surface-1: #1a1a19; --border: #2f2f2c;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #9a998f;
  --series-1: #3987e5; --grid: #2a2a27; --hover: rgba(57,135,229,.14);
  --critical: #e66767; --critical-bg: #3a2020; --good: #0ca30c;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface-0); color: var(--text-primary);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 18px; margin: 40px 0 12px; }
.sub { color: var(--text-secondary); margin: 0; }
.meta { color: var(--text-muted); font-size: 13px; margin-top: 6px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 24px; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .v { font-size: 28px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .k { color: var(--text-secondary); font-size: 13px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 820px) { .grid2 { grid-template-columns: 1fr; } }
.card h3 { margin: 0 0 8px; font-size: 14px; color: var(--text-secondary); font-weight: 600; }
svg.chart { width: 100%; height: auto; display: block; }
svg .bar { fill: var(--series-1); }
svg .hit { fill: transparent; }
svg g:hover .hit { fill: var(--hover); }
svg .baseline { stroke: var(--text-muted); stroke-width: 1; }
svg .grid { stroke: var(--grid); stroke-width: 1; }
svg text { fill: var(--text-primary); font-size: 13px; }
svg .tick, svg .muted { fill: var(--text-muted); font-size: 12px; }
svg .value-label { font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; background: var(--surface-1); }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--text-secondary); font-weight: 600; white-space: nowrap; }
td.num { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.chip { display: inline-block; padding: 1px 8px; margin: 1px 2px 1px 0; border-radius: 999px; font-size: 12px;
  background: var(--critical-bg); color: var(--text-primary); border: 1px solid var(--critical); white-space: nowrap; }
.chip::before { content: "\25B2 "; color: var(--critical); font-size: 9px; }
.ok { color: var(--good); }
.ep { margin-bottom: 14px; }
.ep-head { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: baseline; margin-bottom: 8px; }
.ep-head b { font-size: 15px; }
.ep ul { margin: 4px 0 10px 18px; padding: 0; color: var(--text-secondary); }
.strip { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 4px; }
.strip figure { margin: 0; flex: 0 0 auto; }
.strip img { height: 96px; border-radius: 6px; display: block; border: 1px solid var(--border); }
.strip figure.worst img { outline: 3px solid var(--critical); outline-offset: -3px; }
.strip figcaption { font-size: 11px; color: var(--text-muted); text-align: center; }
.note { color: var(--text-muted); font-size: 13px; }
code { font-size: 12.5px; }
</style>
</head>
<body>
<main>
  <h1>Demo quality report</h1>
  <p class="sub"><code>{{ repo_id }}</code>{% if robot_type %} · {{ robot_type }}{% endif %} · {{ n_eps }} episodes · {{ fps|round(0)|int }} fps · cameras: {{ cameras|join(", ") or "none" }}</p>
  <p class="meta">Scanned {{ scanned_at }} with demo-qc {{ version }}{% if skipped %} · skipped checks: {{ skipped|join(", ") }}{% endif %}</p>

  <section class="tiles">
    <div class="tile"><div class="v">{{ n_eps }}</div><div class="k">episodes scanned</div></div>
    <div class="tile"><div class="v">{{ n_flagged }} <span style="font-size:15px;color:var(--text-secondary)">({{ pct_flagged }}%)</span></div><div class="k">episodes with at least one flag</div></div>
    <div class="tile"><div class="v">{{ median_qc }}</div><div class="k">median QC score (100 = clean)</div></div>
    <div class="tile"><div class="v" style="font-size:20px;padding-top:6px">{{ top_flag }}</div><div class="k">most common flag</div></div>
  </section>

  <h2>Summary</h2>
  <div class="grid2">
    <div class="card"><h3>Episodes flagged per check</h3>{{ bar_svg }}</div>
    <div class="card"><h3>QC score distribution</h3>{{ hist_svg }}</div>
  </div>
  {% if label_table %}
  <h2>Flags vs. dataset success labels</h2>
  <p class="note">This dataset ships per-episode success labels, so the table shows how often each check fires on successful and on failed episodes.</p>
  <div class="table-wrap">{{ label_table }}</div>
  {% endif %}

  <h2>Worst {{ worst|length }} episodes</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>#</th><th>Episode</th><th>QC</th><th>Flags</th><th>Idle</th><th>Pause</th><th>Extra closes</th><th>Length z</th><th>Tracking</th><th>Near limit</th><th>Worst at</th>{% if has_labels %}<th>Label</th>{% endif %}</tr></thead>
    <tbody>
    {% for r in worst %}
      <tr><td class="num">{{ loop.index }}</td><td class="num"><a href="#ep{{ r.episode_index }}">{{ r.episode_index }}</a></td>
        <td class="num">{{ r.qc_score }}</td>
        <td>{% for f in r.flag_list %}<span class="chip">{{ f }}</span>{% else %}<span class="ok">none</span>{% endfor %}</td>
        <td class="num">{{ r.idle }}</td><td class="num">{{ r.pause }}</td><td class="num">{{ r.extra }}</td>
        <td class="num">{{ r.lz }}</td><td class="num">{{ r.trk }}</td><td class="num">{{ r.lim }}</td><td class="num">{{ r.worst_t }}</td>
        {% if has_labels %}<td>{{ r.label }}</td>{% endif %}</tr>
    {% endfor %}
    </tbody></table></div>

  <h2>Flagged episodes</h2>
  {% if not flagged %}<p class="note">No episode crossed a threshold.</p>{% endif %}
  {% if flagged_note %}<p class="note">{{ flagged_note }}</p>{% endif %}
  {% for ep in flagged %}
    <div class="card ep" id="ep{{ ep.episode_index }}">
      <div class="ep-head"><b>Episode {{ ep.episode_index }}</b><span class="note">QC {{ ep.qc_score }} · {{ ep.duration }} s{% if ep.label %} · label: {{ ep.label }}{% endif %}{% if ep.task %} · {{ ep.task }}{% endif %}</span></div>
      <ul>{% for r in ep.reasons %}<li>{{ r }}</li>{% endfor %}</ul>
      {% if ep.thumbs %}<div class="strip">{% for t in ep.thumbs %}<figure{% if t.worst %} class="worst"{% endif %}><img src="{{ t.src }}" alt="Episode {{ ep.episode_index }} at {{ t.t }}" loading="lazy"><figcaption>{{ t.t }}</figcaption></figure>{% endfor %}</div>
      {% elif ep.thumb_error %}<p class="note">Thumbnails unavailable: {{ ep.thumb_error }}</p>{% endif %}
    </div>
  {% endfor %}

  <h2>How each check works</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Check</th><th>How it is computed</th><th>Flag when</th><th>What it catches</th></tr></thead>
    <tbody>{% for m in methods %}<tr><td><b>{{ m.name }}</b></td><td>{{ m.how }}</td><td>{{ m.flag }}</td><td>{{ m.catches }}</td></tr>{% endfor %}</tbody>
  </table></div>
  <p class="note">Dataset reference: {{ ctx_note }}. Per-episode numbers for every check are in the CSV next to this report.</p>
</main>
</body>
</html>
"""


def _label_of(row: pd.Series) -> str:
    if "success_class" in row and isinstance(row["success_class"], str) and row["success_class"]:
        pol = row.get("policy_type")
        return f"{row['success_class']}" + (f" ({pol})" if isinstance(pol, str) else "")
    return ""


def _fmt(v, spec: str, empty: str = "–") -> str:
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return empty
        return format(v, spec)
    except (TypeError, ValueError):
        return empty


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _with_unit(s: str, unit: str) -> str:
    return s if s == "–" else s + unit


def label_table_html(df: pd.DataFrame) -> str | None:
    if "success" not in df.columns or pd.to_numeric(df["success"], errors="coerce").isna().all():
        return None
    df = df.assign(success=pd.to_numeric(df["success"], errors="coerce"))
    names = [n for n in CHECKS if f"{n}_flag" in df.columns]
    groups = [("Successful", df[df["success"] == 1]), ("Failed or suboptimal", df[df["success"] != 1])]
    head = "".join(f"<th>{_esc(CHECK_LABELS[n])}</th>" for n in names)
    rows = []
    for title, g in groups:
        cells = "".join(f'<td class="num">{_fmt(g[f"{n}_flag"].mean() * 100 if len(g) else np.nan, ".0f")}%</td>' for n in names)
        anyflag = _fmt((g["n_flags"] > 0).mean() * 100 if len(g) else np.nan, ".0f")
        rows.append(f"<tr><td>{title} <span class='note'>(n={len(g)})</span></td>{cells}<td class='num'>{anyflag}%</td></tr>")
    return f"<table><thead><tr><th>Episodes</th>{head}<th>Any flag</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"


def write_html(
    df: pd.DataFrame,
    path: str | Path,
    *,
    repo_id: str,
    fps: float,
    cameras: Sequence[str],
    cfg: QCConfig,
    ctx: DatasetContext | None = None,
    robot_type: str | None = None,
    episode_loader: Callable[[int], object] | None = None,
    camera: str | None = None,
    max_flagged: int = 40,
    n_thumbs: int = 6,
    skipped: Sequence[str] = (),
    version: str = "",
) -> Path:
    """Render the report. `episode_loader(ep_index)` returns an Episode for thumbnails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [n for n in CHECKS if f"{n}_flag" in df.columns]
    n = len(df)
    flag_counts = [int(df[f"{c}_flag"].sum()) for c in names]
    n_flagged = int((df["n_flags"] > 0).sum()) if n else 0
    top_idx = int(np.argmax(flag_counts)) if flag_counts and max(flag_counts) > 0 else None

    ordered = df.sort_values(["qc_score", "n_flags"], ascending=[True, False])
    worst = []
    for _, r in ordered.head(10).iterrows():
        worst.append({
            "episode_index": int(r["episode_index"]),
            "qc_score": _fmt(r["qc_score"], ".1f"),
            "flag_list": [CHECK_LABELS[f] for f in str(r["flags"]).split(";") if f and f in CHECK_LABELS],
            "idle": _fmt(_num(r.get("idle_share")), ".0%"),
            "pause": _with_unit(_fmt(_num(r.get("idle_max_pause_s")), ".1f"), " s"),
            "extra": _fmt(_num(r.get("regrasps")), ".0f"),
            "lz": _fmt(_num(r.get("length_z")), "+.1f"),
            "trk": _with_unit(_fmt(_num(r.get("tracking_err")), ".1f"), "%"),
            "lim": _fmt(_num(r.get("joint_limit_share")), ".0%"),
            "worst_t": _with_unit(_fmt(_num(r.get("worst_t_sec")), ".1f"), " s"),
            "label": _label_of(r),
        })

    flagged_rows = ordered[ordered["n_flags"] > 0]
    flagged_note = None
    if len(flagged_rows) > max_flagged:
        flagged_note = f"Showing the {max_flagged} lowest-scoring of {len(flagged_rows)} flagged episodes; the CSV lists all of them."
        flagged_rows = flagged_rows.head(max_flagged)
    flagged = []
    for _, r in flagged_rows.iterrows():
        item = {
            "episode_index": int(r["episode_index"]),
            "qc_score": _fmt(r["qc_score"], ".1f"),
            "duration": _fmt(_num(r["length_s"]), ".1f"),
            "label": _label_of(r),
            "task": r.get("task", ""),
            "reasons": reasons(r),
            "thumbs": None,
            "thumb_error": None,
        }
        if episode_loader is not None and cameras:
            try:
                item["thumbs"] = thumbnail_strip(episode_loader(int(r["episode_index"])), n=n_thumbs, camera=camera,
                                                 worst_t=_num(r.get("worst_t_sec")))
            except Exception as exc:  # keep the report even if one video fails
                item["thumb_error"] = str(exc)[:160]
        flagged.append(item)

    ctx_note = f"thresholds profile '{cfg.profile}'"
    if ctx is not None:
        typical = sorted(set(ctx.typical_closes_by_task.values()))
        ctx_note += (f"; typical gripper closes per task {', '.join(map(str, typical)) or 'n/a'}; gripper "
                     f"closed/open levels {ctx.gripper_closed_level:.1f}/{ctx.gripper_open_level:.1f}")

    env = Environment(autoescape=True)
    from markupsafe import Markup

    out = env.from_string(TEMPLATE).render(
        repo_id=repo_id,
        robot_type=robot_type,
        n_eps=n,
        fps=fps,
        cameras=[c.split(".")[-1] for c in cameras],
        scanned_at=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        version=version,
        skipped=list(skipped),
        n_flagged=n_flagged,
        pct_flagged=f"{100.0 * n_flagged / n:.0f}" if n else "0",
        median_qc=_fmt(df["qc_score"].median() if n else np.nan, ".1f"),
        top_flag=CHECK_LABELS[names[top_idx]] if top_idx is not None else "none",
        bar_svg=Markup(bar_chart_svg([CHECK_LABELS[c] for c in names], flag_counts, n)),
        hist_svg=Markup(histogram_svg(df["qc_score"].tolist())),
        label_table=Markup(label_table_html(df)) if label_table_html(df) else None,
        has_labels="success_class" in df.columns and (df["success_class"].astype(str) != "").any(),
        worst=worst,
        flagged=flagged,
        flagged_note=flagged_note,
        methods=methods_rows(cfg),
        ctx_note=ctx_note,
    )
    path.write_text(out, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------
# End-of-shift report
# ---------------------------------------------------------------------------------------


def _rel(path: str | Path, start: Path) -> str:
    import os

    try:
        return os.path.relpath(Path(path).resolve(), start.resolve())
    except ValueError:
        return str(path)


def shift_report(since: str, scan_paths: Sequence[str | Path], db_path: str | Path | None, out_path: str | Path,
                 until: str | None = None) -> Path:
    """Markdown summary of a shift: episodes scanned, flags by check, judge verdicts, issues."""
    from .checks import CHECK_LABELS, read_scan
    from .issues import IssueLog
    from .provenance import tool_commit

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    until = until or _dt.datetime.now().isoformat(timespec="seconds")
    frames = []
    for p in scan_paths:
        df = read_scan(p)
        df = df[(df["scanned_at"].astype(str) >= since) & (df["scanned_at"].astype(str) <= until)]
        frames.append(df)
    scans = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not scans.empty:
        scans = scans.sort_values("scanned_at").drop_duplicates(["dataset", "episode_index"], keep="last")

    lines = [f"# Shift report", "", f"{since} → {until} · demo-qc `{tool_commit()}`", ""]
    lines += ["## Episodes scanned", ""]
    if scans.empty:
        lines.append("No episodes scanned in this window.")
    else:
        flagged = scans[scans["flags"] != ""]
        lines.append(f"**{len(scans)}** episodes scanned across {scans['dataset'].nunique()} dataset(s); "
                     f"**{len(flagged)}** ({len(flagged) / len(scans):.0%}) flagged.")
        lines += ["", "| Dataset | Episodes | Flagged |", "|---|---|---|"]
        for ds, g in scans.groupby("dataset"):
            lines.append(f"| `{ds}` | {len(g)} | {int((g['flags'] != '').sum())} |")
        lines += ["", "## Flags by check", "", "| Check | Episodes flagged |", "|---|---|"]
        for name, label in CHECK_LABELS.items():
            n = int(scans["flags"].str.split(";").map(lambda fs: name in fs).sum())
            lines.append(f"| {label} | {n} |")
        judged = scans[scans["judge_verdict"] != ""]
        lines += ["", "## Judge verdicts", ""]
        if judged.empty:
            lines.append("No judge verdicts in these scans.")
        else:
            lines += ["| Setup | Success | Failure |", "|---|---|---|"]
            for setup, g in judged.groupby("judge_setup"):
                lines.append(f"| {setup} | {int((g['judge_verdict'] == 'success').sum())} | {int((g['judge_verdict'] == 'failure').sum())} |")

    lines += ["", "## Issues", ""]
    if db_path and Path(db_path).exists():
        log = IssueLog(db_path)
        new = log.list(since=since)
        open_ = log.list(status="open") + log.list(status="in_progress")
        resolved = [r for r in log.list(status="resolved") if (r["resolved_at"] or "") >= since]
        lines.append(f"{len(new)} created this shift · {len(resolved)} resolved this shift · {len(open_)} open or in progress.")
        if open_:
            by_type = pd.Series([r["type"] for r in open_]).value_counts()
            lines += ["", "| Open issues by type | Count |", "|---|---|"] + [f"| {t} | {c} |" for t, c in by_type.items()]
            lines += ["", "### Top 5 open issues", "", "| # | Dataset | Episode | Type | Severity | At | Description | Clip |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in open_[:5]:
                sev = "" if r["severity"] is None else f"{r['severity']:.2f}"
                clip = _rel(r["clip_path"], out_path.parent)
                shot = _rel(r["screenshot_path"], out_path.parent)
                lines.append(f"| {r['id']} | `{r['dataset']}` | {r['episode_index']} | {r['type']} | {sev} | {r['t_sec']:.1f} s | "
                             f"{(r['description'] or '').replace('|', '/')} | [clip]({clip}) · [frame]({shot}) |")
        missing = log.missing_media()
        if missing:
            lines += ["", f"**Warning:** {len(missing)} issue(s) have missing media: "
                      + ", ".join(f"#{r['id']}" for r in missing) + ". Run `demo-qc issues check`."]
        log.close()
    else:
        lines.append("No issue log found.")
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
