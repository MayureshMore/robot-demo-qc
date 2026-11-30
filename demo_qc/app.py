"""Gradio app: pick an episode, see its check scores, the judge's verdicts and the issue clip.

Runs locally (`demo-qc app --scan reports/.../scan.csv`) and as the Hugging Face Space
(`space/app.py`, from files bundled by `space/build_space.py`). Scores and verdicts are
precomputed, so the app never calls a paid API; frames and clips are decoded from the dataset
videos on the Hub with HTTP range reads.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .checks import CHECK_LABELS, read_scan
from .load import VideoSource, default_camera, resolve_camera
from .report import reasons

SETUP_LABELS = {"last": "Last frame", "key3": "First, middle, last", "even8": "8 frames", "skeptic": "Skeptic panel"}
SCORE_COLUMNS = {"idle": "idle_share", "jerk": "jerk", "regrasp": "regrasps", "length": "length_z",
                 "camera": "camera_frozen", "tracking": "tracking_err", "limits": "joint_limit_share"}


@dataclass
class Bundle:
    title: str
    repo_id: str
    scan: pd.DataFrame
    video_factory: Callable[[], tuple[VideoSource, float, list[str]]]
    runs: pd.DataFrame | None = None
    issues: pd.DataFrame | None = None
    _video: tuple | None = field(default=None, repr=False)

    def video(self) -> tuple[VideoSource, float, list[str]]:
        if self._video is None:
            self._video = self.video_factory()
        return self._video


def _runs(path) -> pd.DataFrame | None:
    if not path or not Path(path).exists():
        return None
    from .evaluate import load_runs

    return load_runs(path)


def _issues(db) -> pd.DataFrame | None:
    if not db or not Path(db).exists():
        return None
    from .issues import IssueLog

    log = IssueLog(db)
    df = pd.DataFrame([dict(r) for r in log.list()])
    log.close()
    return df if len(df) else None


def bundle_from_scan(scan_path: str | Path, runs: str | None = None, db: str | None = None,
                     revision: str | None = None) -> Bundle:
    """Local bundle: video access through LeRobot dataset metadata."""
    scan = read_scan(scan_path)
    repo_id = str(scan["dataset"].iloc[0])

    def factory():
        from .load import open_video_source

        src, _, fps, cams = open_video_source(repo_id, revision=revision)
        return src, fps, cams

    issues = _issues(db)
    if issues is not None:
        issues = issues[issues["dataset"] == repo_id]
    return Bundle(repo_id, repo_id, scan, factory, _runs(runs), issues)


def bundles_from_space_dir(data: str | Path) -> list[Bundle]:
    """Space bundle: video metadata from parquet files, no LeRobot needed."""
    data = Path(data)
    registry = json.loads((data / "datasets.json").read_text())
    out = []
    for slug, cfg in registry.items():
        meta = pd.read_parquet(data / f"{slug}_episodes.parquet")

        def factory(cfg=cfg, meta=meta):
            src = VideoSource(cfg["repo_id"], meta, cfg["video_path"], cfg["fps"], root=None, revision=cfg.get("revision"))
            return src, float(cfg["fps"]), list(cfg["camera_keys"])

        issues = None
        ip = data / f"{slug}_issues.csv"
        if ip.exists():
            issues = pd.read_csv(ip, keep_default_na=False)
            for c in ("clip_path", "screenshot_path"):
                issues[c] = issues[c].map(lambda p: str(data / p) if p else "")
        out.append(Bundle(cfg["title"], cfg["repo_id"], read_scan(data / f"{slug}_scan.csv"), factory,
                          _runs(data / f"{slug}_judge_runs.jsonl"), issues))
    return out


def build_app(bundles: list[Bundle]):
    import gradio as gr

    by_title = {b.title: b for b in bundles}
    clip_dir = Path(tempfile.mkdtemp(prefix="demoqc_clips_"))

    def episode_choices(title: str, flagged_only: bool):
        scan = by_title[title].scan.sort_values("qc_score" if "qc_score" in by_title[title].scan else "episode_index")
        if flagged_only:
            scan = scan[scan["flags"] != ""]
        return [(f"Episode {int(r.episode_index)} · " + (f"QC {r.qc_score:.0f} · " if hasattr(r, "qc_score") else "")
                 + (r.flags.replace(';', ', ') or 'no flags'), int(r.episode_index)) for r in scan.itertuples()]

    def on_dataset(title: str, flagged_only: bool):
        choices = episode_choices(title, flagged_only)
        return gr.update(choices=choices, value=choices[0][1] if choices else None)

    def show(title: str, ep_index):
        if ep_index is None:
            return [], "Pick an episode.", None, "", None, gr.update(visible=False)
        b = by_title[title]
        row = b.scan.set_index("episode_index").loc[int(ep_index)]
        duration = float(row["length_s"])
        worst = float(row["worst_t_sec"]) if pd.notna(row.get("worst_t_sec")) else float("nan")
        gallery = []
        try:
            src, fps, cams = b.video()
            cam = default_camera(cams)
            times = list(np.linspace(0, max(duration - 1 / fps, 0), 6))
            if np.isfinite(worst):
                times[int(np.argmin([abs(t - worst) for t in times]))] = worst
            frames = src.frames(int(ep_index), cam, times, max_side=480)
            gallery = [(f, f"{t:.1f} s" + (" · worst moment" if np.isfinite(worst) and abs(t - worst) < 1e-6 else ""))
                       for f, t in zip(frames, times)]
        except Exception as exc:
            print("frame error:", exc)

        lines = [f"### Episode {int(ep_index)}", f"**Task:** {row['task']}  ",
                 f"**Source:** {row['source']} · **Length:** {duration:.1f} s"
                 + (f" · **QC score:** {row['qc_score']:.1f}/100" if "qc_score" in row.index else "")]
        if str(row.get("label", "")):
            lines.append(f"**Operator label:** {row['label']}")
        rs = reasons(row)
        lines.append("\n**Flags:** " + ("none" if not rs else ""))
        lines += [f"- {r}" for r in rs]

        checks = []
        for name, label in CHECK_LABELS.items():
            col = SCORE_COLUMNS[name]
            if col in row.index:
                checks.append({"Check": label, "Score": row[col], "Severity (1 = threshold)": row.get(f"{name}_severity"),
                               "Flagged": "yes" if row.get(f"{name}_flag") else "", "Worst at (s)": row.get(f"{name}_t_sec")})

        verdict_md = "No judge results for this episode."
        if b.runs is not None:
            r = b.runs[b.runs["episode_index"] == int(ep_index)]
            if len(r):
                out = ["| Setup | Model | Verdict | Confidence | Reason |", "|---|---|---|---|---|"]
                for x in r.itertuples():
                    conf = "" if x.confidence is None or (isinstance(x.confidence, float) and np.isnan(x.confidence)) else f"{x.confidence:.2f}"
                    out.append(f"| {SETUP_LABELS.get(x.setup, x.setup)} | `{x.model}` | **{x.verdict or 'no answer'}** | "
                               f"{conf} | {str(x.reason).replace('|', '/')} |")
                verdict_md = "\n".join(out)
        elif str(row.get("judge_verdict", "")):
            verdict_md = f"**{row['judge_setup']}:** {row['judge_verdict']} — {row['judge_reason']}"

        clip = None
        if b.issues is not None:
            iss = b.issues[b.issues["episode_index"] == int(ep_index)]
            if len(iss) and Path(iss.iloc[0]["clip_path"]).exists():
                clip = iss.iloc[0]["clip_path"]
                verdict_md += f"\n\n**Issue #{iss.iloc[0]['id']}** ({iss.iloc[0]['status']}): {iss.iloc[0]['type']}"
        return gallery, "\n".join(lines), pd.DataFrame(checks), verdict_md, clip, gr.update(visible=clip is None)

    def cut_clip(title: str, ep_index):
        from .clips import clip_window, write_clip

        b = by_title[title]
        row = b.scan.set_index("episode_index").loc[int(ep_index)]
        src, fps, cams = b.video()
        t = float(row["worst_t_sec"]) if pd.notna(row.get("worst_t_sec")) else float(row["length_s"])
        a, z = clip_window(t, float(row["length_s"]) - 1 / fps)
        return str(write_clip(src, int(ep_index), default_camera(cams), a, z, clip_dir / f"ep{int(ep_index)}_{t:.1f}.mp4", fps))

    with gr.Blocks(title="Robot Demo QC") as demo:
        gr.Markdown("# Robot demo QC\nPick an episode to see its rule-based quality scores, the vision-language "
                    "judge's verdicts and a clip around its worst moment.")
        titles = list(by_title)
        with gr.Row():
            ds_dd = gr.Dropdown(titles, value=titles[0], label="Dataset")
            flagged_cb = gr.Checkbox(label="Flagged episodes only", value=False)
            ep_dd = gr.Dropdown(label="Episode (worst first)")
        gallery = gr.Gallery(label="Frames (worst moment marked)", columns=6, height=230)
        with gr.Row():
            summary = gr.Markdown()
            checks = gr.Dataframe(label="Checks", interactive=False)
        verdicts = gr.Markdown()
        with gr.Row():
            video = gr.Video(label="Clip (±5 s around the worst moment)", height=320)
            cut_btn = gr.Button("Cut clip around the worst moment", visible=False)
        outs = [gallery, summary, checks, verdicts, video, cut_btn]
        ds_dd.change(on_dataset, [ds_dd, flagged_cb], ep_dd)
        flagged_cb.change(on_dataset, [ds_dd, flagged_cb], ep_dd)
        ep_dd.change(show, [ds_dd, ep_dd], outs)
        cut_btn.click(cut_clip, [ds_dd, ep_dd], video)
        demo.load(on_dataset, [ds_dd, flagged_cb], ep_dd)
    return demo
