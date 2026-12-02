"""Gradio demo (#20): pick an episode, see its check scores, the judge's verdict and reason, and the clip.

`AppData` holds everything the page shows and needs no Gradio, so it is tested in CI; Gradio
(the `[app]` extra) is imported only by `build_app`. Data: one scan CSV (I3, with the judge
columns filled) and, optionally, the issue log (I5) with its clips.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from demo_qc.issues import CHECK_COLUMNS, IssueLog
from demo_qc.schema import read_scan

ISSUE_HEADERS = ["id", "source", "type", "status", "severity", "description"]
SCORE_HEADERS = ["check", "scan value", "flag"]


@dataclass
class EpisodeView:
    scores: list[list[str]]  # SCORE_HEADERS rows, one per check
    verdict: str  # Markdown
    issues: list[list]  # ISSUE_HEADERS rows, worst first
    clip: str | None  # the worst open issue's clip


@dataclass
class AppData:
    scan: pd.DataFrame
    issues: list[dict]
    media_root: Path | None  # the issue log's folder: media paths are relative to it

    @classmethod
    def load(cls, scan_path: str | Path, db_path: str | Path | None = None) -> AppData:
        scan = read_scan(scan_path).sort_values("episode_index").reset_index(drop=True)
        datasets = sorted(scan["dataset"].unique())
        if len(datasets) != 1:  # the picker keys on episode_index alone, as `issues draft` does
            raise ValueError(f"the app shows one dataset per scan CSV, got {datasets}")
        if db_path is None:
            return cls(scan, [], None)
        log = IssueLog(db_path)
        return cls(scan, log.list(), log.path.parent)

    def media_dirs(self) -> list[str]:
        """The folders holding the issues' clips and screenshots: all the page needs to serve."""
        files = [self.media_root / i[k] for i in self.issues for k in ("clip_path", "screenshot_path")]
        return sorted({str(f.parent) for f in files})

    def choices(self) -> list[tuple[str, int]]:
        """(label, episode index) for the episode picker."""
        out = []
        for r in self.scan.to_dict("records"):
            n = len([f for f in str(r["flags"] or "").split(";") if f])
            flags = f"{n} flag{'s' * (n != 1)}" if n else "no flags"
            out.append(
                (f"Episode {r['episode_index']} · {r['task']} · {r['source']} · {flags}", int(r["episode_index"]))
            )
        return out

    def view(self, ep: int) -> EpisodeView:
        row = self.scan[self.scan["episode_index"] == ep].iloc[0]
        flagged = {f for f in str(row["flags"] or "").split(";") if f}
        scores = [
            [check, ", ".join(f"{c}={row[c]:g}" if pd.notna(row[c]) else f"{c}=–" for c in cols),
             "flagged" if check in flagged else ""]
            for check, cols in CHECK_COLUMNS.items()
        ]  # fmt: skip
        if row["judge_verdict"]:
            verdict = f"**Judge ({row['judge_setup']}): {row['judge_verdict']}**\n\n{row['judge_reason']}"
        else:
            verdict = "**Not judged**"
        mine = [i for i in self.issues if i["episode_index"] == ep and i["dataset"] == row["dataset"]]
        mine.sort(key=lambda i: (i["severity"] is None, -(i["severity"] or 0), i["id"]))
        worst_open = next((i for i in mine if i["status"] != "resolved"), None)
        clip = str(self.media_root / worst_open["clip_path"]) if worst_open else None
        return EpisodeView(scores, verdict, [[i[h] for h in ISSUE_HEADERS] for i in mine], clip)


def build_app(data: AppData):
    """The Gradio page. Starts on the first flagged episode."""
    import gradio as gr

    choices = data.choices()
    flagged = [ep for label, ep in choices if not label.endswith("no flags")]
    first = (flagged or [ep for _, ep in choices])[0]
    start = data.view(first)

    def show(ep: int):
        v = data.view(int(ep))
        return v.scores, v.verdict, v.issues, v.clip

    with gr.Blocks(title="robot-demo-qc") as demo:
        gr.Markdown("# robot-demo-qc\nPick an episode: rule-check scores, the judge's verdict, and the issue clip.")
        picker = gr.Dropdown(choices=choices, value=first, label="Episode")
        with gr.Row():
            with gr.Column():
                verdict = gr.Markdown(start.verdict)
                scores = gr.Dataframe(start.scores, headers=SCORE_HEADERS, label="Check scores", interactive=False)
            clip = gr.Video(start.clip, label="Clip of the worst open issue", interactive=False)
        issues = gr.Dataframe(start.issues, headers=ISSUE_HEADERS, label="Issues", interactive=False)
        picker.change(show, inputs=picker, outputs=[scores, verdict, issues, clip])
    return demo


# CLI (I8): demo-qc app.


def register(subparsers) -> None:
    p = subparsers.add_parser("app", help="Launch the Gradio demo")
    p.add_argument("--scan", required=True, help="scan CSV with the judge columns filled")
    p.add_argument("--db", help="issue database; its folder holds the media (default: no issues)")
    p.add_argument("--port", type=int, default=7860)
    p.set_defaults(func=_run)


def _run(a) -> int:
    try:
        data = AppData.load(a.scan, a.db)
    except ValueError as e:
        print(f"demo-qc app: {e}", file=sys.stderr)
        return 2
    # Only the media folders, never the database's folder: that is often the repo root (.env, code),
    # and on the Space the page is public.
    build_app(data).launch(server_port=a.port, allowed_paths=data.media_dirs())
    return 0
