"""The fixed evaluation sample and the blind labeling app (I7, decision D7).

`configs/sample.yaml` holds a `definition` (dataset, pinned revision, seed, per-task counts, tune
fraction, own-label count) and, once drawn, the `episodes`. The draw never reads the operator
label, so the share of failures among policy episodes stays what the benchmark has. Prompts and
thresholds are tuned only on `split: tune`; results are reported on `split: test`.

Each of us labels the sample's 50 own-label episodes into `labels/own_50_<initials>.csv` with
`demo-qc label`. The app shows the task, the length and the clip: never the operator label, the
policy, or whether the episode is a human demo.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import re
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from demo_qc.load import VideoSource, episode_source, first_task, resolve_camera
from demo_qc.schema import OPERATOR_LABELS, OWN_LABEL_COLUMNS, SPLITS, SchemaError, _atomic_write, read_own_labels

DEFAULT_SAMPLE = "configs/sample.yaml"
SAMPLE_COLUMNS = ("episode_index", "task", "source", "split", "own_label")
HEADER = (
    "# Fixed evaluation sample (decision D7). `demo-qc sample` draws it from `definition` and, when\n"
    "# run again, checks that it is unchanged. Redraw (--force) only before any result exists.\n"
    "# Tune prompts and thresholds on split: tune; report results on split: test.\n"
)


class SampleChanged(RuntimeError):
    """The committed sample no longer matches what its definition draws."""


def episode_table(episodes_meta: pd.DataFrame) -> pd.DataFrame:
    """episode_index, task and source of every episode. The outcome columns are left out on purpose."""
    policy = (
        episodes_meta["policy_type"] if "policy_type" in episodes_meta else pd.Series(None, index=episodes_meta.index)
    )
    table = pd.DataFrame(
        {
            "episode_index": episodes_meta["episode_index"].astype(int),
            "task": episodes_meta["tasks"].map(first_task),
            "source": policy.map(episode_source),
        }
    )
    return table.sort_values("episode_index").reset_index(drop=True)


def draw_sample(
    table: pd.DataFrame, per_task_human: int, per_task_policy: int, tune_fraction: float, n_own: int, seed: int
) -> pd.DataFrame:
    """Balanced over tasks and human vs. policy; policy episodes rotate over the policies of a task.

    The tune split is stratified by (task, human/policy). Own-label episodes come from the test
    split, spread over those cells. `table` needs only episode_index, task and source.
    """
    table = table.sort_values("episode_index").reset_index(drop=True)  # row order must not matter
    rng = np.random.default_rng(seed)
    rows = []
    for task in sorted(table["task"].unique()):
        cur = table[table["task"] == task]
        human = cur.loc[cur["source"] == "human", "episode_index"].to_numpy()
        rows += [
            (int(i), task, "human") for i in rng.choice(human, size=min(per_task_human, len(human)), replace=False)
        ]
        pol = cur[cur["source"] != "human"]
        policies = sorted(pol["source"].unique())
        rng.shuffle(policies)
        pools = {p: list(rng.permutation(pol.loc[pol["source"] == p, "episode_index"].to_numpy())) for p in policies}
        picked = 0
        while picked < per_task_policy and any(pools.values()):
            for p in policies:
                if picked < per_task_policy and pools[p]:
                    rows.append((int(pools[p].pop()), task, p))
                    picked += 1
    df = pd.DataFrame(rows, columns=["episode_index", "task", "source"])
    df["kind"] = np.where(df["source"] == "human", "human", "policy")
    df["split"] = "test"
    for _, idx in df.groupby(["task", "kind"]).groups.items():
        idx = sorted(idx)
        df.loc[rng.choice(idx, size=int(round(len(idx) * tune_fraction)), replace=False), "split"] = "tune"
    test = df[df["split"] == "test"]
    cells = [sorted(idx) for idx in test.groupby(["task", "kind"]).groups.values()]
    per_cell = n_own // len(cells) if cells else 0
    chosen = [int(i) for idx in cells for i in rng.choice(idx, size=min(per_cell, len(idx)), replace=False)]
    rest = sorted(set(test.index) - set(chosen))
    chosen += [int(i) for i in rng.choice(rest, size=max(0, min(n_own - len(chosen), len(rest))), replace=False)]
    df["own_label"] = df.index.isin(chosen)
    return df.sort_values("episode_index").reset_index(drop=True)[list(SAMPLE_COLUMNS)]


def render(definition: dict, sample: pd.DataFrame) -> str:
    """The sample file's text. Nothing in it depends on when or by which commit it was drawn."""
    counts = {
        "episodes": len(sample),
        "tasks": int(sample["task"].nunique()),
        "human": int((sample["source"] == "human").sum()),
        "policy": int((sample["source"] != "human").sum()),
        "tune": int((sample["split"] == "tune").sum()),
        "test": int((sample["split"] == "test").sum()),
        "own_labels": int(sample["own_label"].sum()),
    }
    episodes = [
        {
            "episode_index": int(r.episode_index),
            "task": r.task,
            "source": r.source,
            "split": r.split,
            "own_label": bool(r.own_label),
        }
        for r in sample.itertuples()
    ]
    doc = {"definition": definition, "counts": counts, "episodes": episodes}
    return HEADER + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=200, allow_unicode=True)


def _episodes_meta(dataset: str, revision: str | None) -> pd.DataFrame:
    from demo_qc.load import open_video_source

    return open_video_source(dataset, revision)[1]


def build_sample_file(
    path: str | Path = DEFAULT_SAMPLE,
    force: bool = False,
    episodes_meta: Callable[[str, str | None], pd.DataFrame] | None = None,
) -> tuple[Path, str]:
    """Draw the sample from the file's definition. Returns (path, 'written' | 'unchanged' | 'redrawn').

    If the file already lists episodes and the new draw differs, raise SampleChanged unless `force`.
    """
    path = Path(path)
    old = path.read_text(encoding="utf-8")
    doc = yaml.safe_load(old)
    d = doc["definition"]
    meta = (episodes_meta or _episodes_meta)(d["dataset"], d.get("revision"))
    sample = draw_sample(
        episode_table(meta),
        d["per_task"]["human"],
        d["per_task"]["policy"],
        d["tune_fraction"],
        d["own_labels"],
        d["seed"],
    )
    text = render(d, sample)
    if text == old:
        return path, "unchanged"
    if doc.get("episodes") and not force:
        raise SampleChanged(
            f"{path} no longer matches what its definition draws (the definition, the dataset or the code "
            "changed). Pass --force only if no result depends on this sample yet."
        )
    _atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path, "redrawn" if doc.get("episodes") else "written"


def read_sample(path: str | Path = DEFAULT_SAMPLE, split: str | None = None) -> tuple[pd.DataFrame, dict]:
    """(episodes, definition). `split` keeps only 'tune' or 'test' episodes."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not doc.get("episodes"):
        raise SchemaError(f"{path} lists no episodes yet; run `demo-qc sample`")
    df = pd.DataFrame(doc["episodes"])
    if tuple(df.columns) != SAMPLE_COLUMNS:
        raise SchemaError(f"{path}: episodes must have fields {list(SAMPLE_COLUMNS)}")
    if not set(df["split"]) <= set(SPLITS):
        raise SchemaError(f"{path}: split must be one of {SPLITS}")
    if (df["own_label"] & (df["split"] != "test")).any():
        raise SchemaError(f"{path}: own-label episodes must be in the test split")
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df, doc["definition"]


# Own labels (I7)

LABEL_GUIDE = {
    "successful": "the task was completed",
    "suboptimal": "completed, but not cleanly (for example several attempts)",
    "failure": "the task was not completed",
}


def labels_path(initials: str) -> Path:
    return Path("labels") / f"own_50_{initials.lower()}.csv"


def write_label_template(sample_path: str | Path, out: str | Path) -> Path:
    """The sample's own-label episodes in a fixed shuffled order, unlabeled.

    An existing file is kept as long as it lists the same episodes, so labeling resumes.
    """
    df, d = read_sample(sample_path)
    ids = np.random.default_rng(d["seed"] + 1).permutation(df.loc[df["own_label"], "episode_index"].to_numpy())
    out = Path(out)
    if out.exists():
        if set(read_own_labels(out)["episode_index"]) != {int(i) for i in ids}:
            raise SchemaError(f"{out} lists different episodes from the own-label set in {sample_path}")
        return out
    blank = pd.DataFrame({c: [""] * len(ids) for c in OWN_LABEL_COLUMNS})
    blank["episode_index"] = ids
    return _atomic_write(out, lambda tmp: blank.to_csv(tmp, index=False))


class LabelFile:
    """One person's label file. Every save rewrites it atomically."""

    def __init__(self, path: str | Path, labeler: str) -> None:
        self.path, self.labeler = Path(path), labeler
        self.df = read_own_labels(self.path)

    def __len__(self) -> int:
        return len(self.df)

    @property
    def done(self) -> int:
        return int((self.df["own_label"] != "").sum())

    def first_unlabeled(self) -> int:
        """Row of the first unlabeled episode; 0 when all are labeled."""
        empty = np.flatnonzero(self.df["own_label"].to_numpy() == "")
        return int(empty[0]) if len(empty) else 0

    def next_unlabeled(self, pos: int) -> int:
        """The next unlabeled row after `pos`, else simply the next row."""
        later = np.flatnonzero((self.df["own_label"].to_numpy() == "") & (np.arange(len(self.df)) > pos))
        return int(later[0]) if len(later) else min(pos + 1, len(self.df) - 1)

    def save(self, pos: int, label: str, reason: str = "") -> None:
        if label not in OPERATOR_LABELS:
            raise ValueError(f"label must be one of {OPERATOR_LABELS}, got {label!r}")
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.df.loc[pos, ["own_label", "own_reason", "labeler", "labeled_at"]] = [
            label,
            reason.strip(),
            self.labeler,
            now,
        ]
        _atomic_write(self.path, lambda tmp: self.df.to_csv(tmp, index=False))


def episode_header(pos: int, total: int, done: int, task: str) -> str:
    """Everything the app says about an episode, which keeps the labeler blind (D7).

    It takes no policy, label, episode index or length. The index hints at human vs. policy,
    since ArmnetBench numbers episodes by source, and the length hints at failure, since
    successful episodes are trimmed at the end and failures are not (D1). The GIF has a fixed
    frame count, so it doesn't show the length either.
    """
    return f"### Episode {pos + 1} of {total} · {done} labeled\n**Task:** {task}"


def side_by_side(frames: Sequence[np.ndarray]) -> np.ndarray:
    h = max(f.shape[0] for f in frames)
    return np.concatenate([np.pad(f, ((0, h - f.shape[0]), (0, 0), (0, 0))) for f in frames], axis=1)


def episode_gif(
    video: VideoSource,
    ep_index: int,
    cameras: Sequence[str],
    duration_s: float,
    n_frames: int = 48,
    max_side: int = 320,
    gif_fps: int = 8,
) -> bytes:
    """Animated GIF of the whole episode, cameras side by side."""
    from PIL import Image

    times = np.linspace(0.0, max(duration_s, 0.0), n_frames)
    per_cam = [video.frames(ep_index, cam, times, max_side=max_side) for cam in cameras]
    images = [Image.fromarray(side_by_side([frames[i] for frames in per_cam])) for i in range(n_frames)]
    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=1000 // gif_fps, loop=0)
    return buf.getvalue()


def launch_labeler(
    labels_csv: str | Path,
    labeler: str,
    sample_path: str | Path = DEFAULT_SAMPLE,
    cameras: Sequence[str] = ("front", "top"),
    share: bool = False,
    port: int | None = None,
) -> None:
    """Local Gradio app: one episode at a time, three labels and a one-line reason, saved at once."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage reports to Gradio's servers
    import gradio as gr

    from demo_qc.load import open_video_source

    _, d = read_sample(sample_path)
    labels = LabelFile(write_label_template(sample_path, labels_csv), labeler)
    video, eps, fps, all_cams = open_video_source(d["dataset"], d.get("revision"))
    cams = [resolve_camera(c, all_cams) for c in cameras]
    meta = eps.set_index("episode_index")
    cache: dict[int, str] = {}

    def duration(ep: int) -> float:
        return (int(meta.loc[ep, "length"]) - 1) / fps

    def clip(ep: int) -> str:
        if ep not in cache:
            gif = base64.b64encode(episode_gif(video, ep, cams, duration(ep))).decode()
            cache[ep] = f'<img alt="Episode clip" src="data:image/gif;base64,{gif}" style="max-width:100%">'
        return cache[ep]

    def show(pos):
        pos = int(np.clip(pos, 0, len(labels) - 1))
        row = labels.df.iloc[pos]
        ep = int(row["episode_index"])
        head = episode_header(pos, len(labels), labels.done, first_task(meta.loc[ep, "tasks"]))
        try:
            html = clip(ep)
        except Exception as e:  # show the error in the app instead of crashing it
            html = f"<p>Could not load the clip: {e}</p>"
        saved = f"Saved label: **{row['own_label'] or 'none'}**" + (
            f" ({row['own_reason']})" if row["own_reason"] else ""
        )
        return pos, head, html, row["own_reason"], saved

    def saver(label: str):
        def save(pos, reason):
            labels.save(int(pos), label, reason or "")
            return show(labels.next_unlabeled(int(pos)))

        return save

    guide = "  \n".join(f"**{k.capitalize()}**: {v}" for k, v in LABEL_GUIDE.items())
    with gr.Blocks(title="Label robot episodes") as app:
        gr.Markdown(
            f"## Label robot episodes ({labeler})\nWatch the clip, pick a label and write one line saying why. "
            f"Each label is saved to `{labels.path}` at once.\n\n{guide}"
        )
        pos = gr.State(labels.first_unlabeled())
        header, media, saved = gr.Markdown(), gr.HTML(), gr.Markdown()
        reason = gr.Textbox(label="One-line reason", placeholder="e.g. the ring ends on the peg at 21 s", max_lines=2)
        with gr.Row():
            back = gr.Button("◀ Back")
            order = (("successful", "primary"), ("suboptimal", "secondary"), ("failure", "stop"))
            buttons = {k: gr.Button(k.capitalize(), variant=v) for k, v in order}
            skip = gr.Button("Skip ▶")
        outs = [pos, header, media, reason, saved]
        app.load(show, inputs=pos, outputs=outs)
        back.click(lambda p: show(p - 1), inputs=pos, outputs=outs)
        skip.click(lambda p: show(p + 1), inputs=pos, outputs=outs)
        for label, button in buttons.items():
            button.click(saver(label), inputs=[pos, reason], outputs=outs)
    app.launch(share=share, server_port=port)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("sample", help="Draw the fixed evaluation sample, or check that it is unchanged")
    p.add_argument("--config", default=DEFAULT_SAMPLE, help=f"sample file (default {DEFAULT_SAMPLE})")
    p.add_argument("--force", action="store_true", help="redraw a changed sample; only before any result exists")
    p.set_defaults(func=_cmd_sample)

    lb = sub.add_parser("label", help="Label your 50 episodes blind in a local web app")
    lb.add_argument("--labeler", required=True, help="your initials, e.g. MM")
    lb.add_argument("--sample", default=DEFAULT_SAMPLE)
    lb.add_argument("--out", help="label file (default labels/own_50_<initials>.csv)")
    lb.add_argument("--cameras", default="front,top", help="cameras side by side (default front,top)")
    lb.add_argument("--share", action="store_true", help="also open a public Gradio link (off by default)")
    lb.add_argument("--port", type=int)
    lb.set_defaults(func=_cmd_label)


def _cmd_label(args: argparse.Namespace) -> int:
    if not re.fullmatch(r"[A-Za-z]{2,3}", args.labeler):
        print(f"demo-qc label: --labeler must be your initials (2-3 letters), got {args.labeler!r}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else labels_path(args.labeler)
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    launch_labeler(out, args.labeler.upper(), args.sample, cameras, args.share, args.port)
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    try:
        path, status = build_sample_file(args.config, force=args.force)
    except SampleChanged as e:
        print(f"demo-qc sample: {e}", file=sys.stderr)
        return 1
    df, _ = read_sample(path)
    print(
        f"{path}: {status}. {len(df)} episodes: {(df['split'] == 'tune').sum()} tune, "
        f"{(df['split'] == 'test').sum()} test; {int(df['own_label'].sum())} for own labels."
    )
    return 0
