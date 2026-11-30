"""The fixed evaluation sample, ground truth, and blind own labels.

* `configs/sample.yaml` defines the sample (dataset, pinned revision, seed, per-task counts,
  tune fraction). `demo-qc sample` fills in the episode list once; after that the sample is
  fixed, and the tune split is the only part prompts or thresholds may be tuned on.
* Ground truth is ArmnetBench's operator label per episode (`success_class` in
  meta/episodes): successful / failure / suboptimal. `ground_truth()` gives both treatments
  of "suboptimal" the evaluation reports: counted as success, or excluded.
* `labels/own_50.csv` holds your own labels for 50 test-split episodes, made blind: the file
  and the labeling app contain neither the operator label nor the policy name.
"""

from __future__ import annotations

import base64
import datetime as _dt
import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

OWN_COLUMNS = ["episode_index", "own_label", "own_reason", "labeler", "labeled_at"]


# ---------------------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------------------


def load_episode_meta(repo_id: str, revision: str | None = None) -> pd.DataFrame:
    """Per-episode metadata (no frames, no video) via LeRobotDatasetMetadata."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, revision=revision)
    cols = [c for c in meta.episodes.column_names if not c.startswith("stats/")]
    df = meta.episodes.select_columns(cols).to_pandas()
    df["task"] = df["tasks"].map(lambda t: str(list(t)[0]) if t is not None and len(t) else "")
    df["duration_s"] = (df["length"] / float(meta.fps)).round(2)
    df["source"] = df.get("policy_type", pd.Series("teleoperated", index=df.index)).map(
        lambda p: "human" if p in (None, "", "teleoperated") else f"policy:{p}")
    return df


def draw_sample(meta: pd.DataFrame, per_task_human: int, per_task_policy: int, tune_fraction: float,
                n_own: int, seed: int) -> pd.DataFrame:
    """Balanced over tasks and human vs policy. Policy episodes rotate over policies within a
    task. The outcome is not used for selection, so failure prevalence among policy episodes
    stays what the benchmark has."""
    rng = np.random.default_rng(seed)
    rows = []
    for task in sorted(meta["task"].unique()):
        t = meta[meta["task"] == task]
        human = t[t["source"] == "human"]["episode_index"].to_numpy()
        rows += [(int(i), task, "human") for i in rng.choice(human, size=min(per_task_human, len(human)), replace=False)]
        pol = t[t["source"] != "human"]
        policies = sorted(pol["source"].unique())
        rng.shuffle(policies)
        pools = {p: list(rng.permutation(pol[pol["source"] == p]["episode_index"].to_numpy())) for p in policies}
        picked = 0
        while picked < per_task_policy and any(pools.values()):
            for p in policies:
                if picked < per_task_policy and pools[p]:
                    rows.append((int(pools[p].pop()), task, p))
                    picked += 1
    df = pd.DataFrame(rows, columns=["episode_index", "task", "source"])
    df["kind"] = np.where(df["source"] == "human", "human", "policy")
    # Tune/test split, stratified by (task, human/policy).
    df["split"] = "test"
    for _, idx in df.groupby(["task", "kind"]).groups.items():
        idx = list(idx)
        n_tune = int(round(len(idx) * tune_fraction))
        df.loc[rng.choice(idx, size=n_tune, replace=False), "split"] = "tune"
    # Own labels: from the test split, spread over tasks and human/policy.
    df["own_label"] = False
    test = df[df["split"] == "test"]
    cells = list(test.groupby(["task", "kind"]).groups.values())
    per_cell = n_own // len(cells) if cells else 0
    chosen = []
    for idx in cells:
        chosen += list(rng.choice(list(idx), size=min(per_cell, len(idx)), replace=False))
    rest = [i for i in test.index if i not in set(chosen)]
    chosen += list(rng.choice(rest, size=max(0, min(n_own - len(chosen), len(rest))), replace=False))
    df.loc[chosen, "own_label"] = True
    return df.sort_values("episode_index").reset_index(drop=True)


def build_sample_file(path: str | Path = "configs/sample.yaml", force: bool = False) -> Path:
    """Fill `episodes` in sample.yaml from its `definition`. Refuses to redraw an existing
    sample unless `force` (redrawing after looking at results would leak into the test set)."""
    import yaml

    from .provenance import tool_commit

    path = Path(path)
    doc = yaml.safe_load(path.read_text())
    if doc.get("episodes") and not force:
        raise FileExistsError(f"{path} already has a fixed sample; pass --force only if no results depend on it.")
    d = doc["definition"]
    meta = load_episode_meta(d["dataset"], d.get("revision"))
    sample = draw_sample(meta, d["per_task"]["human"], d["per_task"]["policy"], d["tune_fraction"],
                         d["own_labels"], d["seed"])
    doc["drawn_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    doc["tool_commit"] = tool_commit()
    doc["counts"] = {
        "episodes": len(sample),
        "by_split": sample["split"].value_counts().to_dict(),
        "by_kind": sample["kind"].value_counts().to_dict(),
        "own_labels": int(sample["own_label"].sum()),
    }
    doc["episodes"] = [
        {"episode_index": int(r.episode_index), "task": r.task, "source": r.source, "split": r.split,
         "own_label": bool(r.own_label)} for r in sample.itertuples()
    ]
    header = ("# Fixed evaluation sample. Edit `definition`, then run `demo-qc sample --force` ONLY before any\n"
              "# results exist. Tune prompts and thresholds on split=tune; report on split=test.\n")
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120))
    return path


def read_sample(path: str | Path = "configs/sample.yaml", split: str | None = None) -> tuple[pd.DataFrame, dict]:
    import yaml

    doc = yaml.safe_load(Path(path).read_text())
    if not doc.get("episodes"):
        raise ValueError(f"{path} has no episodes yet; run `demo-qc sample` first.")
    df = pd.DataFrame(doc["episodes"])
    if split and split != "all":
        df = df[df["split"] == split]
    return df.reset_index(drop=True), doc["definition"]


def write_own_labels_template(sample_path: str | Path = "configs/sample.yaml", out: str | Path = "labels/own_50.csv") -> Path:
    """Blind template: episode ids only, in a shuffled order."""
    out = Path(out)
    if out.exists():
        existing = read_own_labels(out)
        if (existing["own_label"] != "").any():
            raise FileExistsError(f"{out} already has labels; not overwriting.")
    df, d = read_sample(sample_path)
    ids = df[df["own_label"]]["episode_index"].to_numpy()
    ids = np.random.default_rng(d["seed"] + 1).permutation(ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"episode_index": ids, "own_label": "", "own_reason": "", "labeler": "", "labeled_at": ""}).to_csv(out, index=False)
    return out


def read_own_labels(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    df["episode_index"] = df["episode_index"].astype(int)
    df["own_label"] = df["own_label"].str.strip().str.lower()
    return df


def write_atomic(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".csv")
    os.close(fd)
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------------------

TREATMENTS = {
    "suboptimal_as_success": "suboptimal counted as success",
    "suboptimal_excluded": "suboptimal episodes excluded",
}


def ground_truth(meta: pd.DataFrame, episode_ids, treatment: str) -> pd.Series:
    """episode_index -> 'success' | 'failure' from the operator label, under one treatment."""
    m = meta.set_index("episode_index").loc[list(episode_ids), "success_class"]
    if treatment == "suboptimal_as_success":
        return m.map({"successful": "success", "suboptimal": "success", "failure": "failure"}).dropna()
    if treatment == "suboptimal_excluded":
        return m[m != "suboptimal"].map({"successful": "success", "failure": "failure"}).dropna()
    raise ValueError(f"treatment must be one of {list(TREATMENTS)}")


# ---------------------------------------------------------------------------------------
# Labeling app
# ---------------------------------------------------------------------------------------


def episode_gif(ep, cameras: list[str], n_frames: int = 48, max_side: int = 360, fps: int = 8) -> bytes:
    """Animated GIF of the whole episode (cameras side by side)."""
    from PIL import Image

    from .judge import tile
    from .load import resolve_camera

    times = ep.frame_times(n_frames)
    cams = [resolve_camera(c, ep.camera_keys) for c in cameras]
    per_cam = [ep.frames(times, camera=c, max_side=max_side) for c in cams]
    images = [Image.fromarray(tile([pc[i] for pc in per_cam])) for i in range(len(times))]
    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0)
    return buf.getvalue()


def launch_labeler(labels_csv: str | Path, sample_path: str | Path = "configs/sample.yaml",
                   camera: str = "front,top", share: bool = False) -> None:
    """Gradio app: one episode at a time, Success / Failure + one-line reason, autosaves.

    Shows only the instruction and the clip: no operator label, no policy name."""
    import gradio as gr

    from .load import DemoDataset

    labels_csv = Path(labels_csv)
    df = read_own_labels(labels_csv)
    _, d = read_sample(sample_path)
    cameras = [c.strip() for c in camera.split(",") if c.strip()]
    print("Loading episode data (videos are not downloaded; frames stream on demand) ...")
    ds = DemoDataset(d["dataset"], episodes=sorted(df["episode_index"].tolist()), download_videos=False,
                     revision=d.get("revision"))
    cache: dict[int, bytes] = {}

    def gif_html(ep_index: int) -> str:
        if ep_index not in cache:
            cache[ep_index] = episode_gif(ds.episode(ep_index), cameras)
        b64 = base64.b64encode(cache[ep_index]).decode()
        return f'<img src="data:image/gif;base64,{b64}" style="max-width:100%;border-radius:8px">'

    def first_unlabeled() -> int:
        empty = df.index[df["own_label"] == ""]
        return int(empty[0]) if len(empty) else 0

    def show(i: int):
        i = int(np.clip(i, 0, len(df) - 1))
        r = df.iloc[i]
        ep = ds.episode(int(r["episode_index"]))
        done = int((df["own_label"] != "").sum())
        head = (f"### Episode {r['episode_index']}  ·  item {i + 1} of {len(df)}  ·  {done} labeled\n"
                f"**Instruction:** {ep.task}  \n**Length:** {ep.duration:.1f} s")
        try:
            media = gif_html(int(r["episode_index"]))
        except Exception as exc:
            media = f"<p>Could not load video: {exc}</p>"
        current = f"Current label: **{r['own_label'] or '—'}**" + (f" — {r['own_reason']}" if r["own_reason"] else "")
        return i, head, media, r["own_reason"], current

    def save(i: int, label: str, reason: str, labeler: str):
        df.loc[i, ["own_label", "own_reason", "labeler", "labeled_at"]] = [
            label, (reason or "").strip(), labeler or "", time.strftime("%Y-%m-%dT%H:%M:%S")]
        write_atomic(df, labels_csv)
        nxt = df.index[(df["own_label"] == "") & (df.index > i)]
        return show(int(nxt[0]) if len(nxt) else min(i + 1, len(df) - 1))

    with gr.Blocks(title="Label robot episodes") as app:
        gr.Markdown("## Label robot episodes: success or failure\nWatch the clip, pick a label and write one line "
                    "saying why. Labels save to the CSV immediately. Operator labels and policy names are hidden.")
        idx = gr.State(first_unlabeled())
        header = gr.Markdown()
        media = gr.HTML()
        current = gr.Markdown()
        with gr.Row():
            b_prev = gr.Button("◀ Back")
            b_succ = gr.Button("Success", variant="primary")
            b_fail = gr.Button("Failure", variant="stop")
            b_next = gr.Button("Skip ▶")
        with gr.Row():
            reason = gr.Textbox(label="One-line reason", placeholder="e.g. ring ends on the peg at 21 s",
                                lines=1, max_lines=2, scale=4)
            labeler = gr.Textbox(label="Initials", value=os.environ.get("USER", "")[:8], lines=1, max_lines=1, scale=1)
        outs = [idx, header, media, reason, current]
        app.load(show, inputs=idx, outputs=outs)
        b_prev.click(lambda i: show(i - 1), inputs=idx, outputs=outs)
        b_next.click(lambda i: show(i + 1), inputs=idx, outputs=outs)
        b_succ.click(lambda i, r, l: save(i, "success", r, l), inputs=[idx, reason, labeler], outputs=outs)
        b_fail.click(lambda i, r, l: save(i, "failure", r, l), inputs=[idx, reason, labeler], outputs=outs)
    app.launch(share=share)
