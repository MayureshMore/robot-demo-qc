"""The fixed evaluation sample (I7, decision D7). The labeling app (#5) joins this module later.

`configs/sample.yaml` holds a `definition` (dataset, pinned revision, seed, per-task counts, tune
fraction, own-label count) and, once drawn, the `episodes`. The draw never reads the operator
label, so the share of failures among policy episodes stays what the benchmark has. Prompts and
thresholds are tuned only on `split: tune`; results are reported on `split: test`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from demo_qc.load import episode_source, first_task
from demo_qc.schema import SPLITS, SchemaError, _atomic_write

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


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("sample", help="Draw the fixed evaluation sample, or check that it is unchanged")
    p.add_argument("--config", default=DEFAULT_SAMPLE, help=f"sample file (default {DEFAULT_SAMPLE})")
    p.add_argument("--force", action="store_true", help="redraw a changed sample; only before any result exists")
    p.set_defaults(func=_cmd_sample)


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
