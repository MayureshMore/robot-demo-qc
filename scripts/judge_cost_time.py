"""Cost and time of each judge setup (#7). Accuracy is not here; it is in the evaluation report (#9).

    python scripts/judge_cost_time.py
    python scripts/judge_cost_time.py --split tune --runs results/judge/<dataset>/runs.jsonl

Keeps the prompt version in --prompts (its hash), the chosen split, and the last record per
(episode, setup, model), then writes results/judge/<dataset>/cost_time.{md,csv}. Model seconds are
`latency_s`: time waiting for the model, not frame download.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demo_qc.judge import DEFAULT_PROMPTS, SETUPS, load_prompts  # noqa: E402
from demo_qc.labels import DEFAULT_SAMPLE, read_sample  # noqa: E402
from demo_qc.provenance import config_hash, stamp, tool_commit  # noqa: E402
from demo_qc.schema import _atomic_write, read_runs  # noqa: E402

COLUMNS = (
    "model", "setup", "episodes", "non_answers", "calls_per_episode", "images_per_episode",
    "mean_input_tokens", "mean_output_tokens", "usd_per_episode", "usd_total",
    "median_seconds", "p90_seconds",
)  # fmt: skip


def cost_time_table(runs: pd.DataFrame, prompts_sha: str, split: str) -> pd.DataFrame:
    """One row per (model, setup): what an episode costs in calls, images, tokens, dollars and seconds."""
    runs = runs[(runs["prompts_sha"] == prompts_sha) & (runs["split"] == split)]
    last = runs.sort_values("created_at").groupby(["episode_index", "setup", "model"]).tail(1)
    rows = []
    for (model, setup), g in last.groupby(["model", "setup"], sort=False):
        answered = g[g["error"].isna() | g["error"].isin(["refusal", "unparseable reply"])]
        rows.append(
            {
                "model": model,
                "setup": setup,
                "episodes": len(answered),
                "non_answers": int(answered["verdict"].isna().sum()),
                "calls_per_episode": answered["n_calls"].mean(),
                "images_per_episode": answered["n_images"].mean(),
                "mean_input_tokens": answered["input_tokens"].mean(),
                "mean_output_tokens": answered["output_tokens"].mean(),
                "usd_per_episode": answered["cost_usd"].mean(),
                "usd_total": answered["cost_usd"].sum(),
                "median_seconds": answered["latency_s"].median(),
                "p90_seconds": float(np.percentile(answered["latency_s"], 90)) if len(answered) else float("nan"),
            }
        )
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    order = {s: i for i, s in enumerate(SETUPS)}
    return table.sort_values(["model", "setup"], key=lambda c: c.map(order) if c.name == "setup" else c).reset_index(
        drop=True
    )


def markdown(table: pd.DataFrame, header: str, note: str) -> str:
    lines = [
        header,
        "",
        note,
        "",
        "| Model | Setup | Episodes | Non-answers | Calls / ep | Images / ep | Input tokens / ep | Output tokens / ep "
        "| $ / ep | $ total | Median s / ep | p90 s / ep |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.model} | {r.setup} | {r.episodes} | {r.non_answers} | {r.calls_per_episode:.0f} | "
            f"{r.images_per_episode:.0f} | {r.mean_input_tokens:,.0f} | {r.mean_output_tokens:,.0f} | "
            f"{r.usd_per_episode:.4f} | {r.usd_total:.2f} | {r.median_seconds:.1f} | {r.p90_seconds:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", default=DEFAULT_SAMPLE)
    ap.add_argument("--runs", help="default results/judge/<dataset>/runs.jsonl")
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS, help="the frozen prompt file; its hash selects the runs")
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--out", help="default results/judge/<dataset>/cost_time (writes .md and .csv)")
    args = ap.parse_args(argv)

    definition = read_sample(args.sample)[1]
    folder = Path("results/judge") / definition["dataset"].replace("/", "__")
    runs_path = Path(args.runs) if args.runs else folder / "runs.jsonl"
    out = Path(args.out) if args.out else folder / "cost_time"
    prompts_sha = config_hash(load_prompts(args.prompts))
    table = cost_time_table(read_runs(runs_path), prompts_sha, args.split)
    config = {
        "dataset": definition["dataset"],
        "revision": definition.get("revision"),
        "seed": definition.get("seed"),
        "split": args.split,
        "prompts_sha": prompts_sha,
        "runs": str(runs_path),
        "sample": str(args.sample),
    }
    header = stamp("scripts/judge_cost_time.py", config)
    note = (
        f"Judge cost and time per episode on the {args.split} split, prompts `{prompts_sha}`, from `{runs_path}`. "
        "Seconds are model time (`latency_s`), run one setup at a time (D13). Accuracy is in the evaluation report."
    )
    csv = table.assign(
        tool_commit=tool_commit(), config_sha=config_hash(config), prompts_sha=prompts_sha, split=args.split
    )
    _atomic_write(out.with_suffix(".csv"), lambda tmp: csv.to_csv(tmp, index=False))
    _atomic_write(out.with_suffix(".md"), lambda tmp: tmp.write_text(markdown(table, header, note), encoding="utf-8"))
    print(f"{out.with_suffix('.md')}, {out.with_suffix('.csv')}: {len(table)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
