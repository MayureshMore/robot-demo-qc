"""Tune-split scores of each judge prompt version, and which version the keep rule picks (#7, D14).

    python scripts/judge_tune_scores.py

Reads split: tune only; results on split: test are in the evaluation report (#9). For every prompt
version in runs.jsonl it keeps the last record per (episode, setup, model). It scores those records
against the operator labels, with failure as the positive class (D6), under both suboptimal
treatments. Then it applies the rule set before tuning (D14). A revision is kept only if it raises
the mean balanced accuracy of the four setups, with suboptimal counted as success. A tie goes to the
higher mean failure recall, and an exact tie to the earlier version. Only versions that answered
every tune episode in every setup take part. Writes results/judge/<dataset>/tune_prompts.{md,csv}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demo_qc.judge import FINAL_ERRORS, SETUPS  # noqa: E402
from demo_qc.labels import DEFAULT_SAMPLE, read_sample  # noqa: E402
from demo_qc.metrics import TREATMENTS, binary_metrics, bootstrap_ci, failure_truth, predicted_failure  # noqa: E402
from demo_qc.provenance import config_hash, stamp, tool_commit  # noqa: E402
from demo_qc.schema import _atomic_write, read_runs  # noqa: E402

RULE_TREATMENT = "suboptimal_as_success"
SCORE_COLUMNS = (
    "model", "prompts_sha", "setup", "treatment", "episodes", "answered", "non_answers", "n",
    "failure_recall", "failure_recall_lo", "failure_recall_hi", "failure_precision",
    "balanced_accuracy", "balanced_accuracy_lo", "balanced_accuracy_hi", "tp", "fn", "fp", "tn",
)  # fmt: skip


def operator_labels(dataset: str, revision: str | None) -> pd.Series:
    """The operator's success_class per episode_index, from the dataset's episode metadata."""
    from demo_qc.load import open_video_source

    eps = open_video_source(dataset, revision)[1]
    return eps.set_index("episode_index")["success_class"]


def tune_scores(runs: pd.DataFrame, labels: pd.Series, episodes: list[int]) -> pd.DataFrame:
    """One row per (model, prompt version, setup, treatment) on the tune episodes."""
    runs = runs[(runs["split"] == "tune") & runs["episode_index"].isin(episodes)]
    last = runs.sort_values("created_at").groupby(["episode_index", "setup", "model", "prompts_sha"]).tail(1)
    answered = last[last["verdict"].notna() | last["error"].isin(FINAL_ERRORS)]
    rows = []
    for (model, sha, setup), g in answered.groupby(["model", "prompts_sha", "setup"], sort=False):
        g = g.set_index("episode_index")
        for treatment in TREATMENTS:
            truth = failure_truth(labels.loc[g.index], treatment)
            pred = predicted_failure(g.loc[truth.index, "verdict"])
            m = binary_metrics(truth.to_numpy(), pred)
            ci = bootstrap_ci(truth.to_numpy(), pred, keys=("failure_recall", "balanced_accuracy"))
            rows.append(
                {
                    "model": model,
                    "prompts_sha": sha,
                    "setup": setup,
                    "treatment": treatment,
                    "episodes": len(episodes),
                    "answered": len(g),
                    "non_answers": int(g["verdict"].isna().sum()),
                    "n": m["n"],
                    "failure_recall": m["failure_recall"],
                    "failure_recall_lo": ci["failure_recall"][0],
                    "failure_recall_hi": ci["failure_recall"][1],
                    "failure_precision": m["failure_precision"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "balanced_accuracy_lo": ci["balanced_accuracy"][0],
                    "balanced_accuracy_hi": ci["balanced_accuracy"][1],
                    **{k: m[k] for k in ("tp", "fn", "fp", "tn")},
                }
            )
    order = {s: i for i, s in enumerate(SETUPS)}
    table = pd.DataFrame(rows, columns=list(SCORE_COLUMNS))
    table["first_run"] = table["prompts_sha"].map(runs.groupby("prompts_sha")["created_at"].min())
    table = table.sort_values(
        ["model", "first_run", "setup", "treatment"], key=lambda c: c.map(order) if c.name == "setup" else c
    )
    return table.drop(columns="first_run").reset_index(drop=True)


def versions(scores: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, prompt version) in the order first run, with the rule's means and its pick."""
    rule = scores[scores["treatment"] == RULE_TREATMENT]
    first_run = runs[runs["split"] == "tune"].groupby("prompts_sha")["created_at"].min()
    rows = []
    for (model, sha), g in rule.groupby(["model", "prompts_sha"], sort=False):
        complete = set(g["setup"]) == set(SETUPS) and bool((g["answered"] == g["episodes"]).all())
        rows.append(
            {
                "model": model,
                "prompts_sha": sha,
                "first_run": first_run[sha],
                "complete": complete,
                "mean_balanced_accuracy": g["balanced_accuracy"].mean(),
                "mean_failure_recall": g["failure_recall"].mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values(["model", "first_run"]).reset_index(drop=True)
    table["kept"] = False
    for _, g in table[table["complete"]].groupby("model", sort=False):
        best = None
        for i, v in g.iterrows():
            key = (round(v["mean_balanced_accuracy"], 9), round(v["mean_failure_recall"], 9))
            if best is None or key > best[1]:
                best = (i, key)
        table.loc[best[0], "kept"] = True
    return table


def markdown(summary: pd.DataFrame, scores: pd.DataFrame, header: str, note: str) -> str:
    lines = [
        header,
        "",
        note,
        "",
        "| Model | Prompts | First run (UTC) | Complete | Mean balanced acc | Mean failure recall | Kept |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in summary.itertuples():
        lines.append(
            f"| {v.model} | `{v.prompts_sha}` | {str(v.first_run)[:16].replace('T', ' ')} | "
            f"{'yes' if v.complete else 'no'} | "
            f"{v.mean_balanced_accuracy:.2f} | {v.mean_failure_recall:.2f} | {'**kept**' if v.kept else ''} |"
        )
    for treatment, label in TREATMENTS.items():
        lines += ["", f"Per setup, {label}:", ""]
        lines.append(
            "| Model | Prompts | Setup | Answered | Non-answers | n | Failure recall [95% CI] | Failure precision "
            "| Balanced acc [95% CI] | TP | FN | FP | TN |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in scores[scores["treatment"] == treatment].itertuples():
            lines.append(
                f"| {r.model} | `{r.prompts_sha}` | {r.setup} | {r.answered}/{r.episodes} | {r.non_answers} | {r.n} | "
                f"{r.failure_recall:.2f} [{r.failure_recall_lo:.2f}, {r.failure_recall_hi:.2f}] | "
                f"{r.failure_precision:.2f} | {r.balanced_accuracy:.2f} "
                f"[{r.balanced_accuracy_lo:.2f}, {r.balanced_accuracy_hi:.2f}] | {r.tp} | {r.fn} | {r.fp} | {r.tn} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", default=DEFAULT_SAMPLE)
    ap.add_argument("--runs", help="default results/judge/<dataset>/runs.jsonl")
    ap.add_argument("--out", help="default results/judge/<dataset>/tune_prompts (writes .md and .csv)")
    args = ap.parse_args(argv)

    sample, definition = read_sample(args.sample, split="tune")
    folder = Path("results/judge") / definition["dataset"].replace("/", "__")
    runs_path = Path(args.runs) if args.runs else folder / "runs.jsonl"
    out = Path(args.out) if args.out else folder / "tune_prompts"
    episodes = sample["episode_index"].tolist()
    runs = read_runs(runs_path)
    scores = tune_scores(runs, operator_labels(definition["dataset"], definition.get("revision")), episodes)
    summary = versions(scores, runs)
    config = {
        "dataset": definition["dataset"],
        "revision": definition.get("revision"),
        "seed": definition.get("seed"),
        "split": "tune",
        "runs": str(runs_path),
        "sample": str(args.sample),
        "prompt_versions": summary["prompts_sha"].tolist(),
    }
    header = stamp("scripts/judge_tune_scores.py", config)
    note = (
        f"Judge prompt versions on the {len(episodes)} tune episodes, from `{runs_path}`. Tuning evidence, not "
        "results: the keep rule (D14) uses the mean over the four setups with suboptimal counted as success. "
        "Results on split: test are in the evaluation report (#9)."
    )
    csv = scores.merge(summary[["model", "prompts_sha", "kept"]], on=["model", "prompts_sha"]).assign(
        tool_commit=tool_commit(), config_sha=config_hash(config)
    )
    _atomic_write(out.with_suffix(".csv"), lambda tmp: csv.to_csv(tmp, index=False))
    _atomic_write(
        out.with_suffix(".md"), lambda tmp: tmp.write_text(markdown(summary, scores, header, note), encoding="utf-8")
    )
    kept = ", ".join(f"{v.model} `{v.prompts_sha}`" for v in summary[summary["kept"]].itertuples())
    print(f"{out.with_suffix('.md')}, {out.with_suffix('.csv')}: {len(summary)} versions; kept {kept or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
