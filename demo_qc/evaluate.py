"""Evaluation report (M3): judge setups, rule checks and label agreement against the operator labels.

Conventions (docs/decisions.md): failure is the positive class and the headline is failure recall
(D6); "suboptimal" is reported both ways (D2); every rate has a 95% bootstrap CI, and one setup is
called better than another only when the paired CI of the difference excludes 0. Judge records
come from one frozen prompt version, the last record per (episode, setup). A network or frame
error is not an answer: that episode is missing for that setup. A refusal or an unreadable reply
is an answer, scored as failure (D12). A missing input gives a "not available yet" line, never 0.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from demo_qc.metrics import (
    TREATMENTS,
    binary_metrics,
    bootstrap_ci,
    cohen_kappa,
    failure_truth,
    kappa_ci,
    paired_difference,
    predicted_failure,
)

SETUP_LABELS = {
    "last": "Last frame",
    "key3": "First, middle, last frame",
    "even8": "8 evenly spaced frames",
    "skeptic": "Skeptic panel (8 frames, 3 calls)",
}
HEADLINE = ("failure_recall", "failure_precision", "balanced_accuracy")
DEFAULT_OUT = "results/eval"


def fmt_ci(value: float, ci: tuple[float, float]) -> str:
    if not np.isfinite(value):
        return "–"
    return f"{value:.0%} [{ci[0]:.0%}, {ci[1]:.0%}]"


def final_runs(runs: pd.DataFrame, model: str, prompts_sha: str) -> pd.DataFrame:
    """The answer per (episode, setup) for one model and one prompt version.

    The last record per key wins. A last record that is a network or frame error has no answer,
    so the episode is left out for that setup.
    """
    from demo_qc.judge import FINAL_ERRORS

    r = runs[(runs["model"] == model) & (runs["prompts_sha"] == prompts_sha)]
    r = r.groupby(["episode_index", "setup"], sort=False).tail(1)
    answered = r["verdict"].notna() | r["error"].isin(FINAL_ERRORS)
    return r[answered].reset_index(drop=True)


def judge_table(runs: pd.DataFrame, truth: pd.Series) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Per setup: episodes, non-answers, rates with CIs, confusion counts; and each setup's predictions."""
    rows, preds = [], {}
    for setup in [s for s in SETUP_LABELS if s in set(runs["setup"])]:
        g = runs[(runs["setup"] == setup) & runs["episode_index"].isin(truth.index)].set_index("episode_index")
        if g.empty:
            continue
        pred = pd.Series(predicted_failure(g["verdict"]), index=g.index)
        t = truth.loc[g.index].to_numpy()
        m, ci = binary_metrics(t, pred.to_numpy()), bootstrap_ci(t, pred.to_numpy(), keys=HEADLINE)
        rows.append(
            {"setup": setup, "episodes": len(g), "non_answers": int(g["verdict"].isna().sum()), **m}
            | {f"{k}_lo": ci[k][0] for k in HEADLINE}
            | {f"{k}_hi": ci[k][1] for k in HEADLINE}
            | {"mean_seconds": float(g["latency_s"].mean()), "mean_cost_usd": float(g["cost_usd"].mean())}
        )
        preds[setup] = pred
    return pd.DataFrame(rows), preds


def pairwise_table(preds: Mapping[str, pd.Series], truth: pd.Series, key: str = "failure_recall") -> pd.DataFrame:
    """Paired difference in one rate for every two setups, on the episodes both answered."""
    rows = []
    for a, b in combinations(preds, 2):
        idx = preds[a].index.intersection(preds[b].index)
        d, lo, hi = paired_difference(
            truth.loc[idx].to_numpy(), preds[a].loc[idx].to_numpy(), preds[b].loc[idx].to_numpy(), key
        )
        differs = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
        rows.append(
            {
                "a": a,
                "b": b,
                "metric": key,
                "episodes": len(idx),
                "difference": d,
                "lo": lo,
                "hi": hi,
                "differs": differs,
            }
        )
    return pd.DataFrame(rows)


def layer_table(preds: Mapping[str, pd.Series], truth: pd.Series, scan: pd.DataFrame) -> pd.DataFrame:
    """Rule checks, each judge setup, and judge OR rules as failure detectors on the same episodes."""
    flags = scan.set_index("episode_index")["flags"].fillna("").astype(str)
    idx = truth.index.intersection(flags.index)
    rules = {
        "any rule flag": flags.loc[idx] != "",
        "any flag except length": flags.loc[idx].map(lambda f: any(c != "length" for c in f.split(";") if c)),
    }
    rows = []

    def add(layer: str, pred: pd.Series, extra: dict | None = None) -> None:
        t, p = truth.loc[pred.index].to_numpy(), pred.to_numpy(bool)
        m, ci = binary_metrics(t, p), bootstrap_ci(t, p, keys=("failure_recall", "failure_precision"))
        ci_cols = {f"{k}_{side}": ci[k][i] for k in ci for i, side in enumerate(("lo", "hi"))}
        rows.append({"layer": layer, "episodes": len(pred), **m, **ci_cols, **(extra or {})})

    for name, pred in rules.items():
        add(f"Rules: {name}", pred)
    # The length check partly encodes the label on ArmnetBench (D1), so every count and the OR
    # row also come without it (columns ending in _no_length).
    variants = (
        ("any rule flag", "", "Judge OR rules"),
        ("any flag except length", "_no_length", "Judge OR rules except length"),
    )
    for setup, judge in preds.items():
        common = judge.index.intersection(idx)
        j, failures = judge.loc[common], truth.loc[common]
        judge_missed = failures & ~j
        counts = {"judge_missed": int(judge_missed.sum())}
        for name, suffix, _ in variants:
            r = rules[name].loc[common]
            rules_missed = failures & ~r
            counts |= {
                f"of_those_caught_by_rules{suffix}": int((judge_missed & r).sum()),
                f"rules_missed{suffix}": int(rules_missed.sum()),
                f"of_those_caught_by_judge{suffix}": int((rules_missed & j).sum()),
            }
        add(f"Judge: {setup}", j, counts)
        for name, _, layer in variants:
            add(f"{layer}: {setup}", j | rules[name].loc[common])
    df = pd.DataFrame(rows)
    # Counts exist on the judge rows only; nullable ints keep them whole (1, not 1.0) elsewhere.
    counts = [c for c in df.columns if c.startswith(("judge_missed", "of_those_caught", "rules_missed"))]
    return df.astype({c: "Int64" for c in counts})


def agreement_table(labels: Mapping[str, pd.Series], operator: pd.Series) -> pd.DataFrame:
    """Cohen's kappa (three classes) for each pair of labelers and for each labeler vs. the operators."""
    raters = {**labels, "operators": operator}
    rows = []
    for a, b in combinations(raters, 2):
        idx = raters[a].index.intersection(raters[b].index)
        if not len(idx):
            continue
        x, y = raters[a].loc[idx], raters[b].loc[idx]
        lo, hi = kappa_ci(x, y)
        rows.append(
            {
                "rater_a": a,
                "rater_b": b,
                "episodes": len(idx),
                "agreement": float((x.to_numpy() == y.to_numpy()).mean()),
            }
            | {"kappa": cohen_kappa(x, y), "kappa_lo": lo, "kappa_hi": hi}
        )
    return pd.DataFrame(rows)


def operator_labels(dataset: str, revision: str | None, cache: Path) -> pd.Series:
    """episode_index -> success_class from the dataset's metadata, cached so evaluation runs offline."""
    if cache.exists():
        df = pd.read_csv(cache, comment="#")
    else:
        from demo_qc.load import open_video_source
        from demo_qc.schema import _atomic_write

        eps = open_video_source(dataset, revision)[1]
        df = eps[["episode_index", "success_class"]]

        def write(tmp: Path) -> None:
            with tmp.open("w", encoding="utf-8") as f:
                f.write(f"# operator labels from {dataset}@{revision}\n")
                df.to_csv(f, index=False)

        _atomic_write(cache, write)
    return df.set_index("episode_index")["success_class"].astype(str)


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows)]


def evaluate(
    sample_path: str | Path,
    runs_path: str | Path | None,
    scan_path: str | Path | None,
    label_paths: Mapping[str, str | Path],
    out_dir: str | Path = DEFAULT_OUT,
    model: str | None = None,
    prompts_sha: str | None = None,
    split: str = "test",
    operator: pd.Series | None = None,
) -> dict:
    """Write evaluation.md and its CSVs to `out_dir`. Returns the tables for tests and scripts."""
    from demo_qc.judge import DEFAULT_PROMPTS, load_prompts
    from demo_qc.labels import read_sample
    from demo_qc.provenance import config_hash, stamp, tool_commit
    from demo_qc.schema import _atomic_write, read_own_labels, read_runs, read_scan

    out = Path(out_dir)
    sample, definition = read_sample(sample_path, split)
    ids = pd.Index(sample["episode_index"].astype(int))
    if operator is None:
        operator = operator_labels(definition["dataset"], definition.get("revision"), out / "operator_labels.csv")
    operator = operator.loc[operator.index.intersection(ids)]

    runs = read_runs(runs_path) if runs_path and Path(runs_path).exists() else None
    if runs is not None and len(runs):
        model = model or (runs["model"].iloc[-1] if runs["model"].nunique() == 1 else None)
        if model is None:
            raise ValueError(f"{runs_path} holds several models; pass --model")
        prompts_sha = prompts_sha or config_hash(load_prompts(DEFAULT_PROMPTS))
        runs = final_runs(runs, model, prompts_sha)
    scan = read_scan(scan_path) if scan_path and Path(scan_path).exists() else None
    labels = {}
    for who, path in sorted(label_paths.items()):
        if Path(path).exists():
            own = read_own_labels(path).set_index("episode_index")["own_label"]
            labels[who] = own[own != ""]  # unlabeled rows are not labels

    config = {
        "dataset": definition["dataset"],
        "revision": definition.get("revision"),
        "seed": definition.get("seed"),
        "split": split,
        "episodes": len(ids),
        "model": model,
        "prompts_sha": prompts_sha,
        "scan": str(scan_path) if scan is not None else None,
        "labels": {k: str(v) for k, v in sorted(label_paths.items()) if k in labels},
    }
    csha = config_hash(config)
    counts = operator.value_counts()
    md = [
        stamp("demo-qc evaluate", config),
        "",
        "# Evaluation: judge setups, rule checks and label agreement",
        "",
        f"`{definition['dataset']}`, {split} split: {len(ids)} episodes. Operator labels: "
        + ", ".join(f"{k} {counts.get(k, 0)}" for k in ("successful", "failure", "suboptimal"))
        + ".",
        f"Judge: `{model}`, prompts `{prompts_sha}`." if runs is not None else "Judge: _no runs yet._",
        "",
    ]
    tables: dict[str, pd.DataFrame] = {}
    for treatment, description in TREATMENTS.items():
        truth = failure_truth(operator, treatment)
        md += [f"## Ground truth: {description}", "", f"{len(truth)} episodes, {int(truth.sum())} failures.", ""]
        preds: dict[str, pd.Series] = {}
        md += ["### Judge setups", ""]
        if runs is None or not len(runs):
            md += ["_Not available yet: no judge runs for the frozen prompts._", ""]
        else:
            jt, preds = judge_table(runs, truth)
            pw = pairwise_table(preds, truth)
            rows = [
                [SETUP_LABELS[r.setup], str(r.episodes), str(r.non_answers)]
                + [fmt_ci(getattr(r, k), (getattr(r, f"{k}_lo"), getattr(r, f"{k}_hi"))) for k in HEADLINE]
                + [f"{r.tp}/{r.fn}/{r.fp}/{r.tn}"]
                for r in jt.itertuples()
            ]
            header = ["Setup", "Episodes", "Non-answers", "Failure recall [95% CI]"]
            header += ["Failure precision [95% CI]", "Balanced accuracy [95% CI]", "TP/FN/FP/TN"]
            md += [*_md_table(header, rows), ""]
            md += [
                "One setup counts as better than another only when the paired 95% CI of the difference excludes 0.",
                "",
            ]
            md += ["### Paired differences in failure recall", ""]
            rows = [
                [SETUP_LABELS[r.a], SETUP_LABELS[r.b], f"{r.difference:+.0%} [{r.lo:+.0%}, {r.hi:+.0%}]"]
                + ["yes" if r.differs else "no"]
                for r in pw.itertuples()
            ]
            md += [*_md_table(["A", "B", "A − B [95% CI]", "Different?"], rows), ""]
            tables[f"judge_{treatment}"], tables[f"pairwise_{treatment}"] = jt, pw
        md += ["### Rule checks and the judge", ""]
        if scan is None:
            md += ["_Not available yet: no scan of the sample (#14)._", ""]
        else:
            lt = layer_table(preds, truth, scan)
            rows = [
                [r.layer, str(r.episodes), fmt_ci(r.failure_recall, (r.failure_recall_lo, r.failure_recall_hi))]
                + [fmt_ci(r.failure_precision, (r.failure_precision_lo, r.failure_precision_hi))]
                for r in lt.itertuples()
            ]
            md += [
                *_md_table(["Detector", "Episodes", "Failure recall [95% CI]", "Failure precision [95% CI]"], rows),
                "",
            ]
            for r in lt[lt["layer"].str.startswith("Judge: ")].itertuples():
                md.append(
                    f"- {r.layer[7:]}: rules caught {r.of_those_caught_by_rules} of the {r.judge_missed} failures "
                    f"the judge missed ({r.of_those_caught_by_rules_no_length} without the length check); the "
                    f"judge caught {r.of_those_caught_by_judge} of the {r.rules_missed} the rules missed "
                    f"({r.of_those_caught_by_judge_no_length} of {r.rules_missed_no_length} without the length check)."
                )
            md += ["", "Successful episodes were trimmed at success and failures were not (D1), so the length check "
                   "partly encodes the label here; the row without length is the fairer one.", ""]  # fmt: skip
            tables[f"layers_{treatment}"] = lt
    md += ["## Label agreement", ""]
    if not labels:
        md += ["_Not available yet: no own-label files (#22–#24)._", ""]
    else:
        at = agreement_table(labels, operator)
        rows = [
            [
                r.rater_a,
                r.rater_b,
                str(r.episodes),
                f"{r.agreement:.0%}",
                f"{r.kappa:.2f} [{r.kappa_lo:.2f}, {r.kappa_hi:.2f}]",
            ]
            for r in at.itertuples()
        ]
        md += ["Three classes: successful, suboptimal, failure.", ""]
        md += [*_md_table(["Rater A", "Rater B", "Episodes", "Same label", "Cohen's kappa [95% CI]"], rows), ""]
        tables["agreement"] = at

    out.mkdir(parents=True, exist_ok=True)
    _atomic_write(out / "evaluation.md", lambda tmp: tmp.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8"))
    for name, df in tables.items():
        df = df.assign(tool_commit=tool_commit(), config_sha=csha)
        _atomic_write(out / f"{name}.csv", lambda tmp, df=df: df.to_csv(tmp, index=False))
    return {"config_sha": csha, "tables": tables, "markdown": "\n".join(md)}


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("evaluate", help="Evaluate judge setups and rule checks against labels")
    p.add_argument("--sample", default="configs/sample.yaml")
    p.add_argument("--runs", help="judge runs (default results/judge/<dataset>/runs.jsonl)")
    p.add_argument("--scan", help="scan CSV of the sample (#14)")
    p.add_argument("--labels", nargs="*", default=None, help="own-label files (default labels/own_50_*.csv)")
    p.add_argument("--model", help="judge model, if the runs file holds several")
    p.add_argument("--prompts-sha", help="frozen prompt version (default: hash of configs/judge_prompts.yaml)")
    p.add_argument("--split", default="test", choices=["tune", "test"])
    p.add_argument("--out", default=DEFAULT_OUT)
    p.set_defaults(func=_cmd_evaluate)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from demo_qc.labels import read_sample

    dataset = read_sample(args.sample)[1]["dataset"]
    runs = args.runs or f"results/judge/{dataset.replace('/', '__')}/runs.jsonl"
    files = [Path(p) for p in args.labels] if args.labels is not None else sorted(Path("labels").glob("own_50_*.csv"))
    labels = {p.stem.removeprefix("own_50_").upper(): p for p in files}
    try:
        result = evaluate(args.sample, runs, args.scan, labels, args.out, args.model, args.prompts_sha, args.split)
    except ValueError as e:
        print(f"demo-qc evaluate: {e}", file=sys.stderr)
        return 2
    tables = ", ".join(result["tables"]) or "no tables yet"
    print(f"{args.out}/evaluation.md written (config {result['config_sha']}): {tables}")
    return 0
