"""Score judge setups against the operator labels, compare with the rule-based layer.

Conventions (docs/decisions.md):

* Failure is the positive class. A missed failure is the costly error, so the headline metric
  is recall on failures, then failure precision and balanced accuracy. Plain accuracy is in
  the CSV but never headlined: failures outnumber successes among policy rollouts.
* Every number gets a 95% bootstrap confidence interval. Two setups are only called different
  when the paired-bootstrap interval of their difference excludes zero.
* "Suboptimal" operator labels are reported both ways: counted as success, and excluded.
* An episode the judge could not answer (refusal, unparseable reply) counts as a predicted
  failure, i.e. it goes to a human, and the abstain count is reported.
* Every output file carries the tool commit and a hash of the config that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .judge import SETUPS
from .labels import TREATMENTS, ground_truth, read_own_labels, read_sample
from .provenance import config_hash, tool_commit

SETUP_LABELS = {
    "last": "Last frame only",
    "key3": "First, middle, last frame",
    "even8": "8 evenly spaced frames",
    "skeptic": "Skeptic panel (8 frames, 3 calls)",
}
N_BOOT = 2000


# ---------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------


def binary_metrics(true_fail: np.ndarray, pred_fail: np.ndarray) -> dict:
    t, p = np.asarray(true_fail, bool), np.asarray(pred_fail, bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    n = tp + fp + fn + tn
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    bal = float(np.nanmean([rec, spec])) if np.isfinite(rec) or np.isfinite(spec) else float("nan")
    return {"n": n, "failure_recall": rec, "failure_precision": prec, "success_recall": spec,
            "balanced_accuracy": bal, "accuracy": (tp + tn) / n if n else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def bootstrap(true_fail, pred_fail, keys=("failure_recall", "failure_precision", "balanced_accuracy"),
              n_boot: int = N_BOOT, seed: int = 0) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    t, p = np.asarray(true_fail, bool), np.asarray(pred_fail, bool)
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        m = binary_metrics(t[i], p[i])
        for k in keys:
            if np.isfinite(m[k]):
                vals[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)
            for k, v in vals.items()}


def paired_difference(true_fail, pred_a, pred_b, key: str = "failure_recall", n_boot: int = N_BOOT,
                      seed: int = 0) -> tuple[float, float, float]:
    """(difference a - b, CI low, CI high) on the same episodes, resampled together."""
    rng = np.random.default_rng(seed)
    t, a, b = (np.asarray(x, bool) for x in (true_fail, pred_a, pred_b))
    diff = binary_metrics(t, a)[key] - binary_metrics(t, b)[key]
    ds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        d = binary_metrics(t[i], a[i])[key] - binary_metrics(t[i], b[i])[key]
        if np.isfinite(d):
            ds.append(d)
    lo, hi = (np.percentile(ds, 2.5), np.percentile(ds, 97.5)) if ds else (np.nan, np.nan)
    return float(diff), float(lo), float(hi)


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    a, b = a.astype(str).reset_index(drop=True), b.astype(str).reset_index(drop=True)
    po = float((a == b).mean())
    cats = sorted(set(a) | set(b))
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_ci(a: pd.Series, b: pd.Series, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        k = cohen_kappa(a.iloc[i], b.iloc[i])
        if np.isfinite(k):
            ks.append(k)
    return (float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))) if ks else (np.nan, np.nan)


# ---------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------


def load_runs(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["episode_index"] = df["episode_index"].astype(int)
    df["answered"] = df["verdict"].notna()
    # Latest answered result per (model, setup, episode); else the latest error.
    return df.sort_values(["answered", "created_at"]).groupby(["model", "setup", "episode_index"], as_index=False).last()


def operator_labels(definition: dict, ids, cache: Path) -> pd.DataFrame:
    """episode_index, success_class, policy_type for the sample; cached so evaluation runs offline."""
    if cache.exists():
        df = pd.read_csv(cache, keep_default_na=False, comment="#")
        if set(ids) <= set(df["episode_index"].astype(int)):
            return df
    from .labels import load_episode_meta

    meta = load_episode_meta(definition["dataset"], definition.get("revision"))
    df = meta[meta["episode_index"].isin(ids)][["episode_index", "task", "source", "success_class"]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w") as f:
        f.write(f"# operator labels from {definition['dataset']}@{definition.get('revision')}; tool_commit {tool_commit()}\n")
        df.to_csv(f, index=False)
    return df


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------


def fmt_ci(v: float, ci: tuple[float, float], pct: bool = True) -> str:
    if not np.isfinite(v):
        return "–"
    f = (lambda x: f"{x:.0%}") if pct else (lambda x: f"{x:.2f}")
    return f"{f(v)} [{f(ci[0])}, {f(ci[1])}]"


def setup_table(runs: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    rows, preds = [], {}
    order = {s: i for i, s in enumerate(SETUPS)}
    for (model, setup), g in sorted(runs.groupby(["model", "setup"]), key=lambda kv: (kv[0][0], order.get(kv[0][1], 99))):
        g = g[g["episode_index"].isin(y.index)].set_index("episode_index")
        if g.empty:
            continue
        t = (y.loc[g.index] == "failure").to_numpy()
        p = (g["verdict"].fillna("failure") == "failure").to_numpy()
        m = binary_metrics(t, p)
        ci = bootstrap(t, p)
        rows.append({
            "model": model, "setup": setup, "setup_label": SETUP_LABELS.get(setup, setup), **m,
            **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()},
            "abstained": int(g["verdict"].isna().sum()),
            "calls_per_episode": float(g["n_calls"].mean()),
            "images_per_episode": float(g["n_images"].mean()),
            "tokens_per_episode": float((g["input_tokens"] + g["output_tokens"]).mean()),
            "cost_per_episode_usd": float(g["cost_usd"].mean()),
            "seconds_per_episode": float(g["latency_s"].mean()),
        })
        preds[(model, setup)] = pd.Series(p, index=g.index)
    return pd.DataFrame(rows), preds


def table_markdown(table: pd.DataFrame) -> str:
    lines = ["| Setup | Model | n | Failure recall [95% CI] | Failure precision [95% CI] | Balanced accuracy [95% CI] | "
             "Confusion (TP/FN/FP/TN) | Abstained | Cost/ep | Time/ep |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(
            f"| {r.setup_label} | `{r.model}` | {r.n} | {fmt_ci(r.failure_recall, (r.failure_recall_lo, r.failure_recall_hi))} | "
            f"{fmt_ci(r.failure_precision, (r.failure_precision_lo, r.failure_precision_hi))} | "
            f"{fmt_ci(r.balanced_accuracy, (r.balanced_accuracy_lo, r.balanced_accuracy_hi))} | "
            f"{r.tp}/{r.fn}/{r.fp}/{r.tn} | {r.abstained} | ${r.cost_per_episode_usd:.4f} | {r.seconds_per_episode:.1f} s |")
    return "\n".join(lines)


def pairwise_markdown(preds: dict, y: pd.Series) -> str:
    keys = list(preds)
    lines = ["| A | B | Recall A − B [95% CI] | Verdict |", "|---|---|---|---|"]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            idx = preds[a].index.intersection(preds[b].index)
            t = (y.loc[idx] == "failure").to_numpy()
            d, lo, hi = paired_difference(t, preds[a].loc[idx].to_numpy(), preds[b].loc[idx].to_numpy())
            verdict = "no clear difference" if (lo <= 0 <= hi) or not np.isfinite(lo) else ("A higher" if lo > 0 else "B higher")
            lines.append(f"| {SETUP_LABELS.get(a[1], a[1])} | {SETUP_LABELS.get(b[1], b[1])} | "
                         f"{d:+.0%} [{lo:+.0%}, {hi:+.0%}] | {verdict} |")
    return "\n".join(lines)


def layers(preds: dict, y: pd.Series, scan: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    s = scan.set_index("episode_index")
    rule = s["n_flags"] > 0
    idx = y.index.intersection(s.index)
    t = (y.loc[idx] == "failure").to_numpy()
    r = rule.loc[idx].to_numpy()
    rows = [{"layer": "Rule checks (any flag)", **binary_metrics(t, r), **_ci_cols(bootstrap(t, r))}]
    md = ["| Layer | n | Failure recall [95% CI] | Failure precision [95% CI] | Judge misses caught by rules | Rule misses caught by judge |",
          "|---|---|---|---|---|---|",
          f"| Rule checks (any flag) | {len(idx)} | {fmt_ci(rows[0]['failure_recall'], (rows[0]['failure_recall_lo'], rows[0]['failure_recall_hi']))} | "
          f"{fmt_ci(rows[0]['failure_precision'], (rows[0]['failure_precision_lo'], rows[0]['failure_precision_hi']))} | | |"]
    for (model, setup), pf in preds.items():
        ii = pf.index.intersection(s.index).intersection(y.index)
        tt = (y.loc[ii] == "failure").to_numpy()
        v = pf.loc[ii].to_numpy()
        rr = rule.loc[ii].to_numpy()
        vm, rm = tt & ~v, tt & ~rr
        comb = v | rr
        row_j = {"layer": f"Judge: {SETUP_LABELS.get(setup, setup)} [{model}]", **binary_metrics(tt, v), **_ci_cols(bootstrap(tt, v)),
                 "judge_missed": int(vm.sum()), "rules_caught_of_judge_missed": int((vm & rr).sum()),
                 "rules_missed": int(rm.sum()), "judge_caught_of_rules_missed": int((rm & v).sum())}
        row_c = {"layer": f"Judge OR rules: {setup} [{model}]", **binary_metrics(tt, comb), **_ci_cols(bootstrap(tt, comb))}
        rows += [row_j, row_c]
        pct = lambda a, b: f"{a}/{b} ({a / b:.0%})" if b else "0/0"
        md.append(f"| {row_j['layer']} | {len(ii)} | {fmt_ci(row_j['failure_recall'], (row_j['failure_recall_lo'], row_j['failure_recall_hi']))} | "
                  f"{fmt_ci(row_j['failure_precision'], (row_j['failure_precision_lo'], row_j['failure_precision_hi']))} | "
                  f"{pct(row_j['rules_caught_of_judge_missed'], row_j['judge_missed'])} | {pct(row_j['judge_caught_of_rules_missed'], row_j['rules_missed'])} |")
        md.append(f"| {row_c['layer']} | {len(ii)} | {fmt_ci(row_c['failure_recall'], (row_c['failure_recall_lo'], row_c['failure_recall_hi']))} | "
                  f"{fmt_ci(row_c['failure_precision'], (row_c['failure_precision_lo'], row_c['failure_precision_hi']))} | | |")
    return pd.DataFrame(rows), "\n".join(md)


def per_check_markdown(scan: pd.DataFrame, y: pd.Series) -> str:
    s = scan.set_index("episode_index").reindex(y.index)
    names = [c[:-5] for c in scan.columns if c.endswith("_flag")]
    t = (y == "failure").to_numpy()
    lines = ["| Check | Failure recall [95% CI] | Failure precision [95% CI] | Fires on successes |", "|---|---|---|---|"]
    for n in names:
        f = s[f"{n}_flag"].fillna(False).astype(bool).to_numpy()
        m, ci = binary_metrics(t, f), bootstrap(t, f, keys=("failure_recall", "failure_precision"))
        fires_succ = f[~t].mean() if (~t).any() else np.nan
        lines.append(f"| {n} | {fmt_ci(m['failure_recall'], ci['failure_recall'])} | "
                     f"{fmt_ci(m['failure_precision'], ci['failure_precision'])} | {fires_succ:.0%} |")
    return "\n".join(lines)


def _ci_cols(ci: dict) -> dict:
    return {**{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()}}


def plot_setups(table: pd.DataFrame, path: Path, title: str, stamp: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if table.empty:
        return
    x = np.arange(len(table))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    for k, (col, name, color) in enumerate([("failure_recall", "Failure recall", "#2a78d6"),
                                            ("failure_precision", "Failure precision", "#eb6834")]):
        vals = table[col].to_numpy(float)
        err = np.vstack([vals - table[f"{col}_lo"].to_numpy(float), table[f"{col}_hi"].to_numpy(float) - vals])
        ax.bar(x + (k - 0.5) * w, vals, w * 0.92, label=name, color=color, yerr=err, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#52514e"})
        for xi, v in zip(x + (k - 0.5) * w, vals):
            if np.isfinite(v):
                ax.text(xi, 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color="white")
    ax.set_xticks(x, [r.setup_label.replace(" (", "\n(") for r in table.itertuples()], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color="#ebe9e4", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5)
    fig.text(0.99, 0.01, stamp, ha="right", va="bottom", fontsize=6.5, color="#77756f")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------------------


def evaluate(sample_yaml: str | Path, runs_jsonl: str | Path | None, scan_csv: str | Path | None,
             own_labels_csv: str | Path | None, out_dir: str | Path, split: str = "test",
             log: Callable[[str], None] = print) -> dict:
    from .checks import read_scan

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample, definition = read_sample(sample_yaml, split)
    ids = sample["episode_index"].astype(int).tolist()
    ops = operator_labels(definition, read_sample(sample_yaml)[0]["episode_index"].astype(int).tolist(),
                          out / "operator_labels.csv")
    config = {"sample": definition, "split": split, "sample_sha": config_hash(sample.to_dict("records"))}
    runs = load_runs(runs_jsonl) if runs_jsonl and Path(runs_jsonl).exists() else pd.DataFrame()
    if not runs.empty:
        config["prompts_sha"] = sorted(set(runs.get("prompts_sha", pd.Series(dtype=str)).dropna()))
        config["models"] = sorted(runs["model"].unique())
    scan = read_scan(scan_csv) if scan_csv and Path(scan_csv).exists() else None
    if scan is not None:
        config["scan"] = {"path": str(scan_csv), "tool_commit": sorted(scan["tool_commit"].astype(str).unique())}
    csha = config_hash(config)
    commit = tool_commit()
    header = [f"_Generated by `demo-qc evaluate` · tool_commit `{commit}` · config_sha `{csha}` · split `{split}` "
              f"({len(ids)} episodes)_", ""]
    (out / "MANIFEST.json").write_text(json.dumps({"tool_commit": commit, "config_sha": csha, "config": config}, indent=2, default=str))
    result: dict = {"config_sha": csha}

    meta = ops.copy()
    meta["episode_index"] = meta["episode_index"].astype(int)
    report = header + [f"# Evaluation on {definition['dataset']}", ""]
    report.append(f"Operator labels on this split: " + ", ".join(
        f"{k} {v}" for k, v in meta[meta["episode_index"].isin(ids)]["success_class"].value_counts().items()) + ".")
    for treatment, desc in TREATMENTS.items():
        y = ground_truth(meta, ids, treatment)
        report += ["", f"## Ground truth: {desc}", "", f"{len(y)} episodes, {int((y == 'failure').sum())} failures.", ""]
        if not runs.empty:
            table, preds = setup_table(runs, y)
            table.insert(0, "treatment", treatment)
            table["tool_commit"], table["config_sha"] = commit, csha
            table.to_csv(out / f"judge_{treatment}.csv", index=False)
            report += ["### Judge setups", "", table_markdown(table), "", "### Pairwise (paired bootstrap on the same episodes)",
                       "", pairwise_markdown(preds, y), ""]
            plot_setups(table, out / f"judge_{treatment}.png", f"Judge setups vs. operator labels ({desc})",
                        f"tool_commit {commit} · config {csha}")
            result.setdefault("tables", {})[treatment] = table
            if treatment == "suboptimal_as_success":
                wrong = runs[runs["episode_index"].isin(y.index)].copy()
                wrong["truth"] = wrong["episode_index"].map(y)
                wrong["pred"] = wrong["verdict"].fillna("failure")
                wrong = wrong[wrong["pred"] != wrong["truth"]].merge(meta, on="episode_index", how="left")
                wrong["tool_commit"], wrong["config_sha"] = commit, csha
                wrong[["model", "setup", "episode_index", "task", "source", "success_class", "truth", "pred", "confidence",
                       "reason", "error", "tool_commit", "config_sha"]].sort_values(["setup", "episode_index"]).to_csv(
                    out / "judge_errors.csv", index=False)
        else:
            preds = {}
            report += ["_No judge runs yet._", ""]
        if scan is not None:
            lt, md = layers(preds, y, scan)
            lt["tool_commit"], lt["config_sha"] = commit, csha
            lt.to_csv(out / f"layers_{treatment}.csv", index=False)
            report += ["### Rule checks and judge", "", md, "", "### Each rule check as a failure detector", "",
                       per_check_markdown(scan, y), ""]

    if own_labels_csv and Path(own_labels_csv).exists():
        own = read_own_labels(own_labels_csv)
        own = own[own["own_label"].isin(["success", "failure"])]
        report += ["## Own labels vs. operator labels", ""]
        if len(own):
            merged = own.merge(meta, on="episode_index", how="left")
            for treatment, desc in TREATMENTS.items():
                y = ground_truth(meta, merged["episode_index"], treatment)
                m = merged.set_index("episode_index").loc[y.index]
                k = cohen_kappa(m["own_label"], y)
                lo, hi = kappa_ci(m["own_label"], y)
                agree = float((m["own_label"] == y).mean())
                report.append(f"- {desc}: {len(y)} episodes, agreement {agree:.0%}, Cohen's kappa {k:.2f} [{lo:.2f}, {hi:.2f}]")
                result.setdefault("kappa", {})[treatment] = k
            dis = merged[merged["own_label"] != merged["success_class"].map(
                {"successful": "success", "suboptimal": "success", "failure": "failure"})]
            report += ["", "Disagreements:", ""] + [
                f"- episode {r.episode_index} ({r.source}): own = {r.own_label}, operator = {r.success_class}. {r.own_reason}"
                for r in dis.itertuples()]
        else:
            report.append("_No own labels yet (labels/own_50.csv is empty)._")
    text = "\n".join(report) + "\n"
    (out / "evaluation.md").write_text(text)
    log(text)
    return result
