import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("judge_tune_scores", ROOT / "scripts" / "judge_tune_scores.py")
jts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jts)

SETUPS = ("last", "key3", "even8", "skeptic")
# Two failures, three successes and one suboptimal (counted as success by the rule).
LABELS = pd.Series({1: "failure", 2: "failure", 3: "successful", 4: "successful", 5: "successful", 6: "suboptimal"})


def record(ep, setup, sha, verdict, *, split="tune", error=None, created="2026-11-30T10:00:00Z"):
    return {
        "dataset": "fixture/demo", "revision": "fixture", "episode_index": ep, "setup": setup, "backend": "openai",
        "model": "qwen2.5vl:7b", "verdict": verdict, "confidence": 0.9, "reason": "", "n_calls": 1, "n_images": 1,
        "input_tokens": 1000, "output_tokens": 40, "cost_usd": 0.0, "latency_s": 2.0, "error": error,
        "split": split, "prompts_sha": sha, "tool_commit": "fixture", "created_at": created,
    }  # fmt: skip


def version(sha, failures, created, setups=SETUPS):
    """Every setup judges episodes 1-6; the episodes in `failures` get a failure verdict."""
    return [
        record(ep, s, sha, "failure" if ep in failures else "success", created=created)
        for s in setups
        for ep in LABELS.index
    ]


def run(*versions_):
    runs = pd.DataFrame([r for v in versions_ for r in v])
    scores = jts.tune_scores(runs, LABELS, list(LABELS.index))
    return scores, jts.versions(scores, runs).set_index("prompts_sha")


def test_scores_last_record_and_non_answers_on_tune_only():
    v1 = version("v1", {1}, "2026-11-30T10:00:00Z")
    v1[0] = record(1, "last", "v1", None, error="ConnectionError: reset", created="2026-11-30T09:00:00Z")
    v1.append(record(1, "last", "v1", None, error="unparseable reply", created="2026-11-30T11:00:00Z"))
    v1.append(record(1, "last", "v1", "success", split="test"))  # test records are never read
    scores, summary = run(v1)
    last = scores[(scores["setup"] == "last") & (scores["treatment"] == "suboptimal_as_success")].iloc[0]
    # The retry's unparseable reply is the last record: no verdict, scored as failure (D6).
    assert (last["answered"], last["non_answers"], last["tp"], last["fn"], last["fp"]) == (6, 1, 1, 1, 0)
    excluded = scores[(scores["setup"] == "last") & (scores["treatment"] == "suboptimal_excluded")].iloc[0]
    assert excluded["n"] == 5
    assert summary.loc["v1", "complete"] and summary.loc["v1", "kept"]


def test_revision_kept_only_if_mean_balanced_accuracy_rises():
    _, summary = run(version("v1", {1, 2}, "2026-11-30T10:00:00Z"), version("v2", {1, 2, 3}, "2026-11-30T12:00:00Z"))
    assert summary.loc["v1", "mean_balanced_accuracy"] == 1.0
    assert summary.loc["v2", "mean_balanced_accuracy"] == pytest.approx(7 / 8)
    assert summary["kept"].to_dict() == {"v1": True, "v2": False}


def test_tie_on_balanced_accuracy_goes_to_higher_failure_recall_then_earlier():
    # v1 catches 1 of 2 failures with no false alarm, v2 catches both with 2 of 4: both 0.75.
    v1, v2 = version("v1", {1}, "2026-11-30T10:00:00Z"), version("v2", {1, 2, 3, 4}, "2026-11-30T12:00:00Z")
    _, summary = run(v1, v2)
    assert summary["mean_balanced_accuracy"].tolist() == pytest.approx([0.75, 0.75])
    assert summary["kept"].to_dict() == {"v1": False, "v2": True}
    _, summary = run(v1, version("v3", {2}, "2026-11-30T12:00:00Z"))  # exact tie: the earlier stays
    assert summary["kept"].to_dict() == {"v1": True, "v3": False}


def test_incomplete_version_is_not_eligible():
    partial = version("v2", {1, 2}, "2026-11-30T12:00:00Z", setups=("last", "key3"))
    _, summary = run(version("v1", {1}, "2026-11-30T10:00:00Z"), partial)
    assert not summary.loc["v2", "complete"]
    assert summary["kept"].to_dict() == {"v1": True, "v2": False}


def test_main_writes_stamped_markdown_and_csv(tmp_path, monkeypatch):
    sample = tmp_path / "sample.yaml"
    episodes = [
        {"episode_index": int(ep), "task": "t", "source": "human", "split": "tune", "own_label": False}
        for ep in LABELS.index
    ] + [{"episode_index": 9, "task": "t", "source": "human", "split": "test", "own_label": False}]
    definition = {"dataset": "fixture/demo", "revision": "fixture", "seed": 0}
    sample.write_text(yaml.safe_dump({"definition": definition, "episodes": episodes}, sort_keys=False))
    runs = tmp_path / "runs.jsonl"
    records = version("v1", {1}, "2026-11-30T10:00:00Z") + version("v2", {1, 2}, "2026-11-30T12:00:00Z")
    runs.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(jts, "operator_labels", lambda dataset, revision: LABELS)
    out = tmp_path / "tune_prompts"
    assert jts.main(["--sample", str(sample), "--runs", str(runs), "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert md.startswith("_Generated by `scripts/judge_tune_scores.py`") and "`fixture/demo@fixture`" in md
    assert "6 tune episodes" in md and "| `v2` |" in md and "**kept**" in md
    csv = pd.read_csv(out.with_suffix(".csv"))
    assert len(csv) == 16 and set(csv.loc[csv["kept"], "prompts_sha"]) == {"v2"}
