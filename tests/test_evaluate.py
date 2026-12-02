"""The evaluation report on a hand-built case where every number can be checked by hand.

Test split: episodes 3, 5, 9, 12 with operator labels successful, failure, suboptimal, failure.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from demo_qc.evaluate import evaluate, final_runs
from demo_qc.metrics import cohen_kappa
from demo_qc.schema import JUDGE_RUN_FIELDS, read_runs

OPERATOR = pd.Series({3: "successful", 5: "failure", 9: "suboptimal", 12: "failure"})
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def record(ep, setup, verdict, prompts_sha="p1", error=None):
    rec = dict.fromkeys(JUDGE_RUN_FIELDS, 0)
    rec |= {"dataset": "fixture/demo", "revision": "fixture", "episode_index": ep, "setup": setup, "backend": "mock"}
    rec |= {"model": "m", "verdict": verdict, "confidence": None, "reason": "", "error": error, "split": "test"}
    rec |= {"prompts_sha": prompts_sha, "tool_commit": "fixture", "created_at": "2026-11-30T00:00:00Z"}
    rec |= {"cost_usd": 0.0, "latency_s": 1.0}
    return rec


@pytest.fixture
def inputs(tmp_path):
    episodes = [
        {"episode_index": i, "task": "t", "source": "policy:act", "split": "test", "own_label": False}
        for i in (3, 5, 9, 12)
    ]
    episodes.append({"episode_index": 11, "task": "t", "source": "human", "split": "tune", "own_label": False})
    sample = tmp_path / "sample.yaml"
    sample.write_text(
        yaml.safe_dump(
            {"definition": {"dataset": "fixture/demo", "revision": "fixture", "seed": 0}, "episodes": episodes},
            sort_keys=False,
        )
    )
    recs = [
        record(3, "last", "failure", prompts_sha="p0"),  # older prompt version: ignored
        record(3, "last", "success"), record(5, "last", "failure"),
        record(9, "last", "success"), record(12, "last", "success"),
        record(3, "even8", "success"), record(5, "even8", "failure"), record(9, "even8", "failure"),
        record(12, "even8", "success"), record(12, "even8", "failure"),  # rerun: the last record wins
        record(3, "key3", None, error="ConnectionError: reset"),  # not an answer: episode 3 missing for key3
        record(5, "key3", None, error="refusal"),  # an answer, scored as failure
    ]  # fmt: skip
    runs = tmp_path / "runs.jsonl"
    runs.write_text("".join(json.dumps(r) + "\n" for r in recs))
    scan = pd.read_csv(Path(__file__).parent / "fixtures" / "scan.csv", dtype=str, keep_default_na=False)
    rows = []
    for ep, flags in ((3, ""), (5, "length"), (9, "idle"), (12, "jerk;length")):
        row = scan.iloc[0].copy()
        row["episode_index"], row["flags"], row["source"] = str(ep), flags, "policy:act"
        rows.append(row)
    scan_path = tmp_path / "scan.csv"
    pd.DataFrame(rows).to_csv(scan_path, index=False)
    labels = {}
    for who, own in (
        ("MM", ["successful", "failure", "suboptimal", "successful"]),
        ("ZP", ["successful", "failure", "successful", "failure"]),
    ):
        path = tmp_path / f"own_50_{who.lower()}.csv"
        pd.DataFrame(
            {"episode_index": [3, 5, 9, 12], "own_label": own, "own_reason": "", "labeler": who, "labeled_at": ""}
        ).to_csv(path, index=False)
        labels[who] = path
    labels["SP"] = tmp_path / "own_50_sp.csv"  # not there yet
    return sample, runs, scan_path, labels, tmp_path / "eval"


def run(inputs, **kw):
    sample, runs, scan, labels, out = inputs
    return evaluate(sample, runs, scan, labels, out, model="m", prompts_sha="p1", operator=OPERATOR, **kw)


def test_last_record_wins_and_network_errors_are_not_answers(inputs):
    final = final_runs(read_runs(inputs[1]), "m", "p1")
    # 11 records for p1 cover 10 (episode, setup) keys: last 4, even8 4 (12 twice), key3 2.
    # The ConnectionError key drops out.
    assert len(final) == 9
    assert final.set_index(["episode_index", "setup"]).loc[(12, "even8"), "verdict"] == "failure"
    assert (3, "key3") not in set(zip(final["episode_index"], final["setup"], strict=True))


def test_judge_tables_by_hand(inputs):
    t = run(inputs)["tables"]
    a = t["judge_suboptimal_as_success"].set_index("setup")
    # failures are 5 and 12. last: catches 5, misses 12. even8: catches both, calls 9 a failure too.
    assert (a.loc["last", "tp"], a.loc["last", "fn"], a.loc["last", "fp"], a.loc["last", "tn"]) == (1, 1, 0, 2)
    assert a.loc["last", "failure_recall"] == 0.5 and a.loc["last", "failure_precision"] == 1.0
    assert (a.loc["even8", "tp"], a.loc["even8", "fp"]) == (2, 1) and a.loc[
        "even8", "failure_precision"
    ] == pytest.approx(2 / 3)
    assert (a.loc["key3", "episodes"], a.loc["key3", "non_answers"], a.loc["key3", "tp"]) == (1, 1, 1)
    b = t["judge_suboptimal_excluded"].set_index("setup")
    assert b.loc["even8", "episodes"] == 3 and b.loc["even8", "failure_precision"] == 1.0  # episode 9 dropped
    pw = t["pairwise_suboptimal_as_success"].set_index(["a", "b"])
    assert pw.loc[("last", "even8"), "difference"] == pytest.approx(-0.5) and pw.loc[("last", "even8"), "episodes"] == 4


def test_rules_and_judge_by_hand(inputs):
    layers = run(inputs)["tables"]["layers_suboptimal_as_success"].set_index("layer")
    # flags: 3 none, 5 length, 9 idle, 12 jerk+length
    assert (layers.loc["Rules: any rule flag", "tp"], layers.loc["Rules: any rule flag", "fp"]) == (2, 1)
    assert layers.loc["Rules: any flag except length", "tp"] == 1  # only 12 keeps a non-length flag
    last = layers.loc["Judge: last"]
    assert (last["judge_missed"], last["of_those_caught_by_rules"], last["rules_missed"]) == (1, 1, 0)
    assert layers.loc["Judge OR rules: last", "failure_recall"] == 1.0
    # Without length (D1): only 12 keeps a rule flag, so the rules miss 5, which the judge catches.
    no_len = ("of_those_caught_by_rules_no_length", "rules_missed_no_length", "of_those_caught_by_judge_no_length")
    assert tuple(last[c] for c in no_len) == (1, 1, 1)
    assert layers.loc["Judge OR rules except length: last", "failure_recall"] == 1.0
    md = run(inputs)["markdown"]
    assert "rules caught 1 of the 1 failures the judge missed (1 without the length check)" in md
    assert "(1 of 1 without the length check)" in md


def test_label_agreement_by_hand(inputs):
    at = run(inputs)["tables"]["agreement"].set_index(["rater_a", "rater_b"])
    assert list(at.index) == [("MM", "ZP"), ("MM", "operators"), ("ZP", "operators")]  # SP has no file yet
    assert at.loc[("MM", "operators"), "agreement"] == 0.75  # MM differs on 12
    mm = ["successful", "failure", "suboptimal", "successful"]
    assert at.loc[("MM", "operators"), "kappa"] == pytest.approx(cohen_kappa(mm, OPERATOR.loc[[3, 5, 9, 12]]))


def test_files_are_stamped_and_missing_inputs_say_so(inputs, tmp_path):
    result = run(inputs)
    out = inputs[4]
    md = (out / "evaluation.md").read_text(encoding="utf-8")
    assert md.startswith("_Generated by `demo-qc evaluate`") and "`fixture/demo@fixture`" in md
    assert "Different?" in md and "Failure recall [95% CI]" in md
    for name in ("judge_suboptimal_as_success", "layers_suboptimal_excluded", "agreement"):
        df = pd.read_csv(out / f"{name}.csv")
        assert (df["config_sha"] == result["config_sha"]).all() and df["tool_commit"].notna().all()
    sample = inputs[0]
    empty = evaluate(sample, None, None, {}, tmp_path / "empty", operator=OPERATOR)
    assert empty["tables"] == {}
    assert empty["markdown"].count("_Not available yet") == 5  # judge and rules for both treatments, labels


def test_update_readme_fills_markers_and_keeps_the_rest(inputs, tmp_path):
    run(inputs)
    spec = importlib.util.spec_from_file_location("update_readme", SCRIPTS / "update_readme.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    (inputs[4]).rename(root / "results" / "eval")
    readme = root / "README.md"
    readme.write_text(
        "# Title\n\nIntro stays.\n\n<!-- results:eval_judge -->\nold\n<!-- /results:eval_judge -->\n\n"
        "<!-- results:eval_own_labels -->\nold\n<!-- /results:eval_own_labels -->\n\nOutro stays.\n",
        encoding="utf-8",
    )
    assert mod.update(readme, root) == 2
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\nIntro stays.") and text.endswith("Outro stays.\n") and "\nold\n" not in text
    judge = text.split("<!-- results:eval_judge -->")[1].split("<!-- /results:eval_judge -->")[0]
    assert "| Setup |" in judge and "| A | B |" in judge
    assert "Rule checks" not in judge and "suboptimal episodes excluded" not in judge  # stops at the next heading
    assert judge.strip().splitlines()[-1].startswith("_Generated by")
