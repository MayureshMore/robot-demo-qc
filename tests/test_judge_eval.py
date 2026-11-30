import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from demo_qc.evaluate import binary_metrics, cohen_kappa, evaluate, paired_difference
from demo_qc.judge import (
    SETUPS,
    AnthropicBackend,
    Frame,
    MockBackend,
    frame_times,
    judge_episode,
    load_prompts,
    parse_verdict,
    run_judge,
    tile,
    to_jpeg,
)
from demo_qc.labels import draw_sample, ground_truth


def _frames(n):
    return [Frame(i + 1, float(i), to_jpeg(np.zeros((32, 48, 3), np.uint8), 64)) for i in range(n)]


def test_frame_times_and_tile():
    assert frame_times(10.0, "last") == [10.0]
    assert frame_times(10.0, "key3") == [0.0, 5.0, 10.0]
    t = frame_times(7.0, "even8")
    assert len(t) == 8 and t[0] == 0.0 and t[-1] == 7.0
    out = tile([np.zeros((40, 60, 3), np.uint8), np.zeros((80, 80, 3), np.uint8)])
    assert out.shape[:2] == (40, 60 + 6 + 40)


def test_prompts_come_from_config():
    p = load_prompts()
    assert "{task}" in p["judge"] and "{advocate}" in p["panel_judge"]


@pytest.mark.parametrize("text, verdict", [
    ('{"verdict": "success", "confidence": 0.9, "reason": "ring on peg"}', "success"),
    ('Sure!\n```json\n{"verdict":"failure","confidence":0.7,"reason":"dropped"}\n```', "failure"),
    ("The robot failed to insert the tool.", "failure"),
    ("", None),
])
def test_parse_verdict(text, verdict):
    assert parse_verdict(text)["verdict"] == verdict


@pytest.mark.parametrize("setup", list(SETUPS))
def test_judge_episode_setups(setup):
    n = {"last": 1, "key3": 3, "even8": 8, "skeptic": 8}[setup]
    r = judge_episode(MockBackend(), setup, "stack the blocks", _frames(n), 7.0, episode_index=5)
    assert r.verdict in ("success", "failure") and r.n_calls == (3 if setup == "skeptic" else 1)
    assert r.n_images == n * r.n_calls
    json.loads(r.to_json())


class FakeMessages:
    def __init__(self, stop_reason="end_turn"):
        self.calls, self.stop_reason = [], stop_reason

    def create(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        content = [] if self.stop_reason == "refusal" else [
            SimpleNamespace(type="text", text='{"verdict":"failure","confidence":0.8,"reason":"x"}')]
        return SimpleNamespace(content=content, usage=usage, stop_reason=self.stop_reason, model="claude-opus-5-5")


def _anthropic(fake):
    b = AnthropicBackend.__new__(AnthropicBackend)
    b.client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    b.model, b.effort, b.max_tokens = "claude-opus-5-5", "medium", 16000
    return b


def test_anthropic_request_shape_and_cost():
    fake = FakeMessages()
    r = judge_episode(_anthropic(fake), "key3", "put the eye drops on the shelf", _frames(3), 9.0)
    call = fake.calls[0]
    assert call["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": call["output_config"]["format"]["schema"]}}
    assert call["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in call["betas"]
    blocks = call["messages"][0]["content"]
    assert [b["type"] for b in blocks].count("image") == 3 and "eye drops" in blocks[-1]["text"]
    assert r.verdict == "failure" and r.cost_usd == pytest.approx((1000 * 4 + 200 * 20) / 1e6)


def test_anthropic_refusal_is_recorded_not_guessed():
    r = judge_episode(_anthropic(FakeMessages("refusal")), "last", "task", _frames(1), 3.0)
    assert r.verdict is None and r.error == "refusal"


def test_paid_backend_requires_cap(tmp_path):
    b = _anthropic(FakeMessages())
    b.name = "anthropic"
    with pytest.raises(ValueError, match="spending cap"):
        run_judge(tmp_path / "s.yaml", ["last"], b, tmp_path / "r.jsonl", max_usd=None)


def test_binary_metrics_and_pairwise():
    t = np.array([1, 1, 1, 0, 0, 0, 0, 1], bool)
    p = np.array([1, 1, 0, 0, 0, 1, 0, 1], bool)
    m = binary_metrics(t, p)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
    assert m["failure_recall"] == pytest.approx(0.75) and m["balanced_accuracy"] == pytest.approx(0.75)
    d, lo, hi = paired_difference(t, p, p)
    assert d == 0 and lo == 0 and hi == 0
    assert cohen_kappa(pd.Series(list("sfsf")), pd.Series(list("sfsf"))) == pytest.approx(1.0)


def _meta():
    rows = []
    for task in ("a", "b"):
        for i in range(10):
            rows.append({"episode_index": len(rows), "task": task, "source": "human", "success_class": "successful"})
        for pol in ("policy:act", "policy:pi0"):
            for cls in ("failure", "failure", "successful", "suboptimal", "failure"):
                rows.append({"episode_index": len(rows), "task": task, "source": pol, "success_class": cls})
    return pd.DataFrame(rows)


def test_draw_sample_balanced_and_blind():
    s = draw_sample(_meta(), per_task_human=4, per_task_policy=4, tune_fraction=0.25, n_own=6, seed=0)
    assert len(s) == 16
    assert s.groupby(["task", "kind"]).size().tolist() == [4, 4, 4, 4]
    assert (s.groupby(["task", "kind"])["split"].apply(lambda x: (x == "tune").sum()) == 1).all()
    assert s["own_label"].sum() == 6 and (s[s["own_label"]]["split"] == "test").all()
    assert "success_class" not in s.columns  # the sample never carries labels
    s2 = draw_sample(_meta(), 4, 4, 0.25, 6, seed=0)
    assert s["episode_index"].tolist() == s2["episode_index"].tolist()  # seeded


def test_ground_truth_treatments():
    m = _meta()
    ids = m["episode_index"]
    a = ground_truth(m, ids, "suboptimal_as_success")
    b = ground_truth(m, ids, "suboptimal_excluded")
    assert len(a) == len(m) and len(b) == len(m) - (m["success_class"] == "suboptimal").sum()
    assert (a[m.set_index("episode_index")["success_class"] == "suboptimal"] == "success").all()


def test_evaluate_end_to_end(tmp_path):
    meta = _meta()
    sample = draw_sample(meta, 4, 4, 0.25, 6, seed=0)
    sy = tmp_path / "sample.yaml"
    sy.write_text(yaml.safe_dump({"definition": {"dataset": "local/test", "revision": "x", "seed": 0},
                                  "episodes": sample.drop(columns="kind").to_dict("records")}))
    out = tmp_path / "out"
    out.mkdir()
    meta.to_csv(out / "operator_labels.csv", index=False)  # cached ground truth, no network
    truth = meta.set_index("episode_index")["success_class"]
    test_ids = sample[sample["split"] == "test"]["episode_index"].tolist()
    runs = tmp_path / "runs.jsonl"
    with runs.open("w") as f:
        for setup, flip in (("last", 3), ("even8", 0)):
            for k, ep in enumerate(test_ids):
                v = "failure" if truth[ep] == "failure" else "success"
                if k < flip:
                    v = "success" if v == "failure" else "failure"
                f.write(json.dumps({"episode_index": ep, "setup": setup, "backend": "mock", "model": "m", "verdict": v,
                                    "confidence": 0.9, "reason": "", "error": None, "n_calls": 1, "n_images": 1,
                                    "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001, "latency_s": 1.0,
                                    "created_at": "x", "prompts_sha": "p"}) + "\n")
    scan = pd.DataFrame({"episode_index": meta["episode_index"], "dataset": "local/test",
                         "flags": np.where(meta["success_class"] == "failure", "regrasp", ""),
                         "regrasp_flag": meta["success_class"] == "failure", "tool_commit": "t"})
    scan.to_csv(tmp_path / "scan.csv", index=False)
    own = tmp_path / "own.csv"
    own_ids = sample[sample["own_label"]]["episode_index"].tolist()
    pd.DataFrame({"episode_index": own_ids,
                  "own_label": ["failure" if truth[i] == "failure" else "success" for i in own_ids],
                  "own_reason": "", "labeler": "t", "labeled_at": ""}).to_csv(own, index=False)
    res = evaluate(sy, runs, tmp_path / "scan.csv", own, out, split="test", log=lambda s: None)
    t = res["tables"]["suboptimal_as_success"].set_index("setup")
    assert t.loc["even8", "failure_recall"] == 1.0 and t.loc["even8", "failure_precision"] == 1.0
    assert t.loc["last", "tp"] + t.loc["last", "fn"] == t.loc["even8", "tp"]
    assert res["kappa"]["suboptimal_excluded"] == pytest.approx(1.0)
    text = (out / "evaluation.md").read_text()
    assert "config_sha" in text and "suboptimal episodes excluded" in text and "Pairwise" in text
    assert "no clear difference" in text or "higher" in text
    for name in ("judge_suboptimal_as_success.csv", "judge_suboptimal_excluded.csv", "layers_suboptimal_as_success.csv",
                 "judge_errors.csv", "MANIFEST.json"):
        assert (out / name).exists()
    assert "tool_commit" in pd.read_csv(out / "judge_suboptimal_as_success.csv").columns
