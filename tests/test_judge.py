"""The judge with no network and no API key: a mock backend, FakeVideo, and a stub Claude client."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from demo_qc import cli
from demo_qc.backends import Completion, MockBackend
from demo_qc.backends.claude import ClaudeBackend
from demo_qc.backends.openai_compat import OpenAICompatBackend
from demo_qc.judge import SETUPS, VERDICT_SCHEMA, count_tokens_run, parse_verdict, run_judge
from demo_qc.schema import read_runs
from demo_qc.testing import FakeVideo

PROMPTS = Path(__file__).resolve().parents[1] / "configs" / "judge_prompts.yaml"
CAMS = ["observation.images.front", "observation.images.top"]


@pytest.fixture
def setup(tmp_path):
    rows = [(3, "test"), (5, "test"), (9, "test"), (11, "tune")]
    episodes = [
        {"episode_index": i, "task": "Pick up the cube", "source": "policy:act", "split": s, "own_label": False}
        for i, s in rows
    ]
    sample = tmp_path / "sample.yaml"
    doc = {"definition": {"dataset": "fixture/demo", "revision": "fixture"}, "episodes": episodes}
    sample.write_text(yaml.safe_dump(doc, sort_keys=False))
    video = FakeVideo({3: 2.0, 5: 3.0, 9: 1.5, 11: 2.0}, fps=10.0, cameras=CAMS)
    meta = pd.DataFrame({"episode_index": [3, 5, 9, 11], "length": [21, 31, 16, 21]})
    return sample, (video, meta, 10.0, CAMS), tmp_path / "runs.jsonl"


def judge(setup, backend, setups=tuple(SETUPS), **kw):
    sample, source, out = setup
    return run_judge(sample, list(setups), backend, out, source=source, prompts_path=PROMPTS, **kw)


class Priced(MockBackend):
    """A mock that costs money, to exercise the spending cap."""

    paid = True

    def complete(self, system, parts, schema=None):
        c = super().complete(system, parts, schema)
        c.cost_usd = 0.10
        return c


def test_mock_end_to_end_writes_every_field(setup):
    assert judge(setup, MockBackend()) == {"judged": 3, "spent": 0.0, "stopped": False}
    runs = read_runs(setup[2])  # validates every I4 field
    assert len(runs) == 12 and set(runs["setup"]) == set(SETUPS) and (runs["split"] == "test").all()
    by = runs.groupby("setup")
    assert by["n_calls"].max().to_dict() == {"even8": 1, "key3": 1, "last": 1, "skeptic": 3}
    assert by["n_images"].max().to_dict() == {"even8": 8, "key3": 3, "last": 1, "skeptic": 24}
    assert runs["verdict"].isin(["success", "failure"]).all() and runs["prompts_sha"].nunique() == 1
    skeptic = runs[runs["setup"] == "skeptic"].iloc[0]
    assert set(skeptic["arguments"]) == {"advocate", "critic"}


def test_a_rerun_writes_nothing(setup):
    judge(setup, MockBackend())
    before = setup[2].read_text()
    assert judge(setup, MockBackend())["judged"] == 0
    assert setup[2].read_text() == before


def test_a_network_error_is_retried_but_a_refusal_is_final(setup):
    class Flaky(MockBackend):
        calls = 0

        def complete(self, system, parts, schema=None):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise ConnectionError("connection reset")
            return super().complete(system, parts, schema)

    judge(setup, Flaky(), setups=["last"], workers=1)
    assert read_runs(setup[2])["error"].str.startswith("ConnectionError").sum() == 1
    assert judge(setup, MockBackend(), setups=["last"])["judged"] == 1  # only the failed one
    last = read_runs(setup[2]).groupby("episode_index").tail(1)
    assert last["verdict"].notna().all() and len(last) == 3

    class Refuses(MockBackend):
        def complete(self, system, parts, schema=None):
            return Completion("", 10, 0, 0.0, 0.0, self.model, "refusal")

    out2 = setup[2].with_name("refusals.jsonl")
    run_judge(setup[0], ["last"], Refuses("refuser"), out2, source=setup[1], prompts_path=PROMPTS)
    assert set(read_runs(out2)["error"]) == {"refusal"}
    assert run_judge(setup[0], ["last"], Refuses("refuser"), out2, source=setup[1], prompts_path=PROMPTS)["judged"] == 0


def test_paid_backends_need_a_cap_and_a_price(setup):
    with pytest.raises(ValueError, match="spending cap"):
        judge(setup, Priced())
    with pytest.raises(ValueError, match="no price known"):
        ClaudeBackend("claude-some-new-model", client=object())
    assert ClaudeBackend("claude-some-new-model", price_in=1, price_out=2, client=object()).price == (1.0, 2.0)


def test_the_cap_stops_the_run_and_counts_earlier_spend(setup):
    result = judge(setup, Priced(), setups=["last"], max_usd=0.15, workers=1)
    assert result == {"judged": 1, "spent": 0.1, "stopped": True}
    result = judge(setup, Priced(), setups=["last"], max_usd=1.0, workers=1)
    assert result["judged"] == 2 and result["spent"] == pytest.approx(0.3)


def test_claude_request_follows_the_api_reference():
    reply = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        usage=SimpleNamespace(
            input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0, cache_read_input_tokens=None
        ),
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text='{"verdict": "failure"}')],
    )
    sent = {}
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: sent.update(kw) or reply))
    c = ClaudeBackend(client=client).complete(
        "system", [("text", "Frame 1"), ("image", b"\xff\xd8jpeg")], VERDICT_SCHEMA
    )
    assert sent["model"] == "claude-opus-5-5" and sent["system"] == "system"
    assert sent["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}}
    image = sent["messages"][0]["content"][1]
    assert (
        image["source"]["media_type"] == "image/jpeg" and base64.b64decode(image["source"]["data"]) == b"\xff\xd8jpeg"
    )
    assert "fallbacks" not in sent and "betas" not in sent
    assert c.text == '{"verdict": "failure"}' and c.cost_usd == pytest.approx((1000 * 4 + 200 * 20) / 1e6)

    reply.stop_reason = "refusal"
    c = ClaudeBackend(client=client).complete("system", [("text", "x")], None)
    assert (c.text, c.stop_reason) == ("", "refusal") and "format" not in sent["output_config"]


@pytest.mark.parametrize(
    "text, verdict, confidence",
    [
        ('{"verdict": "success", "confidence": 0.8, "reason": "ring on peg"}', "success", 0.8),
        ('Looking at frame 8: {"verdict": "failure", "confidence": "high", "reason": "dropped"} done', "failure", None),
        ("The robot failed to grasp the cube.", "failure", None),
        ("The arm succeeded.", "success", None),
        # Both classes named: not the first word found, but an unparseable reply (D12).
        ("I can't tell whether this is a success or a failure", None, None),
        ("Not a success: the cube fell, so failure", None, None),
        ("I cannot tell from these frames.", None, None),
        ("", None, None),
    ],
)
def test_parse_verdict(text, verdict, confidence):
    got = parse_verdict(text)
    assert (got["verdict"], got["confidence"]) == (verdict, confidence)


def test_cli_refuses_a_paid_run_without_a_cap(capsys):
    assert cli.main(["judge", "--backend", "claude"]) == 2
    assert "--max-usd" in capsys.readouterr().err


def test_records_are_one_json_object_per_line(setup):
    judge(setup, MockBackend(), setups=["key3"])
    lines = setup[2].read_text().splitlines()
    assert len(lines) == 3 and all(json.loads(line)["setup"] == "key3" for line in lines)


def test_a_new_prompt_version_is_judged_again(setup, tmp_path):
    sample, source, out = setup
    edited = tmp_path / "prompts_v2.yaml"
    edited.write_text(PROMPTS.read_text().replace("You review recordings", "You carefully review recordings"))
    assert judge(setup, MockBackend(), setups=["last"])["judged"] == 3
    again = run_judge(sample, ["last"], MockBackend(), out, source=source, prompts_path=edited)
    assert again["judged"] == 3  # same episodes, new prompts_sha
    assert run_judge(sample, ["last"], MockBackend(), out, source=source, prompts_path=edited)["judged"] == 0
    assert read_runs(out)["prompts_sha"].nunique() == 2


def test_count_only_counts_without_generating(setup, tmp_path):
    class NoGenerating(MockBackend):
        def complete(self, system, parts, schema=None):
            raise AssertionError("count-only must not generate")

    sample, source, _ = setup
    out = tmp_path / "input_tokens.csv"
    summary = count_tokens_run(
        sample, list(SETUPS), NoGenerating(), out, split="test", source=source, prompts_path=PROMPTS
    )
    rows = pd.read_csv(out)
    assert len(rows) == 12 and rows.groupby("setup")["n_calls"].max().to_dict()["skeptic"] == 3
    # the mock counts 100 per image + 50 per request: last 150, key3 350, even8 850, skeptic 3 x 850
    assert summary.set_index("setup")["mean"].to_dict() == {"last": 150, "key3": 350, "even8": 850, "skeptic": 2550}
    with pytest.raises(ValueError, match="cannot count tokens"):
        count_tokens_run(sample, ["last"], OpenAICompatBackend("qwen", client=object()), out, source=source)


def test_claude_counts_the_request_it_would_send():
    reply = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        content=[SimpleNamespace(type="text", text="{}")],
    )
    calls = {}
    messages = SimpleNamespace(
        create=lambda **kw: calls.setdefault("create", kw) and reply or reply,
        count_tokens=lambda **kw: calls.setdefault("count", kw) and SimpleNamespace(input_tokens=1234),
    )
    backend = ClaudeBackend(client=SimpleNamespace(messages=messages))
    parts = [("text", "Frame 1"), ("image", b"\xff\xd8jpeg"), ("text", "Did it work?")]
    assert backend.count_tokens("system", parts, VERDICT_SCHEMA) == 1234
    backend.complete("system", parts, VERDICT_SCHEMA)
    sent = {k: v for k, v in calls["create"].items() if k != "max_tokens"}
    assert calls["count"] == sent  # same model, system, messages and output_config
