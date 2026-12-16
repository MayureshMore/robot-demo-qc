import numpy as np
import pandas as pd
import pytest
import yaml

from demo_qc import cli, labels
from demo_qc.labels import SampleChanged, build_sample_file, draw_sample, episode_table, read_sample

POLICIES = ["act", "diffusion", "smolvla", "pi0", "pi0.5", "grootn1.7", "molmoact2"]
DEFINITION = {
    "dataset": "fixture/demo",
    "revision": "fixture",
    "seed": 0,
    "per_task": {"human": 12, "policy": 12},
    "tune_fraction": 0.25,
    "own_labels": 50,
}


def fake_meta(seed: int = 1) -> pd.DataFrame:
    """8 tasks, each with 20 teleop episodes and 6 rollouts from each of 7 policies; random outcomes."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(8):
        for policy in ["teleoperated"] * 20 + [p for p in POLICIES for _ in range(6)]:
            outcome = "successful" if policy == "teleoperated" else rng.choice(["successful", "failure", "suboptimal"])
            rows.append(
                {"episode_index": len(rows), "tasks": [f"task {t}"], "policy_type": policy, "success_class": outcome}
            )
    return pd.DataFrame(rows)


def draw(meta: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    return draw_sample(episode_table(meta), 12, 12, 0.25, 50, seed)


def test_balanced_over_tasks_and_human_vs_policy():
    s = draw(fake_meta())
    assert len(s) == 192 and s["episode_index"].is_unique
    per_task = s.assign(human=s["source"] == "human").groupby("task")["human"].agg(["sum", "size"])
    assert (per_task["sum"] == 12).all() and (per_task["size"] == 24).all()
    for _, g in s[s["source"] != "human"].groupby("task"):
        counts = g["source"].value_counts()
        assert len(counts) == 7 and counts.max() - counts.min() <= 1  # policies rotate


def test_row_order_does_not_matter():
    meta = fake_meta()
    pd.testing.assert_frame_equal(draw(meta), draw(meta.sample(frac=1, random_state=3)))


def test_the_operator_label_is_never_read():
    meta = fake_meta()
    shuffled = meta.assign(success_class=meta["success_class"].sample(frac=1, random_state=5).to_numpy())
    pd.testing.assert_frame_equal(draw(meta), draw(shuffled))
    pd.testing.assert_frame_equal(draw(meta), draw(meta.drop(columns=["success_class"])))


def test_tune_split_is_stratified_and_own_labels_come_from_test():
    s = draw(fake_meta())
    s["kind"] = np.where(s["source"] == "human", "human", "policy")
    assert (s.groupby(["task", "kind"])["split"].apply(lambda x: (x == "tune").sum()) == 3).all()
    own = s[s["own_label"]]
    assert len(own) == 50 and (own["split"] == "test").all()
    assert own.groupby(["task", "kind"]).size().min() >= 3 and own.groupby(["task", "kind"]).ngroups == 16


def test_seed_changes_the_draw_and_small_tasks_give_what_they_have():
    meta = fake_meta()
    assert not draw(meta, seed=0).equals(draw(meta, seed=1))
    small = meta[(meta["tasks"].map(lambda t: t[0]) == "task 0")].head(23)  # 20 teleop + 3 act
    s = draw(small)
    assert (s["source"] == "human").sum() == 12 and (s["source"] == "policy:act").sum() == 3


@pytest.fixture
def sample_file(tmp_path, monkeypatch):
    path = tmp_path / "sample.yaml"
    path.write_text(yaml.safe_dump({"definition": DEFINITION}, sort_keys=False))
    monkeypatch.setattr(labels, "_episodes_meta", lambda dataset, revision: fake_meta())
    return path


def test_same_definition_gives_the_same_file(sample_file):
    assert build_sample_file(sample_file)[1] == "written"
    first = sample_file.read_bytes()
    assert build_sample_file(sample_file)[1] == "unchanged"
    assert sample_file.read_bytes() == first
    df, definition = read_sample(sample_file)
    assert len(df) == 192 and definition == DEFINITION
    assert len(read_sample(sample_file, split="tune")[0]) == 48


def test_a_changed_draw_needs_force(sample_file):
    build_sample_file(sample_file)
    doc = yaml.safe_load(sample_file.read_text())
    doc["definition"]["seed"] = 1
    sample_file.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(SampleChanged):
        build_sample_file(sample_file)
    assert build_sample_file(sample_file, force=True)[1] == "redrawn"


def test_cli_sample_and_the_label_stub(sample_file, capsys):
    assert cli.main(["sample", "--config", str(sample_file)]) == 0
    assert "written. 192 episodes: 48 tune, 144 test; 50 for own labels." in capsys.readouterr().out
    assert cli.main(["label"]) == 2  # labels.py registers `sample` only; `label` stays a stub until #5
    assert "issue #5" in capsys.readouterr().err
