import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "commit-msg"


def run_hook(tmp_path, message):
    msg = tmp_path / "COMMIT_EDITMSG"
    msg.write_text(message)
    return subprocess.run(["sh", str(HOOK), str(msg)], capture_output=True, text=True)


@pytest.mark.parametrize(
    "message",
    [
        "feat(issues): add the SQLite issue log\n\nRefs: #15\n",
        "docs: add CONTRIBUTIONS, STATUS, handoff and decisions\n",
        "wip: half-done judge prompt\n",
        "Merge pull request #50 from MayureshMore/mm/docs/restructure\n",
        'Revert "feat(cli): add demo-qc"\n',
        "fixup! fix(schema): read judge runs as UTF-8\n",
        "# only a comment\nfix(load): handle empty episodes\n",
    ],
)
def test_accepts(tmp_path, message):
    assert run_hook(tmp_path, message).returncode == 0


@pytest.mark.parametrize(
    "message",
    [
        "Added the loader\n",
        "feature(load): unknown type\n",
        "feat(load) missing colon\n",
        "feat(load): " + "x" * 70 + "\n",
        "feat(load): add loader\n\nCo-Authored-By: Someone <a@b.c>\n",
        "feat(load): add loader\n\nGenerated with some tool\n",
    ],
)
def test_rejects(tmp_path, message):
    assert run_hook(tmp_path, message).returncode == 1
