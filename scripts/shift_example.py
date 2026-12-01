"""Write examples/shift_report.md from the test fixtures, so the example is reproducible.

Run from the repo root: python scripts/shift_example.py
Clips are cut from a synthetic FakeVideo into a temporary folder. The report sits beside the
database there, so its media links read `media/...`; those files are not committed.
"""

import tempfile
from pathlib import Path

from demo_qc.issues import IssueLog, drafts_from_scan, materialize
from demo_qc.schema import read_runs, read_scan
from demo_qc.shift import shift_report
from demo_qc.testing import FRONT, FakeVideo

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"

scan = read_scan(FIXTURES / "scan.csv")
durations = dict(zip(scan["episode_index"], scan["length_s"], strict=True))
with tempfile.TemporaryDirectory() as tmp:
    log = IssueLog(Path(tmp) / "issues.db")
    drafts = drafts_from_scan(scan, read_runs(FIXTURES / "runs.jsonl"), setup="even8")
    materialize(log, drafts, FakeVideo(durations, fps=10.0), FRONT, Path(tmp) / "media", durations)
    out = shift_report("2026-11-30", [FIXTURES / "scan.csv"], log.path, Path(tmp) / "shift_report.md")
    (ROOT / "examples" / "shift_report.md").write_text(out.read_text())
print("wrote examples/shift_report.md")
