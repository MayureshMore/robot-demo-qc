"""End-of-shift report (#19): one Markdown page from scan CSVs and the issue log.

Scans count from `--since`; open issues count whatever their age, since they are still open at
the end of the shift. Top issues are the open ones with the highest severity. Severity is each
check's own scale (see `issues.CHECK_COLUMNS`), so the order across types is rough.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from demo_qc.issues import IssueLog
from demo_qc.provenance import stamp
from demo_qc.schema import _atomic_write, read_scan

TOP_N = 5


def shift_report(since: str, scan_paths: Sequence[str | Path], db_path: str | Path, out_path: str | Path) -> Path:
    """Write the report to `out_path`. `since` is an ISO date or time; without a zone it is UTC."""
    try:
        start = pd.Timestamp(since)
    except ValueError as e:
        raise ValueError(f"since must be an ISO date or time, got {since!r}") from e
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    scan = pd.concat([read_scan(p) for p in scan_paths], ignore_index=True)
    scan = scan[pd.to_datetime(scan["scanned_at"], utc=True) >= start]
    # Scans may overlap (the sample's scan and the scan of all rollouts): count each episode once, latest scan.
    scan = scan.sort_values("scanned_at", kind="stable").drop_duplicates(["dataset", "episode_index"], keep="last")
    log = IssueLog(db_path)
    open_issues = log.list(status="open")
    out_path = Path(out_path)

    def link(media: str) -> str:
        return Path(os.path.relpath(log.path.parent / media, out_path.parent)).as_posix()

    per_dataset = ", ".join(f"{d}: {n}" for d, n in scan["dataset"].value_counts().sort_index().items())
    flags = Counter(f for cell in scan["flags"].fillna("") for f in str(cell).split(";") if f)
    verdicts = Counter(v or "not judged" for v in scan["judge_verdict"].fillna(""))
    top = sorted(open_issues, key=lambda r: (r["severity"] is None, -(r["severity"] or 0), r["id"]))[:TOP_N]

    lines = [
        stamp("demo-qc report shift", {"since": since, "scans": [str(p) for p in scan_paths], "db": str(db_path)}),
        "",
        f"# Shift report since {start:%Y-%m-%d %H:%M} UTC",
        "",
        "## Scanned",
        "",
        f"Episodes scanned: **{len(scan)}**" + (f" ({per_dataset})" if per_dataset else ""),
        "",
        "## Flags by check",
        "",
        *_table(("check", "episodes"), sorted(flags.items())),
        "",
        "## Judge verdicts",
        "",
        *_table(("verdict", "episodes"), sorted(verdicts.items())),
        "",
        "## Open issues by type",
        "",
        *_table(("type", "open"), sorted(Counter(r["type"] for r in open_issues).items())),
        "",
        "## Top issues",
        "",
        *_table(
            ("id", "episode", "type", "source", "severity", "description", "media"),
            [
                (
                    r["id"],
                    r["episode_index"],
                    r["type"],
                    r["source"],
                    "" if r["severity"] is None else f"{r['severity']:g}",
                    r["description"].replace("|", "\\|"),
                    f"[clip]({link(r['clip_path'])}) · [screenshot]({link(r['screenshot_path'])})",
                )
                for r in top
            ],
        ),
    ]
    return _atomic_write(out_path, lambda tmp: tmp.write_text("\n".join(lines) + "\n"))


def _table(header: Sequence[str], rows) -> list[str]:
    if not rows:
        return ["None."]
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


# CLI (I8): demo-qc report shift.


def register(subparsers) -> None:
    p = subparsers.add_parser("report", help="End-of-shift report")
    sub = p.add_subparsers(dest="report_command", metavar="<report>", required=True)
    s = sub.add_parser("shift", help="Markdown summary of scans, judge verdicts and open issues")
    s.add_argument("--since", required=True, help="ISO date or time, e.g. 2026-11-30T08:00 (UTC if no zone)")
    s.add_argument("--scan", action="append", required=True, help="scan CSV; repeat for several")
    s.add_argument("--db", default="issues.db", help="issue database (default: issues.db)")
    s.add_argument("--out", default="shift_report.md", help="Markdown file to write (default: shift_report.md)")
    s.set_defaults(func=_run)


def _run(a) -> int:
    try:
        path = shift_report(a.since, a.scan, a.db, a.out)
    except ValueError as e:
        print(f"demo-qc report shift: {e}", file=sys.stderr)
        return 2
    print(f"wrote {path}")
    return 0
