# Contributions

Who did what in `robot-demo-qc`. Updated in every PR. Resume bullets and paper authorship come
from this file only. Team of 3; lead: Mayuresh More (MM).

## Mayuresh More (MM) · @MayureshMore

Workstream: setup, VLM judge, evaluation and statistics, integration (M0, M2, M3).

- **M0 dataset checks**, recorded in `docs/decisions.md` D1–D4: where ArmnetBench keeps the
  success label, how "suboptimal" is reported, AV1 decoding and episode offsets in packed
  LeRobot v3.0 videos, and the LeRobot revision workaround.
- **Team setup** (`mm/chore/team-setup`): CLAUDE.md, plan with workstream owners, CODEOWNERS,
  PR template, these docs, pre-commit, CI, README skeleton.
- **Plan** (`mm/docs/plan`, draft): `docs/plan.md` with milestones by week, the interfaces
  between workstreams (I1–I9) and the issue list (T1–T23).
- **T1 interfaces** (#2, `mm/feat/interfaces`): `schema.py` (scan CSV, judge runs, own labels,
  `CheckResult`, `Draft`), `Episode` and the `VideoSource` protocol, test fakes (`make_episode`,
  `FakeVideo`), `provenance.py`, and the `demo-qc` CLI with per-module commands; 35 tests.
- **T2 loader** (#3, `mm/feat/loader`): `PackedVideo` (PyAV, local or Hub range reads, episode offsets
  in one place) and `DemoDataset` (LeRobot → `Episode`s); LeRobot optional (D11).
- **Prototype before the split.** Before the work was split into workstreams, MM built a
  prototype of every module, including the parts ZP and SP now own. It is kept for reference on
  the unmerged branch `mm/chore/prototype-snapshot`. MM carries forward only MM's own parts. The
  ZP and SP parts of the prototype are not credited to them, and MM does not merge them.

## Zeel Patel (ZP) · @zeelpatel2

Workstream: rule-based checks, thresholds, scan CSV and HTML report (M1).

- Nothing merged yet.

## Shradha Pujari (SP) · @Shradhapujari

Workstream: issue log, clips, shift report, Gradio Space (M4, M5).

- **T15 issue log** (#16, `sp/feat/issue-log`): confirmed D8 with details (new decisions entry);
  `demo_qc/issues.py` with `IssueLog` (SQLite; no row without non-empty clip and screenshot;
  idempotent re-drafts through a partial unique index; guarded `open → in_progress → resolved`;
  `check` for missing media) and `demo-qc issues list|start|resolve|check`; 18 tests. Written
  from the interfaces, not from the prototype.
- **T16 clips and screenshots** (#17, `sp/feat/clips`): `demo_qc/clips.py` with `clip_window`
  (±5 s clamped to the episode; no time = the end), `write_clip` (H.264 MP4, yuv420p,
  `+faststart`, frame rate from frame times, odd sizes cropped to even) and `write_screenshot`
  (JPEG via PyAV's mjpeg encoder); `.partial`-then-rename writes that leave nothing behind on
  failure; 16 tests, including a clip from a packed v3.0 MP4.
- **T17 issue drafts** (#18, `sp/feat/issue-drafts`): `drafts_from_scan` (rule drafts per
  flagged check, judge drafts per judge failure from runs for one setup or from the scan),
  `materialize` (clip and screenshot first, then the row; already-logged drafts skipped before
  encoding) and `demo-qc issues draft`; 13 tests, including draft → list → resolve end to end.
- **T19 Gradio app** (#20, `sp/feat/gradio-app`): `demo_qc/app.py` with `AppData` (episode
  picker, check scores with flags, judge verdict and reason, issues worst first, clip of the
  worst open issue; no Gradio import, tested in CI), `build_app` and `demo-qc app`; 8 tests;
  checked by hand in a browser on fixture data.

## Shared task: 50 own labels

All three label the same 50 episodes independently, blind to the operator label and the policy.

- MM: not started.
- ZP: not started.
- SP: not started.

## Reuse of the prototype

A PR that builds on code from `mm/chore/prototype-snapshot` adds a row here.

| PR | File | Kept from the prototype | Changed by |
|---|---|---|---|
| #2 | `demo_qc/provenance.py` | `tool_commit`, `config_hash` (MM's own prototype code) | MM: added `stamp()`; 'unknown' outside git |
| #2 | `demo_qc/load.py` | `Episode` fields (MM's own prototype code) | MM: added `source`, `label`, checks; video reader left for #3 |
| #3 | `demo_qc/video.py`, `demo_qc/load.py` | `VideoSource` decoding and `DemoDataset` (MM's own prototype code) | MM: split reader from loader, `from_arrays` for tests, videos not downloaded by default |
| #17 | `demo_qc/clips.py` | Ideas only: the H.264 encoder fallback list and "no time = episode end" (code written fresh, tests first) | SP: `codec=` for CI without H.264, JPEG without Pillow, failed writes remove `.partial`, frame rate from frame times |
