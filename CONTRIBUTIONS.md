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
- **T3 evaluation sample** (#4, `mm/data/eval-sample`): `demo-qc sample`, deterministic and
  outcome-blind; the ArmnetBench sample drawn into `configs/sample.yaml`.
- **Prototype before the split.** Before the work was split into workstreams, MM built a
  prototype of every module, including the parts ZP and SP now own. It is kept for reference on
  the unmerged branch `mm/chore/prototype-snapshot`. MM carries forward only MM's own parts. The
  ZP and SP parts of the prototype are not credited to them, and MM does not merge them.

## Zeel Patel (ZP) · @zeelpatel2

Workstream: rule-based checks, thresholds, scan CSV and HTML report (M1).

- **Joint-data checks** (#11, `zp/feat/joint-checks`): `demo_qc/checks.py` with the idle,
  jerk, re-grasp and length checks returning `CheckResult` (I2), `DatasetContext` and
  `QCConfig` (no thresholds in code), and tests on synthetic episodes in `tests/test_checks.py`.
- **Camera, tracking and joint-limit checks** (#12, `zp/feat/camera-tracking-limits`): frozen
  and dark camera (second column in `details`), commanded-vs-measured tracking error, time near
  joint limits (limits from the config, else the data; the stop the arm rests on is skipped),
  tested on `FakeVideo` and synthetic episodes.
- **Threshold calibration** (#13, `zp/exp/thresholds`): `demo-qc calibrate` (p95 of human demos
  raised to floors, written as a profile in `configs/thresholds.yaml`), SO-101 joint limits in
  the YAML, the `svla_so101` profile measured on `lerobot/svla_so101_pickplace`
  (`results/calibration/`), and decision D16 confirming D5.
- **Scan** (#14, `zp/feat/scan`): `demo-qc scan` writing the scan CSV (22 contract columns, then
  `n_flags`, `t_<check>` and `profile`), `scripts/scan_armnet.py`, the `armnet_teleop` profile,
  and the scans in `results/scan/` (the 192-episode sample for #9 and all 2,499 episodes).
- **HTML report and README section** (#15, `zp/feat/html-report`): `demo_qc/report.py`
  (flags-per-check chart, worst 10 episodes, thumbnail strips with the worst moment outlined),
  `demo-qc scan --html`, the example in `examples/svla_so101_pickplace/`, and the M1 README
  section with the length-check caveat.
- **Profile normalization** (`zp/feat/profile-normalization`, from SP's review of #44): the
  joint ranges and gripper levels are stored in each thresholds profile and reused by `scan`.

## Shradha Pujari (SP) · @Shradhapujari

Workstream: issue log, clips, shift report, Gradio Space (M4, M5).

- Nothing merged yet.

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
| #4 | `demo_qc/labels.py` | `draw_sample` (MM's own prototype code) | MM: row-order independent, no timestamp in the file, rerun checks instead of overwriting |
| #11 (ZP) | `demo_qc/checks.py` | signal helpers, `DatasetContext`, idle/jerk/regrasp/length logic | ZP: schema `CheckResult` with severity in `details`, gripper and arm joints found by name, no default thresholds, length has no worst moment (NaN) |
| #12 (ZP) | `demo_qc/checks.py` | camera sampling, frozen/dark rule, tracking lag, rest-pose exclusion for limits | ZP: no built-in robot limit table (limits come from the config or the data), worst moment of the worst camera |
| #15 (ZP) | `demo_qc/report.py` | inline SVG bar chart, base64 JPEG thumbnails, worst frame swapped into the strip | ZP: no jinja2, worst 10 ranked by flags then severity from the CSV, shift report left to SP |
