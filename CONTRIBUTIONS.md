# Contributions

Who did what in `robot-demo-qc`. Updated in every PR. Resume bullets and paper authorship come
from this file only. Team of 3; lead: Shradha Pujari (SP) since D15, Mayuresh More (MM) before.

D15 (`docs/decisions.md`) made SP the lead and moved MM's remaining P2 work to SP. It moves no
credit: work done before D15 stays with the person who did it.

## Mayuresh More (MM) · @MayureshMore

Workstream: setup, VLM judge, evaluation and statistics, integration (M0, M2, M3) until D15.
Since D15: upkeep and reviews of the code below; the evaluation results, integration and
paper moved to SP.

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
- **T4 labeling app** (#5, `mm/feat/labeling-app`): `demo-qc label`, blind Gradio app with three
  labels, per-person files, resume and atomic saves.
- **T5 VLM judge** (#6, `mm/feat/vlm-judge`): four setups, mock / Claude / OpenAI-compatible backends,
  resumable runs with a spending cap (D12); `demo-qc judge`.
- **T7 metrics** (#8, `mm/feat/metrics`): failure recall and precision, balanced accuracy, bootstrap
  and paired-bootstrap CIs, Cohen's kappa with a CI, both suboptimal treatments.
- **T6 judge runs** (#7, `mm/exp/judge-runs`): resume key includes the prompt version,
  `.env` loading, `demo-qc judge --count-only` (free input-token counts); run plan posted on #7.
  Judge model switched to a local `qwen2.5vl:7b` in Ollama (D13), and a free pilot checked that
  images reach the model untruncated and that timing depends on run order. Tuned the prompts on
  the tune split under a rule set beforehand and froze them (D14). Ran the judge on all 144 test
  episodes in the four setups. Wrote `scripts/judge_cost_time.py` and
  `scripts/judge_tune_scores.py`.
- **T8 evaluation report, code** (#9, `mm/feat/evaluation-report`): `demo-qc evaluate` /
  `scripts/evaluate.py` (judge setups, paired differences, rules vs. judge, label agreement, both
  treatments) and `scripts/update_readme.py`; numbers follow once #7, #14 and #22–#24 are in.
- **Fixes from ZP's review of #1** (`mm/chore/review-fixes`): D10 points to its amendment, the
  pre-push hook comment is current, the hook is installed by copying (works on Windows;
  `core.hooksPath` would stop pre-commit from installing), and `.gitignore` ignores `/data/` only.
- **Fixes from the review of #34** (`mm/fix/atomic-write-and-fixtures`): `_atomic_write` removes
  its `.partial` file when a write fails (found by SP); the packed-MP4 test fixture moved to
  `packed_mp4()` in `demo_qc/testing.py` and the shared `packed_video` fixture in `tests/conftest.py`.
- **Merge method** (D17, `mm/docs/merge-commits`): P2 merges with merge commits, so stacked PRs
  need no rebase after a merge and approvals stay valid; CLAUDE.md section 3 notes the exception.
- **Restructure** (D15, `mm/docs/restructure-sp`): proposed SP as P2 lead with MM's remaining
  work (M1 stays with ZP), and updated CLAUDE.md, CODEOWNERS, the README, the plan and the PR
  template to match.
- **Prototype before the split.** Before the work was split into workstreams, MM built a
  prototype of every module, including the parts ZP and SP now own. It is kept for reference on
  the unmerged branch `mm/chore/prototype-snapshot`. MM carries forward only MM's own parts. The
  ZP and SP parts of the prototype are not credited to them, and MM does not merge them.

## Zeel Patel (ZP) · @zeelpatel2

Workstream: rule-based checks, thresholds, scan CSV and HTML report (M1).

- Nothing merged yet.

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
| #5 | `demo_qc/labels.py` | `launch_labeler`, `episode_gif` (MM's own prototype code) | MM: three labels, per-person files, metadata-only loading, testable `LabelFile` and header |
| #6 | `demo_qc/judge.py`, `demo_qc/backends/`, `configs/judge_prompts.yaml` | setups, prompts, verdict parsing, backends (MM's own prototype code) | MM: one provider per module, no refusal fallback, errors vs. final answers, first episode alone before the cap's estimate |
| #8 | `demo_qc/metrics.py` | `binary_metrics`, bootstrap, paired difference, kappa (MM's own prototype code) | MM: vectorized resamples, NaN for undefined rates, balanced accuracy NaN unless both classes exist |
| #9 | `demo_qc/evaluate.py`, `scripts/update_readme.py` | setup table, pairwise, layers, README markers (MM's own prototype code) | MM: frozen prompt version only, network errors as missing, three-rater agreement, README sections stop at the right heading |
