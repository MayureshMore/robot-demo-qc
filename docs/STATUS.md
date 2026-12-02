# Status

Updated by the lead before the weekly sync: SP since D15, MM before.

## Week of 2026-11-30

### Done
- M0 dataset checks recorded in `docs/decisions.md` (D1–D4).
- Prototype of all modules kept for reference on `mm/chore/prototype-snapshot` (D9).
- Private repo `MayureshMore/robot-demo-qc`; setup PR #1 open with CI green.
- GitHub labels and milestones M0–M5; `main` guarded by a local pre-push hook (D10).
- `docs/plan.md` approved by MM; issues #2–#24 created with owners, acceptance criteria and
  blocked-by links.

### Next
- SP: review PR #1 (setup), then PR #25 (plan).
- ZP: accept the repo invitation; MM then assigns ZP's issues (#11–#15, #23).
- MM: merge PR #1 after review, then rebase PR #25 onto `main`.
- MM: T1 interfaces (#2), reviewed by ZP and SP; it settles the five decisions in the plan.
- After T1: MM T2, T5, T7 (#3, #6, #8); ZP T10, T11 (#11, #12); SP T15, T16 (#16, #17).
- All: label the same 50 episodes once the labeling app (#5) is in.

### Blockers
- ZP's invitation is pending, so ZP's issues are unassigned. SP accepted on 2026-11-30; SP's
  7 issues (#16–#21, #24) are assigned.
- HF org and W&B team are placeholders in CLAUDE.md. ZP's git email is needed before ZP's
  first commit on this machine.
- None for `main`: since 2026-11-30 the repo is public and `main` is protected on GitHub (D10).

### Risks
- Camera checks read frames from the Hub with range requests; a first try on ArmnetBench was
  slow. Throughput is TODO(measure) with a script before M1 scans the full dataset.
- Calibrating thresholds on ArmnetBench's teleop episodes stalled during the dataset download
  at the pinned revision. Not diagnosed yet.
- VLM cost: M2 sets a spending cap before any paid run.
