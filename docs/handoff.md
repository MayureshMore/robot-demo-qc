# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-11-30 · driver: MM

Done
- Repo moved on this machine to `Robotics Projects/Robot-demo/robot-demo-qc` (notes, PR texts
  and team files beside it); the `demoqc` env was re-pointed with `pip install -e`.
- T1 interfaces (#2) on `mm/feat/interfaces`, PR #26 (stacked on #25 → #1): `schema.py`,
  `Episode` + `VideoSource` protocol, `testing.py` fakes, `provenance.py`, `demo-qc` CLI with
  per-module commands; fixtures; 35 tests pass. SP requested as reviewer.
- Change from the plan: `CheckResult` and `Draft` live in `schema.py` (recorded in plan.md I3).
- T2 loader (#3) on `mm/feat/loader`, stacked on #26: `PackedVideo` (PyAV, Hub range reads, episode
  offsets) and `DemoDataset`; LeRobot is the optional `[lerobot]` extra and CI runs without PyTorch
  (D11). 44 tests pass; the 2 network tests pass locally at the pinned commits.
- T3 sample (#4) on `mm/data/eval-sample`, stacked on #27: `demo-qc sample` drew 192 ArmnetBench
  episodes into `configs/sample.yaml` (rerun: unchanged). 52 tests pass.
- T4 labeling app (#5) on `mm/feat/labeling-app`, stacked on #28: `demo-qc label --labeler <initials>`.
  Tried in a browser on real episodes with a throwaway file: blind header, front + top GIF, save,
  back, and resume after restart all work. 57 tests pass.
- T5 judge (#6) on `mm/feat/vlm-judge`, stacked on #29: `demo-qc judge`, D12 recorded. 70 tests pass; no
  paid call made.
- Repo made public at MM's request (2026-11-30), then `main` protected on GitHub: PR with 1 approval,
  3 CI checks, admins included, no force-push or deletion (D10). PR #1 now shows "review required".
- T7 metrics (#8) on `mm/feat/metrics`, stacked on #30: `demo_qc/metrics.py`; 76 tests pass.
- T6 (#7) run plan posted on the issue. Step 1 done on `mm/exp/judge-runs` (stacked on #31): resume
  key includes the prompt version, `.env` loading, `--count-only`. 80 tests pass. No paid call yet.

Next
- MM, ZP, SP: once #5 is merged, label your 50 episodes (#22–#24) with `demo-qc label`.
- MM: put ANTHROPIC_API_KEY in `.env`, then step 2 of #7: `demo-qc judge --backend claude --split tune
  --count-only` (free). Step 3, the paid pilot, needs a cap from MM.
- T8 report (#9) waits on #7, ZP's scan (#14) and the three label files (#22–#24).
- SP: review #1, then #25 and #26. ZP: accept the invitation, then review #26 (I2, I3).
- After #1 merges: rebase #25, #26 and the T2 PR onto `main` (force-push of MM's own branches; ask first).

Blockers
- ZP's invitation is still pending.
- #26 is about 780 lines, over the 400 guideline; split into one commit per interface.

## 2026-11-29 · driver: MM

Done
- Repo initialized. `main` holds only an empty root commit.
- `mm/chore/prototype-snapshot`: the whole prototype written before the split (44 tests
  passed). Reference only, never merged (D9).
- `mm/chore/team-setup`: CLAUDE.md, plan with owners, CODEOWNERS, PR template, CONTRIBUTIONS,
  STATUS, this file, decisions, .gitignore, .env.example, pre-commit, CI, README skeleton.

- Private repo `MayureshMore/robot-demo-qc` created; `main` and both branches pushed.
- Setup PR opened: https://github.com/MayureshMore/robot-demo-qc/pull/1

- GitHub settings: ZP and SP invited with write access; labels `owner:*`, `ws:*`, `type:*`,
  `blocked`; milestones M0–M5 (no due dates; the plan has day counts, not a start date).
- Branch protection on `main` was refused: GitHub requires Pro (or a public repo) for it on a
  private repo. Added `.githooks/pre-push` instead, installed on this machine; it refuses any
  push to `main` (tested on a scratch repo: branch→main, mixed push and delete refused) (D10).

Next
- ZP and SP: accept the repo invitations; one of them reviews PR 1.
- `docs/plan.md` drafted on `mm/docs/plan` (stacked on the setup branch): weeks, interfaces
  I1–I9, issues T1–T23 with owners, acceptance criteria and blockers. Not approved yet.
- MM approved the plan; 23 issues created (#2–#24) with owner, workstream, type and
  `blocked` labels, milestones, acceptance criteria and blocked-by links. MM's 10 are assigned
  to MM. ZP's (#11–#15, #23) and SP's (#16–#21, #24) wait for their invitations to be accepted
  before they can be assigned.
- Plan PR #25 opened (stacked on PR #1). SP accepted the invitation; SP's 7 issues
  (#16–#21, #24) assigned to SP on 2026-11-30.
- Next: SP reviews PR #1 and #25; after ZP accepts, assign ZP's issues (#11–#15, #23); merge
  PR #1, rebase PR #25 onto `main`, then start T1 (#2) on `mm/feat/interfaces`.
- The five decisions in `docs/plan.md` section 5 get settled in the T1 review.
- After the plan is approved: the interfaces PR first, then one branch per issue.

Blockers
- ZP has not accepted the invitation yet, so ZP's issues are unassigned.
- Required review and required CI on `main` are team rules only, not enforced by GitHub (D10).
- Placeholders: HF org, W&B team, ZP's git email. GitHub: the repos live under the
  `MayureshMore` account for now.
