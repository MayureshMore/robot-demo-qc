# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-12-07 · driver: SP (handoff of T16–T20 to ZP, D18)

Stopped all work on T16–T20 today. Nothing is uncommitted or unpushed: every `sp/` branch
matches its PR.

Done
- T15 issue log (#16): merged in #35.
- T16 clips (#17): PR #34, `sp/feat/clips`, base `mm/feat/loader`. Approved.
- T17 issue drafts (#18): PR #36, `sp/feat/issue-drafts`, base `sp/feat/clips`. Approved.
- T18 shift report (#19): PR #39, `sp/feat/shift-report`, base `sp/feat/issue-drafts`. Approved.
- T19 Gradio app (#20): PR #40, `sp/feat/gradio-app`, base `sp/feat/issue-drafts`. Approved.
- Credit for all of the above stays with SP in `CONTRIBUTIONS.md` (D18).

Left for ZP
- Merge order: #27 (loader) → #34 → #36 → #39 and #40. #27's approvals were dismissed by
  rebases, so it needs a fresh one first.
- #36, after #42 and #45 are on `main`:
  - import `CHECK_COLUMNS` from `schema.py` and delete the copy in `issues.py` (`app.py` imports
    it from there too);
  - rule-issue time: `t_<check>`, else `worst_t_sec`, else `length_s`;
  - severity: `sev_<check>` instead of the max over the check's columns.
- #34: drop `_write_or_clean` in `clips.py` once #38's `_atomic_write` cleanup is on `main`.
- T20 (#21: Space, README GIF, 60–90 s video, M4/M5 README section): not started. Needs real
  scan and judge data, MM's evaluation report (#9) and the real HF org name.
- Issues #17–#21 are still assigned to SP on GitHub; reassign them to ZP.

Gotchas
- `issues draft` needs `--setup` and `--model` when `runs.jsonl` holds several of either; the
  latest run per episode wins (retries and new `prompts_sha`).
- Media paths in the issue DB are stored relative to the DB's folder, so the DB and `media/` move
  together (the Space relies on this).
- `FakeVideo` includes a frame at t = duration; a real packed episode ends one frame earlier. Test
  episode-end behaviour on the packed MP4 fixture in `tests/test_video.py`.
- CI doesn't install `[app]`, so the `build_app` test skips there; run it locally with Gradio.
- `demo-qc app` passes the DB's folder to Gradio's `allowed_paths`; without it the clips don't play.
- With an editable install, `demo_qc` imports from the checkout it was installed from, not from
  another worktree. Test a PR branch in its own checkout or env.

Blockers
- None from SP. SP is on P2 only for the 50 labels (T23, #24), once the labeling app (#29) is
  merged.

## 2026-11-30 · driver: SP (#16)

Done
- T15 issue log (#16) on `sp/feat/issue-log`, branched from `mm/feat/interfaces`: D8 confirmed
  in `docs/decisions.md`; `demo_qc/issues.py`; 18 tests in `tests/test_issues.py`; full suite 53
  passed; pre-commit clean.
- `tests/test_cli.py`: the help test now requires an issue number only for commands still
  stubbed (it failed as soon as a real module registered `issues`).

Next
- SP: push and open the PR (base `mm/feat/interfaces`). Then #18 `issues draft`, which needs
  this branch and `sp/feat/clips` (#17, PR #34) together.

Blockers
- This branch and `sp/feat/clips` both edit SP's section of `CONTRIBUTIONS.md` and the top of
  this file; expect a small conflict when the second one is rebased onto `main`.

## 2026-11-30 · driver: MM

Done
- Repo moved on this machine to `Robotics Projects/Robot-demo/robot-demo-qc` (notes, PR texts
  and team files beside it); the `demoqc` env was re-pointed with `pip install -e`.
- T1 interfaces (#2) on `mm/feat/interfaces`, PR #26 (stacked on #25 → #1): `schema.py`,
  `Episode` + `VideoSource` protocol, `testing.py` fakes, `provenance.py`, `demo-qc` CLI with
  per-module commands; fixtures; 35 tests pass. SP requested as reviewer.
- Change from the plan: `CheckResult` and `Draft` live in `schema.py` (recorded in plan.md I3).

Next
- MM: T2 loader (#3): real `VideoSource` (PyAV, local or Hub range reads), dataset loader,
  pinned LeRobot; decide how CI installs PyTorch (plan section 5, item 4).
- SP: review #1, then #25 and #26. ZP: accept the invitation, then review #26 (I2, I3).
- After #1 merges: rebase #25 and #26 onto `main` (force-push of MM's own branches; ask first).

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
