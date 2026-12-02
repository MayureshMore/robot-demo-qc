# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-11-30 · driver: SP (#20)

Done
- T19 Gradio app (#20) on `sp/feat/gradio-app`, branched from `sp/feat/issue-drafts` (not
  from the shift report; the app does not need it). `demo_qc/app.py`, `demo-qc app`; `[app]`
  extra added with the same two lines as `mm/feat/labeling-app`. 8 tests in `tests/test_app.py`;
  full suite 99 passed, 1 skipped (network) with Gradio installed. CI has no `[app]`, so the
  `build_app` test skips there; the data tests run.
- Checked in a browser on fixture issues with synthetic clips: picker, verdict, scores, issues
  and clip update per episode; no console or server errors.

Next
- SP: push and open the PR (base `sp/feat/issue-drafts`).
- SP: #21 Space, GIF, video, README: needs real data (ZP's scan #14, MM's judge runs #7) and
  MM's evaluation report #9; the HF org is still a placeholder.

## 2026-11-30 · driver: SP (#18)

Done
- T17 issue drafts (#18) on `sp/feat/issue-drafts`: branched from `sp/feat/clips` with
  `sp/feat/issue-log` merged in (both needed). `drafts_from_scan`, `materialize`,
  `demo-qc issues draft`; 13 tests in `tests/test_issue_drafts.py`; full suite 91 passed,
  1 skipped (network); pre-commit clean.
- H.264 on CI: present (PR #34's Tests job ran the H.264 test: 60 passed, 1 skipped = network).

Next
- SP: push and open the PR (base `sp/feat/clips`; it shows the #16 commits until #35 merges).
- SP: a real run of `demo-qc issues draft` needs ZP's scan (#14) and the `[lerobot]` extra; not
  done yet.
- SP: #19 shift report.

Open for MM (in the PR)
- Judge non-answers are not issues; D6 counts them as failures for metrics only.
- The scan CSV has one `worst_t_sec` per episode, so all rule issues of an episode share it.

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
## 2026-11-30 · driver: SP

Done
- T16 clips and screenshots (#17) on `sp/feat/clips`, branched from `mm/feat/loader`:
  `clip_window`, `write_clip`, `write_screenshot` in `demo_qc/clips.py`; 16 tests in
  `tests/test_clips.py`; full suite 60 passed, 1 skipped (network); pre-commit clean.
- H.264 on macOS: `libx264` present. On CI (Linux PyAV 15.1.0 wheel): present too. The Tests job
  on #34 had only the network test module skipped, so `test_default_clip_is_browser_playable_h264_mp4`
  ran and passed. ZP also ran the clip tests on Windows with PyAV's bundled encoders.

Next
- SP: push `sp/feat/clips`, open the PR from SP's account (base `mm/feat/loader`), read the CI
  result for the H.264 test.
- SP: review #1, #25, #26; then #16 issue log (D8 entry first).

Blockers
- None for #17. Note for #26 reviewers: `schema._atomic_write` leaves `<name>.partial` behind
  when the write fails; `clips.py` cleans it up itself. Worth fixing once in `schema.py`.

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

Next
- MM: next of MM's issues unblocked by T2: T3 evaluation sample (#4), T5 judge (#6), T7 metrics (#8).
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
