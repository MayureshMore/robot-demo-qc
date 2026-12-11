# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-12-11 · driver: SP (commit-msg hook, PR #53)

Done
- `.githooks/commit-msg` on `sp/chore/commit-msg-hook`: rejects titles that are not
  `<type>(<scope>): <summary>` (CLAUDE.md section 4) or are over 72 chars, and rejects
  `Co-Authored-By` / `Generated with` lines. Merge, revert, fixup/squash and `wip:` titles pass.
  All 42 titles on `main` pass it.
- `tests/test_commit_msg_hook.py`: 13 cases; full suite 69 passed; pre-commit clean.
- PR #53 opened, reviewer ZP.

Next
- ZP: review #53 (repo tooling outside SP's labeling task, so it needs the P2 lead's OK).
- After it merges, everyone installs it once per clone:
  `ln -sf ../../.githooks/commit-msg .git/hooks/commit-msg`.
- SP: label the shared 50 episodes (T23); the label install waits for #27 and #29.

Blockers
- #51 also adds an entry at the top of this file; whichever merges second keeps both entries,
  newest first.

## 2026-12-07 · driver: MM (restructure, PR #50)

Done
- Team restructure: ZP is P2 lead, MM backup. `CLAUDE.md` (new shared rules), `.github/CODEOWNERS`
  and D18 in `docs/decisions.md` on `mm/docs/restructure-2026-12-07`.

Next
- ZP: review and approve #50 (accepts D18). Then take over T16–T20 (clips, issue drafting, shift
  report, Gradio app, Space) and reassign those issues from SP to ZP. SP's open branches
  (`sp/feat/issue-log`, `sp/feat/clips`) stay credited to her; ZP finishes or merges them.
- MM: T6–T8; T9 with ZP. SP: label the shared 50 episodes (T23) only.
- **Picking up the new rules:** they take effect in a Claude Code session once this PR is merged
  and you `git switch main && git pull`. Claude Code reads `CLAUDE.md` at the start of every
  session, so nothing else needs installing. A branch made before the merge still has the old
  `CLAUDE.md`: rebase it onto `main` (or merge `main` into it) before the next session on it.

Blockers
- CI did not start on 2026-12-07 (GitHub Actions incident from 19:29 UTC); re-run once it clears.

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
