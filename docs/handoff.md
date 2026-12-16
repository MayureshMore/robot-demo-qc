# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-12-15 · driver: MM

Done
- #48 (D17, merge commits) merged into `main` as a merge commit (6eaca71). ZP had approved it on
  2026-12-10 and the 48-hour merge window had passed, so MM merged it as backup.
- `main` merged into MM's stack again, bottom up, no rebase or force-push: #48 and the stack both
  edit `CONTRIBUTIONS.md` and `docs/decisions.md`. Both sides are kept everywhere, decisions and
  handoff entries in date order. No code changed and every PR's own diff is the same as before.
- ruff is clean and pytest passes on every branch: 121 passed, 2 skipped at the top (#38). Merged
  in order, #27 to #38 go into `main` without conflicts.

Next
- ZP: review #27 first, then #28–#33, #37 and #38. SP can review #27 if ZP is away: the 48-hour
  review window has passed.
- Still conflicting, for their owners: #34 with `mm/feat/loader` (`CONTRIBUTIONS.md`, this file),
  #42 with `mm/data/eval-sample` (`tests/test_cli.py`: take the base's version), and #51 and #53
  with `main` (this file only: keep every entry, newest first).
- MM: label the 50 episodes (#22); review #53 once it merges cleanly.

Blockers
- #27 needs an approval; everything stacked on it waits.

## 2026-12-10 · driver: MM

Done
- `main` (with #50, D18) merged into MM's stack from the bottom up, with merge commits (D17).
  Nothing was rebased or force-pushed. #27 now merges into `main` without conflicts.
  - #27: `docs/decisions.md` keeps D11 before D18.
  - #28: `tests/test_cli.py` takes `main`'s help test, which already has this PR's change plus
    the None check, so the file drops out of #28's diff.
  - #30: D12 before D18; `docs/STATUS.md` takes `main`'s 2026-12-03 snapshot, so it drops out of
    #30's diff.
  - #32: D13 and D14 before D18. #33: handoff entries kept, newest first.
  - #29, #31, #37 and #38: no conflicts. Every other PR diff is unchanged.
- ruff is clean and pytest passes on every branch: 121 passed and 2 skipped at the top (#38).
  The conda env's editable install points at the main checkout, so `cli.py`'s `find_spec` picked
  up `labels.py` from there. Tests were run with that import hook removed.
- The 2026-12-09 entry (reviews, D15 references) is on #48.

Next
- ZP: re-approve #27–#33, #37 and #38. The new merge commits dismissed today's approval on #27,
  and the others' approvals are on older commits.
- #34 (`sp/feat/clips`) now conflicts with `mm/feat/loader` in `CONTRIBUTIONS.md` and this file.
  #42 (`zp/feat/joint-checks`) conflicts with `mm/data/eval-sample` in `tests/test_cli.py` (take
  `main`'s version). Each owner merges the updated base into their branch.
- Merge order is unchanged: #27, then #28 and #34, and on up, retargeting each child to `main`
  before deleting a merged branch.

Blockers
- #27 needs ZP's re-approval; everything stacked on it waits.

## 2026-12-09 · driver: MM

Done
- Reviewed ZP's #42–#46 and #52 and SP's #34 and #51: all ready to approve. #52 (joint ranges
  kept in the profile): 108 passed, 2 skipped at the tip of the M1 chain; thresholds unchanged.
- #48: the handoff entries name #41 instead of D15, as ZP asked on #50.
- Asked ZP to review #27, #28, #31, #32 and #48, which have no approval on their current commits.
- #50 (D18) merged into `main` as a merge commit (84a8abf): ZP now leads P2. `main` merged
  into #48, keeping the D17 exception in CLAUDE.md section 3.

Next
- Once approved, ZP (lead) merges in stack order with merge commits (D17): #27, then #28 and
  #34, and on up. Retarget each child to `main` before deleting a merged branch.
- MM: answer ZP's rule-12 question on #50 (does a stack waiting on one review count as one PR?).
- `docs/STATUS.md` still lists D15 as proposed (snapshot of 2026-12-03); the next update drops it.

Blockers
- #27 needs a fresh approval; everything stacked on it waits.

## 2026-12-08 · driver: MM

Done
- #41 (SP as P2 lead) closed as superseded by #50 (D18, ZP leads P2), as ZP asked on #41.
- D17 (#48) moved onto `main` on its own: its two commits were rebuilt on `main` without #41.
- #32: the D13 pilot judge records committed on `mm/exp/judge-runs` (27c3760).

Next
- When #50 merges, keep the D17 exception line in CLAUDE.md section 3: #50's CLAUDE.md still
  says "Rebase and merge" for every repo.
- ZP: re-approve #48, and #27 with the rest of the stack.

Blockers
- #27 needs a fresh approval; everything stacked on it waits.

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

## 2026-12-03 · driver: MM

Done
- #26 (interfaces) merged into `main` as a merge commit (b132a22, D17). #27 and SP's #35 were
  retargeted to `main` before `mm/feat/interfaces` was deleted; no branch needed a rebase.
- ZP rebased M1 into one chain on `mm/data/eval-sample` (#42–#46), fixed MM's review points
  (unreadable video, D16 renumber, `prov/` tags, camera note) and approved #26, #34 and #41.
- SP fixed every review point on #34–#36, #39 and #40; MM checked each fix. SP reviewed ZP's #42
  and #43 (severity columns in the scan, smoothing before the jerk check).
- `docs/STATUS.md` brought up to date for the sync (#49).

Next
- SP: re-review #27, then #27 and #28 merge; approve #41; review #48 and #49.
- ZP: re-review #29, #30 and #33; answer SP on #42 and #43; review #48 and #49.
- MM: approve #35, #36, #39, #40 and #46; label the 50 episodes (#22).
- Sync: SP's P1 and P5 work under the cap (#41); severity columns (#42).

Blockers
- #27: SP's change request is still open; everything stacked on the loader waits.

## 2026-12-01 · driver: MM

Done
- ZP's review of #1 applied in #37 (`mm/chore/review-fixes`). Replies posted on #1 and #26:
  `CHECK_COLUMNS` and `CHECK_TIME_COLUMNS` (`t_idle` … `t_limits`) go in `schema.py` with ZP's
  #11; a NaN `t_sec` falls back to the episode's end.
- #38 (`mm/fix/atomic-write-and-fixtures`, on #37): `_atomic_write` removes its `.partial` file
  when a write fails; the packed-MP4 fixture is shared as `packed_video` in `tests/conftest.py`.
- SP's reviews of #25–#27, fixed:
  - #27: `PackedVideo.iter_range` returned the next episode's first frame when a range reached
    the end of an episode. Fixed on `mm/feat/loader` with SP's test; a NaN time now raises a
    `ValueError` naming the episode. The judge and the labeling app use `frames()` only, so the
    judge runs are unaffected.
  - #26: the `FakeVideo` docstring says it has a frame at t = duration and real episodes don't.
  - #25: plan I3–I6, the test fixtures section, and sections 4 and 5 now match the code.
- Stack #25–#38 rebased again and force-pushed. Each branch differs from before only by these
  fixes; all authors kept. The `prov/<sha>` tags are unchanged.
- 97 tests pass at the top of the stack (`mm/fix/atomic-write-and-fixtures`).

Next
- SP: re-review #27, and approve #25 if the plan changes cover the review. Rebase #34–#36, #39
  and #40 onto the new stack (updated steps on #34).
- MM and ZP: settle issue severity across checks (plan section 5, item 6) before SP changes #36.
- ZP: start #11, including `CHECK_COLUMNS` and `CHECK_TIME_COLUMNS`.
- Reviews of SP's #35, #36, #39 and #40 (MM or ZP).
- Still open from 2026-11-30: label 50 episodes once #5 merges; close #7 once #32 merges.

Blockers
- #25 still needs an approval; nothing reaches `main` until it has one.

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
- No paid Anthropic key: judge model switched to `qwen2.5vl:7b` in Ollama on MM's Mac (D13). Free pilot on
  tune episodes 81 and 114: nothing truncated (128k context; +1,063 input tokens per image), all
  verdicts parsed, model seconds last 4.1 / key3 9.3 / even8 24.7 / skeptic 29.7. Ollama's prefix
  reuse makes timing order-dependent, so runs go one setup at a time (D13). Update posted on #7.
  Pilot records committed on 2026-12-07 as `pilot.jsonl` and `pilot_skeptic_first.jsonl` in
  `results/judge/armnet__armnetbench_v01_lerobot_so101/`.
- T6 (#7) runs done. Tune split: prompt version 1 kept. Revision 1 lowered the mean balanced
  accuracy of the four setups from 0.65 to 0.60, so the rule set before tuning dropped it. Prompts
  frozen at `8bb4ced809cc` (D14, `9b211f8`). Test split: 144 episodes in 4 setups, 576 records, no
  errors or non-answers, about 4.2 h on the Mac. Committed under
  `results/judge/armnet__armnetbench_v01_lerobot_so101/`: `runs.jsonl`, `cost_time.{md,csv}` and
  `tune_prompts.{md,csv}`, from the new `scripts/judge_cost_time.py` and
  `scripts/judge_tune_scores.py`. 87 tests pass.
- T8 (#9) code on `mm/feat/evaluation-report` (worktree `../robot-demo-qc-t8`), stacked on #32:
  `demo-qc evaluate`, `scripts/evaluate.py`, `scripts/update_readme.py`; 86 tests pass. Real numbers
  wait on ZP's scan of the sample (#14) and the label files (#22–#24).
  MM's own labels (#22) are MM's to make, blind.

Next
- MM, ZP, SP: once #5 is merged, label your 50 episodes (#22–#24) with `demo-qc label`.
- T8 report (#9): the judge's test records are the rows of `runs.jsonl` with `split == "test"`
  and `prompts_sha == "8bb4ced809cc"`. The report still waits on ZP's scan (#14) and the three
  label files (#22–#24).
- Close #7 once PR #32 is merged.
- #1 merged (rebase and merge). Before deleting a merged base branch, retarget the next PR to
  `main` first: deleting `mm/chore/team-setup` closed #25, which was reopened after restoring the
  branch.
- Stack #25–#33 rebased onto `main` and force-pushed (same files and commits as before). The
  commits that results and docs cite (`b8d287d`, `c936ceb`, `e9bba55`, `9b211f8`, `d4d7480`,
  `5a4e073`) are kept reachable by the tags `prov/<sha>`.
- SP: rebase `sp/feat/clips` (PR #34) onto the new `mm/feat/loader`; the commands are in MM's review
  on #34. Review #25.
- MM: answer ZP's review questions on #1 and #26 (`CHECK_COLUMNS`, per-check time columns, NaN `t_sec`).

Blockers
- #25 needs an approval before the stack can move; every later PR needs its own.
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
