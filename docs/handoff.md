# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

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
- Sync: SP's P1 and P5 work under the cap (D15); severity columns (#42).

Blockers
- #27: SP's change request is still open; everything stacked on the loader waits.

## 2026-12-02 · driver: MM

Done
- #25 (plan) merged into `main` with "Rebase and merge" after ZP's approval. #26 was retargeted
  to `main` before `mm/docs/plan` was deleted; the move reset ZP's approval on #26.
- ZP opened M1 as #42–#46 and approved #25, #27, #28, #31, #32, #37 and #38.
- Fixes from ZP's reviews:
  - #29: the labeling page no longer shows the episode index or length (blind labels, D7; D1).
  - #30: a reply without JSON counts only when it names exactly one class (new D12 bullet). No
    record of the test run used this fallback, so no result changes.
  - UTF-8 for every text read and write: #26, #28, #30, #32 and #33.
  - #33: rules vs. judge also without the length check, with the counts as whole numbers.
- Stack rebuilt onto `main` in one pass. Each branch differs from before only by these fixes;
  100 tests pass at the top.
- Reviewed SP's #35, #36, #39 and #40 (comments). Main point: judge drafts in #36 must filter on
  `prompts_sha`, or the tune episodes use the rejected prompts.
- Rebase steps posted: ZP's on #42 (whole chain on `mm/data/eval-sample`, #45 on #44), an update
  for SP on #34.

Next
- ZP: rebase #42–#46 with the steps on #42, re-approve #26, and rerun the tests on Windows.
- SP: re-review #27, rebase with the steps on #34, answer the reviews, and review #41.
- MM: label the 50 episodes (#22) now that the page hides index and length; review #42–#46
  once they are rebased.
- Merge #26 once it has an approval, then the rest in order. Each merge means rebasing the stack
  above it.
- SP accepted D15 on #41 (comment, not yet an approval). At the sync: ZP (P1) and MM (P5) settle
  whether SP's P1 and P5 work waits or is reassigned (D15 risks). T25 runs on SP's laptop; if it
  can't, SP plans the run and MM runs it on his Mac (D15).

- D17 (`mm/docs/merge-commits`): P2 merges with "Create a merge commit" from now on. #26–#28
  merge back to back once SP re-reviews #27 (#26 approved by ZP on 2026-12-02); no rebase
  is needed above a merge, and teammates' PRs stay as they are.

Blockers
- #27 needs SP's re-review (changes requested); then #26–#28 merge.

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
- Replies to SP's reviews posted on #25, #26 and #27; updated rebase steps for her five branches
  posted on #34.
- D15 proposed in #41 (`mm/docs/restructure-sp`, on #38): SP becomes P2 lead and takes over
  MM's remaining work (T8 results, T9, `attach_judge`, new judge experiments, the paper's first
  draft). Revised the same day after ZP's comment on #41: ZP has M1 built on local `zp/`
  branches, so M1 (#11–#15) stays with ZP. CLAUDE.md, CODEOWNERS, README, plan, CONTRIBUTIONS
  and the PR template match it.

Next
- ZP and SP: review #41. It takes effect when both approve; until then nothing changes.
- ZP: push the `zp/` branches and open the M1 PRs (#11–#15).
- After D15 takes effect, MM: reassign #9 and #10 to SP (label `owner:sp`), create issues for
  T24–T26, and copy the P2 row and its note in CLAUDE.md to the other three repos through
  their PRs.
- SP: re-review #27, and approve #25 if the plan changes cover the review. Rebase #34–#36, #39
  and #40 onto the new stack (updated steps on #34).
- Issue severity across checks (plan section 5, item 6): SP and ZP once D15 takes effect;
  until then MM and ZP.
- Reviews of SP's #35, #36, #39 and #40 (MM or ZP).
- Still open from 2026-11-30: label 50 episodes once #5 merges; close #7 once #32 merges.

Blockers
- #25 still needs an approval; nothing reaches `main` until it has one.
- D15 needs both approvals on #41. ZP agreed in a comment to everything except moving M1, and
  the revision leaves M1 with ZP.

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
  Pilot files in `results/judge/armnet__armnetbench_v01_lerobot_so101/` are not committed.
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
