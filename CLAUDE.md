# Team rules for every Claude Code session (all 4 robotics projects)

Put this file at the root of every project repo as `CLAUDE.md`. Claude Code reads it automatically at the start of each session. Change the roster once, here, and copy the same file to all repos.

Restructured 2026-12-07: SP leads both hardware projects (P1, P3), ZP leads P2, MM and SP run P5. Every project has a backup who unblocks it.

## 1. Team and roster

| Person | Initials | GitHub |
|---|---|---|
| Mayuresh More | MM | `MayureshMore` |
| Zeel Patel | ZP | `zeelpatel2` |
| Shradha Pujari | SP | `Shradhapujari` |

Each project has a lead, a backup and workstreams. SP works on P2 only as a labeler; ZP is not on P5.

| Project | Repo | Lead | Backup | MM owns | ZP owns | SP owns |
|---|---|---|---|---|---|---|
| P1 SO-101 teleop + imitation learning | `so101-imitation-learning` | SP | MM | ACT training on Colab, statistical evaluation, running P2's QC scan on P1 data | Scoring trials from saved videos (off the critical path) | Arm build, LeRobot setup and calibration, recording SOP, recording demos, running trials, failure analysis, generalization experiment (physical) |
| P2 Demo QC + AI judge + issue log (P2 + P4 merged) | `robot-demo-qc` | ZP | MM | VLM judge, evaluation and statistics (T6–T8); integration run with ZP (T9) | Lead; rule checks, scan CSV and HTML report (M1); clips, issue drafting, shift report, Gradio app, Space (T16–T20) | Labels the shared 50 episodes (T23) only |
| P3 ROS 2 rover (mapping, odometry, Nav2 only) | `ros2-rover` | SP | MM | Networking: ROS 2/DDS over Wi-Fi, micro-ROS agent link, link-drop handling, remote access and monitoring, CI and Docker | URDF, Gazebo, slam_toolbox and Nav2 configuration in simulation (off the critical path) | Hardware build, wiring, chassis printing, ESP32 firmware and PID, odometry and drift tests (physical) |
| P5 Imitation vs RL on Push-T | `rl-vs-imitation-pusht` | MM | SP | RL (no new runs), RL write-up, README headline | – (the BC baseline and demo check stay credited) | Diffusion Policy at demo fractions, demos-vs-rollouts analysis, shared evaluation, compute and cost accounting, statistics, results pipeline and plots |

Shared task in P2: MM, ZP and SP each label the same 50 episodes blind. If one set isn't done a week after the others, report agreement with two labelers.

- GitHub organization: `<github-org>` (all four repos live here).
- Hugging Face organization: `<hf-org>` (all datasets and models).
- Weights & Biases team: `<wandb-team>`; one W&B project per repo, named like the repo.

Ownership rules:
- The lead owns scope, decisions in `docs/decisions.md`, `docs/STATUS.md` and merges for their project. The backup does all of this whenever the lead has been unavailable for 48 hours.
- A workstream owner owns the design, code, tests and README section for their workstream.
- Reviews: the PR author picks a reviewer who does not own that workstream.
- Hardware stays with its physical owner: the P1 arm and the P3 rover are both SP's. Others work from recorded data, simulation or remote access. Motor commands run only with SP present.
- Nothing on a project's critical path waits on one person alone: if its owner is away, the 3-day rule in section 11 moves it.
- Start order follows dependencies: P1 training waits for recorded demos, P3 Nav2 tuning on the real rover waits for working odometry. Anyone blocked works on simulation, tests or reviews.

## 2. What Claude Code must always do

1. At session start: read this file, `docs/STATUS.md`, `docs/handoff.md`, and the open GitHub issues assigned to the current human. Confirm who the human is (initials) and which workstream in the section 1 table they own in this repo. Work inside that workstream; anything outside it goes through an issue to its owner. Ask which issue this session is for.
2. For any task longer than about an hour, write a short plan (steps, files touched, how it will be tested) in the issue or PR description before coding.
3. Work only on a branch. Never commit to `main`, never force-push a shared branch, never rewrite history on `main`.
4. Run the tests and linters before every commit. Do not commit failing tests unless the human says so, and then mark the commit `wip:`.
5. Never invent numbers, results, dataset fields, citations or API behavior. If a number is not measured yet, write `TODO(measure)`. If unsure what a library does, read its docs or source and say so.
6. Never delete datasets, Hugging Face repos, W&B runs, tags, releases or other people's branches without the human's explicit yes in the chat.
7. Never commit secrets. Keys go in `.env` (git-ignored); keep `.env.example` with variable names only.
8. Stay inside this repo. Touch another project only through the interfaces in section 7.
9. Explain as you go. The human must be able to explain every line in an interview: after each feature, give a 3–5 line summary of how it works and why, and answer follow-up questions before moving on.
10. At session end: update `docs/handoff.md` (done, next, blockers), commit it, and push the branch.
11. Hardware projects (P1, P3): never send motor commands unless the human has confirmed the robot is clear and powered correctly. Label every power supply; SO-101 leader and follower may use different servo voltages.
12. Don't start a new task for a human who has more than 5 open PRs in this repo; finish or close the old ones first.

## 3. Branches and pull requests

- Branch name: `<initials>/<type>/<short-desc>`, for example `mm/feat/vlm-judge`, `zp/feat/clips`, `sp/fix/odom-drift`.
- One issue per PR, small PRs (aim under about 400 changed lines, excluding generated files).
- PR description: what, why, how it was tested, results with W&B run IDs or `results/` file paths, screenshots or GIFs for anything visual.
- The PR is opened by the workstream owner from their own GitHub account. Claude Code may open it with `gh` only when the gh account logged in is that owner's; otherwise it prepares the title and body for the owner to paste on github.com.
- Merge rules: CI green, 1 approval from a human other than the author (from their own GitHub account), "Rebase and merge" so every commit keeps its real author in `main`'s history, delete the branch. Claude Code never approves a PR.
  - Review window: a requested reviewer has 48 hours; after that the author asks another teammate or the backup.
  - Merge window: the lead merges within 48 hours of approval; after that the backup merges.
- Exception, P2 (`robot-demo-qc`, decision D17): use "Create a merge commit" instead. It keeps every commit's SHA and real author, so stacked PRs need no rebase after a merge and approvals stay valid. Never squash. Retarget the next PR to `main` before deleting a merged branch.
- `main` is protected: no direct pushes, required review, required CI.

## 4. Commits

Format (Conventional Commits):
```
<type>(<scope>): <imperative summary, max 72 chars>

<what changed and why; for experiments: run IDs, seed, config path>

Refs: #<issue number>
```
Types: `feat`, `fix`, `exp` (experiment run or config), `data` (dataset scripts, not data files), `test`, `docs`, `refactor`, `chore`, `paper`.

- All work happens on Mayuresh's machine, so the commit author must be set per commit to the human who actually did the work: `git commit --author="Name <email>"`. The committer stays the machine's default; author = who did the work, committer = whose machine.
- Pair work: the author is the human who drove. Other humans who actively contributed are credited in `CONTRIBUTIONS.md`.
- Never author a commit as a human who did not do that work, and never "balance" commits between people. If MM does part of another person's workstream, MM is the author and `CONTRIBUTIONS.md` says so.
- Never ask for, store or type another person's password, token or SSH key. Never change global git config or the gh login unless the human asks.
- No `Co-Authored-By`, `Generated with` or similar tool-attribution lines in commits, PR descriptions or files.
- Commit at least 3 times a week per active project, in small steps. Git history is part of the proof that the work happened.

## 5. Experiments and results

- Every result comes from a script in `scripts/` that writes to `results/`. Nobody types numbers into README tables or the paper by hand.
- Every result file records: commit SHA, config path, seed(s), dataset repo ID and revision, W&B run ID, date.
- RL and learning results: at least 3 seeds, report mean and spread. Robot trials: report the number of trials and a confidence interval.
- Decide the evaluation protocol before running experiments and record it in `docs/decisions.md`. Changing it afterwards needs a new entry explaining why.
- W&B run name: `<initials>-<experiment>-s<seed>`.

## 6. Data and large files

- Never commit videos, datasets, model weights or W&B folders. They go to Hugging Face under `<hf-org>`.
- Dataset name: `<hf-org>/<project>_<task>_<variant>`, for example `<hf-org>/so101_cube_to_bowl_clean`.
- Model cards and dataset cards state who recorded or trained them, when, with which commit, and the measured results.

## 7. Interfaces between projects

- P1 → P2: P1 publishes LeRobot-format datasets to `<hf-org>`. P2 scans them with `demo-qc scan <repo_id>`.
- P2 scan CSV schema is fixed (see `robot-demo-qc/README.md`); new columns are only appended at the end.
- P5 and P3 are independent of the others.
- A change to an interface needs a PR reviewed by the lead of every project that uses it.

## 8. Docs every repo keeps

- `docs/STATUS.md`: updated by the lead (or the backup) before the weekly sync (done this week, next week, blockers, risks).
- `docs/handoff.md`: updated at the end of every Claude Code session.
- `docs/decisions.md`: dated entries for every design or evaluation decision.
- `CONTRIBUTIONS.md`: who did what, kept up to date in each PR. Resume bullets and paper authorship are based on this file.
- `README.md` with a "What failed and how I fixed it" section.

## 9. Papers

Paper candidates: P2's judge comparison (workshop paper), and possibly P5. Rules for any paper:

1. Before writing starts, agree authorship order and roles in `paper/AUTHORS.md` (CRediT roles: conceptualization, software, investigation, data curation, writing, review). Default: whoever ran the experiments and wrote the first draft is first author; others are ordered by contribution recorded in `CONTRIBUTIONS.md`. Settle disagreements before submission, not after.
2. Section ownership: whoever ran an experiment writes its section; one other teammate does a full read before submission.
3. Every number in the paper traces to a `results/` file and commit SHA, noted in a comment next to the number in the source.
4. Every citation is checked by a human against the real paper (DOI or arXiv link) before submission. Claude Code must never add a reference it has not been given or verified.
5. Check the venue's policy on AI-assisted writing and code, and disclose as it requires.
6. Advisors or outside co-authors are added only after asking them.

## 10. Honesty rules for resumes and interviews

- Each person claims only the work `CONTRIBUTIONS.md` credits to them. On team projects, say "team of 3; I owned X".
- Each person must be able to explain their own workstream in depth and every other workstream of that project at a high level (what it does, how it connects to theirs).
- Fill in resume numbers only from `results/`. No pre-written findings.
- If Claude Code wrote a part you cannot explain yet, learn it before putting it on a resume.

## 11. Weekly rhythm and unblocking

- One 30-minute sync per week covering all four projects. Before it, each lead (or backup) updates `docs/STATUS.md`.
- Each lead picks next week's issues and assigns them. At the sync each person says how many hours they have that week; tasks are sized to that, not to the plan.
- **3-day rule:** a task with no commit, PR or handoff note for 3 days after it was picked up goes back to the lead, who reassigns it. Credit follows whoever does the work (`CONTRIBUTIONS.md`).
- **WIP cap:** at most 2 active tasks per person across all projects.
- Hardware order: P3 bench work until the SO-101 kit arrives (Dec 14, 2026), then the P1 build until the kit is confirmed working (return window ends Jan 31, 2027), then both.
- Interview prep comes first for anyone with interviews scheduled; projects flex around it.
