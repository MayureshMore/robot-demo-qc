# Decisions

Newest last. Each entry: what was decided, why, and what it rules out.

## 2026-11-29 · D1 · Where the success label lives (M0)

ArmnetBench v0.1 (`armnet/armnetbench_v01_lerobot_so101`) stores the operator label **per
episode** in `meta/episodes/chunk-000/file-000.parquet`:

| Column | Values | Notes |
|---|---|---|
| `success_class` | `successful` / `failure` / `suboptimal` | Three-way operator label. 915 / 1,532 / 52 over 2,499 episodes. |
| `success` | 1 / 0 | 1 only for `successful`; **suboptimal is 0**. |
| `policy_type` | `teleoperated`, `act`, `diffusion`, `smolvla`, `pi0`, `pi0.5`, `grootn1.7`, `molmoact2` | 400 teleoperated episodes, all `successful`. |
| `policy_repo_id` | HF model repo | Empty for teleop. |

Per frame, `next.reward` is 1.0 on the last kept frame of a strict success and `next.done`
marks the last frame. Evaluation code reads `success_class` only.

Two dataset facts that matter for evaluation:

* Successful and suboptimal episodes were **end-trimmed** at a labelled success time;
  failures were not. Failures therefore run longer, so the length check partly encodes the
  label on this dataset (see D6).
* Teleop episodes are always `successful` by construction.

## 2026-11-29 · D2 · How "suboptimal" is treated

Reported both ways, never silently merged:

1. `suboptimal_as_success`: suboptimal completions count as success (the task got done).
2. `suboptimal_excluded`: suboptimal episodes are dropped from the metric.

The dataset's own binary `success` column (suboptimal = 0) is not used as ground truth.

## 2026-11-29 · D3 · AV1 decoding and episode offsets (M0)

* There is no system `ffmpeg` on the dev machine. PyAV 15.1 ships FFmpeg with `libdav1d`
  (AV1 decode) and `libx264` / `h264_videotoolbox` / `libopenh264` (H.264 encode), so all
  decoding and clip encoding goes through PyAV. Nothing shells out to `ffmpeg`.
* LeRobot v3.0 packs many episodes into one MP4 per camera. Each episode's row in
  `meta/episodes` has `videos/<camera>/from_timestamp` and `to_timestamp`; a frame at episode
  time `t` is at file time `from_timestamp + t`. `VideoSource` adds the offset in one place;
  every caller uses episode-relative times.
* Verified in the prototype (tests on `mm/chore/prototype-snapshot`):
  `tests/test_load_report.py::test_frames_use_episode_offset_in_packed_file` packs
  two episodes into one file (each frame's grey level encodes its index) and checks that
  episode 1 at t = 0 returns global frame 20, not frame 0. `test_clip_is_h264_and_starts_at_episode_offset`
  does the same for clips. On the real dataset, seeking to episode 1500's start (153.55 s
  into `file-076.mp4`) returned the frame at 153.55 s.
* Videos are ~13 GB per camera, so frames are read from the Hub with HTTP range requests
  (`HfFileSystem` + PyAV): 3 frames from a 112 MB file cost ~5 MB.

## 2026-11-29 · D4 · LeRobot version check vs. ArmnetBench tags

LeRobot 0.7 resolves a revision from the repo's version tags. ArmnetBench's tags (`v1.0`,
`preview`) make that check raise. The loader passes an explicit revision; the evaluation
sample pins the commit `1db69c82b589c7172ee31a6b8f7ef58d1fc2c663` (main on 2026-11-29) so
results stay reproducible if the dataset changes.

## 2026-11-29 · D5 · Thresholds are percentiles of human demos, kept in YAML

_Proposed in the prototype. Owner of M1 (ZP) confirms or replaces it in a new entry._

Each threshold is the 95th percentile of that score on a profile's human reference demos
(`demo-qc calibrate`), raised to a floor where the percentile is degenerate (clean demos have
0 frozen frames, so p95 = 0 would flag any single frozen sample). Rule, floors, signal settings
and calibrated profiles live in `configs/thresholds.yaml`; no threshold is in code.

Profiles: `svla_so101` (50 demos of `lerobot/svla_so101_pickplace`, 30 fps) and
`armnet_teleop` (400 teleop episodes of ArmnetBench, 20 fps). Jerk is fps-sensitive (finite
differences amplify noise differently at 20 and 30 fps), so a dataset is scanned with the
profile calibrated on its own human demos; `scan` picks it automatically by repo id.

By construction a p95 rule flags about 5% of human demos per check, and up to about 30%
with at least one of seven flags. That is the price of a rule anyone can re-derive.

## 2026-11-29 · D6 · Failure is the positive class; accuracy is not headlined

Missing a failure (a bad episode in a training set, an inflated policy success rate) costs
more than a false alarm (a minute of review). Headline: failure recall, then failure
precision and balanced accuracy, each with a 95% bootstrap CI and the confusion matrix.
Plain accuracy is written to the CSVs only. Setups are compared with a paired bootstrap on
the same episodes, and called different only when the CI of the difference excludes 0.
A judge non-answer counts as "failure" (it goes to a human).

Length-outlier results on ArmnetBench are reported with the caveat from D1 (trimming).

## 2026-11-29 · D7 · Evaluation sample, split and own labels

`configs/sample.yaml`: 8 tasks × (12 teleop + 12 policy) = 192 episodes, policy episodes
rotating over the 7 policies within each task, seed 0, outcome not used for selection.
25% tune split (stratified by task × human/policy): prompts and thresholds may only be tuned
there. 50 own labels come from the test split; the label files and the labeling app show
neither the operator label nor the policy name.

Drawn 2026-11-30 with `demo-qc sample` (#4) and committed in `configs/sample.yaml`: 192 episodes,
every task 12 teleop + 12 policy covering all 7 policies, 48 tune / 144 test, 50 own-label
episodes. Running `demo-qc sample` again checks that the file is unchanged.

Amended 2026-11-29 (team kickoff): all three team members label the same 50 episodes
independently, one file each (`labels/own_50_<initials>.csv`). Agreement is measured between
the three of us and between each of us and the operators.

## 2026-11-29 · D8 · Issue log integrity

_Proposed in the prototype. Owner of M4 (SP) confirms or replaces it in a new entry._

SQLite via `sqlite3`. A row is inserted only after its clip and screenshot exist and are
non-empty; both are written to a `.partial` name and renamed into place, so a crash cannot
leave a half-written file under a final name. Rule/judge issues are unique per
(dataset, episode, type, source), so re-drafting is idempotent. `demo-qc issues check`
lists issues whose files have gone missing.

## 2026-11-29 · D9 · Team split and the prototype

The project is split into three workstreams (CLAUDE.md section 1): MM owns setup, the VLM judge,
evaluation and integration (M0, M2, M3); ZP owns rule checks, thresholds, the scan CSV and the
HTML report (M1); SP owns the issue log, clips, the shift report and the Gradio Space (M4, M5).

A prototype of every module was written by MM before the split. It is kept on the unmerged
branch `mm/chore/prototype-snapshot` and is never merged as a whole. MM carries forward only
MM's parts. ZP and SP design their own workstreams and may reuse prototype code, recorded in
`CONTRIBUTIONS.md`. `main` starts from an empty root commit, so every line on it arrives
through a reviewed PR by its real author.

Proposed for `docs/plan.md` (not yet agreed): the shift report moves out of `report.py` into
its own module `shift.py`, so ZP and SP never edit the same file.

## 2026-11-29 · D10 · Protecting `main` without GitHub branch protection

_Partly superseded on 2026-11-30: the repo is public and `main` now has GitHub branch protection.
See the amendment at the end of this entry. The local hook stays as a second guard._

The repo is private under the `MayureshMore` account. GitHub refused branch protection on
`main` (HTTP 403: it needs GitHub Pro or a public repo). Instead, `.githooks/pre-push` refuses
any push that would update or delete `main`, checking every ref in the push. All work happens on
one machine, so one installed hook covers every person. A pre-commit `pre-push` hook was not used:
pre-commit checks only the first pushable ref and skips refs whose commits are already on the
remote, so `git push origin <branch>:main` would get through.

Limits: `git push --no-verify` skips the hook, and the GitHub web UI can still merge without an
approval or green CI. Required review and required CI stay team rules until the repo gets
branch protection (GitHub Pro, or a public repo).

Amended 2026-11-30: MM made the repo public, and `main` now has GitHub branch protection: a pull
request with 1 approval (stale approvals dismissed), the three CI checks (`Lint and format`,
`Secret scan`, `Tests`) passing, rules applied to admins, no force-push, no deletion. The local
pre-push hook stays as a second guard on this machine.

## 2026-11-30 · D11 · LeRobot is optional; CI runs without PyTorch

Decides plan section 5, item 4. Only opening a dataset needs LeRobot (`DemoDataset`,
`open_video_source`), and LeRobot 0.7.0 requires PyTorch and torchvision. The video reader
(`demo_qc.video.PackedVideo`) needs only PyAV and `huggingface_hub`. So the core install pins
numpy, pandas, PyAV and `huggingface_hub`; `pip install -e ".[lerobot]"` adds LeRobot.

CI installs the core and dev dependencies only. It tests the video reader on a packed MP4 it
writes itself and the episode slicing on synthetic arrays (`DemoDataset.from_arrays`). Loading
real datasets is a `network` test (`pytest --run-network`), run locally before merging a change
to the loader, at pinned commits: `lerobot/svla_so101_pickplace@f641879e`,
`armnet/armnetbench_v01_lerobot_so101@1db69c82`.

What this rules out: a CI failure when LeRobot's API changes. The pin on 0.7.0 and the network
test cover that.

## 2026-11-30 · D12 · How judge runs count answers, errors and money

Decided before any judge run (#6), so the M3 numbers cannot shape it.

* One record per (episode, setup, model) in `results/judge/<dataset>/runs.jsonl` (I4). A refusal
  or an unparseable reply is an answer: no verdict, scored as failure (D6), never redone. A
  network or frame error is not an answer: the next run retries it, and evaluation reads the last
  record per key.
* A reply that is not JSON counts only when it names exactly one class (`success`/`succeeded`
  or `failure`/`failed`); naming both, or neither, makes it an unparseable reply. Added on
  2026-12-02 after ZP's review of #30. Every record of the test run (#32) has a JSON verdict with
  a confidence, so no result depends on this.
* No server-side refusal fallback. It would let a different model answer inside the same call,
  and the comparison must know which model gave each verdict. `served_by` records the model the
  provider reports.
* A paid backend does not start without `--max-usd`. Cost comes from the token counts the
  provider returns times per-token prices; built-in prices are those in the Claude API reference
  on 2026-11-30, any other model needs `--price-in/--price-out`. Cache tokens are priced as input,
  which overstates cost slightly and keeps the cap on the safe side. Spend already in the file
  counts; the cap can be passed by at most the episodes in flight (`--workers`).
* Prompts are tuned on `split: tune` only; every record carries the hash of the prompt file.

Amended 2026-11-30 (#7): the resume key is (episode, setup, model, prompts_sha). A new version of
the prompts is judged afresh, and earlier versions stay in the file; evaluation uses the frozen
version only. Spend from every version counts toward the cap.

## 2026-11-30 · D13 · Judge model: Qwen2.5-VL 7B in Ollama on MM's Mac

MM has no paid Anthropic key, so the judge runs (#7) use an open vision-language model served
locally, as project-2-plan.md M2 allows ("an open Qwen-VL model").

* Model `qwen2.5vl:7b` from the Ollama library: Ollama ID `5ced39dfa4ba`, 8.3B parameters,
  Q4_K_M quantization, vision capability. Served by Ollama 0.40.19 on MM's MacBook Pro (Apple M3
  Max, 36 GB), reached through the OpenAI-compatible backend at `http://localhost:11434/v1`.
* Context: Ollama loads the model with a 128,000-token context (`ollama ps`; no
  `OLLAMA_CONTEXT_LENGTH` override), so no derived model is needed. The pilot's input tokens
  per call grow with the number of images, which a cut-off context would flatten.
* Sampling: `temperature=0` in each request (the library model's own default is 0.0001);
  `max_tokens=600`. In the pilot a verdict took 40-49 output tokens and the panel's three calls
  208 at most, so 600 leaves room.
* Cost: $0 in API fees; time on MM's Mac is the cost reported (seconds per episode from
  `latency_s`). The run needs no `--max-usd`, and `--count-only` does not apply: the
  OpenAI-compatible backend has no token-counting call.
* Timing: Ollama reuses its work on a request prefix it has just processed. In the pilot the
  skeptic panel took 4.9 s right after `even8` on the same frames, and 29.7 s on a fresh episode.
  So the runs go one setup at a time over all episodes (`--setups last`, then `key3`, `even8`,
  `skeptic`): every request then starts on frames the server has not just seen, and seconds per
  episode are comparable across setups. The panel's three calls share their frames by design;
  that reuse is part of its real cost.
* Every record names the model; a different model or quantization is a different run and is
  never mixed into these results. The Claude backend stays in the code for anyone with a key.

## 2026-11-30 · D14 · Judge prompts frozen at `8bb4ced809cc` for the test run

The judge prompts were tuned on split: tune only (48 episodes: 17 failures, 30 successes, 1
suboptimal). The rule was set before any tune run: keep a revision only if it raises the mean
balanced accuracy of the four setups (failure is the positive class and suboptimal counts as
success, D6); break ties on mean failure recall, and keep the earlier version on an exact tie. At
most two revisions.

* Version 1: `configs/judge_prompts.yaml` as committed in `5a4e073`, prompts_sha `8bb4ced809cc`.
  Balanced accuracy on tune: last 0.72, key3 0.59, even8 0.59, skeptic 0.70 (mean 0.65). Failures
  caught out of 17: 14, 4, 3 and 8. With more frames the model called more failed episodes
  successes. Its reasons claimed end states the frames do not show, and counted an arm still
  holding or moving the object as done. The last frame alone erred the other way and failed some
  successful human demos.
* Revision 1: `configs/judge_prompts_tune_r1.yaml`, prompts_sha `d65ed21bf563`. It asks the model
  to say what the last frame shows before deciding, and to give its reason before the verdict. It
  also says an arm near, holding or moving toward the goal has not finished, while an object at its
  goal counts even with the arm close by. Balanced accuracy on tune: last 0.54, key3 0.72, even8
  0.70, skeptic 0.42 (mean 0.60). It helped key3 and even8 but hurt last and the panel. By the rule
  it is not kept, and no second revision was tried.
* Frozen for the test run (#7) and the report (#9):
  * prompts_sha `8bb4ced809cc`;
  * model `qwen2.5vl:7b` (Ollama ID `5ced39dfa4ba`, Q4_K_M) with `temperature=0` and
    `max_tokens=600`;
  * front and top cameras side by side, each frame's longest side at most 640 px;
  * one setup at a time over all episodes, in the order last, key3, even8, skeptic, with
    `--workers 1` (D13).

  Nothing here changes after this entry. A change needs a new decision and a new run.
* Test run: all 144 episodes of split: test, written to
  `results/judge/armnet__armnetbench_v01_lerobot_so101/runs.jsonl`. Each record's `tool_commit`
  names the commit that added this entry.
* The tune numbers above come from the tune records of both prompt versions in that file.
  `scripts/judge_tune_scores.py` scores them and applies the rule, and writes
  `results/judge/armnet__armnetbench_v01_lerobot_so101/tune_prompts.md`. They are tuning evidence,
  not results. Results are reported in #9, on split: test only.

## 2026-12-01 · D15 · SP leads P2 and takes over MM's remaining work

Proposed by MM, as lead, on 2026-12-01. Revised the same day after ZP's comment on #41: ZP has
M1 built on local `zp/` branches (all seven checks, `demo-qc calibrate`, `demo-qc scan`,
`scripts/scan_armnet.py` and the HTML report, as ZP reported; not pushed yet), so M1 stays with
ZP. It takes effect when ZP and SP approve the PR that adds this entry. Until then D9 and the
plan stand. It replaces the split in D9 for MM's work not done yet.

* **Lead:** SP. SP owns the scope, the entries in this file, merges, and `docs/STATUS.md` before
  the weekly sync.
* **From MM to SP:**
  * `attach_judge` (I4), which ZP's `scan` (#14) calls. ZP and SP settle on #14 whether ZP's
    branch already covers it.
  * the evaluation results T8 (#9): running the report on ZP's scan and the three label files,
    interpreting it, and the README results. The report code on #33 stays MM's.
  * the integration run and P1 hand-off T9 (#10);
  * new judge experiments, as new issues: an error analysis of the judge on the test split, and
    a second judge model. The second model runs on SP's own laptop (MM, on #41). Its decision
    entry names the machine, and its seconds per episode are not compared with the first run's
    on MM's Mac (D13); the accuracy numbers are. If SP's laptop cannot run it, SP plans the run
    (model, settings, decision entry, command) and MM runs it on his Mac. `CONTRIBUTIONS.md`
    then credits the plan and analysis to SP and the run to MM, and the timings are comparable
    with D13.
* **Paper:** SP writes the first draft of the judge-comparison paper and runs the analyses it
  needs. The author order is agreed in `paper/AUTHORS.md` before writing starts (CLAUDE.md
  section 9).
* **SP keeps** T15–T20 (#16–#21). Plan section 5, item 6 (issue severity across checks) is
  settled by SP and ZP together, since it joins ZP's check scores to SP's issue log. SP decides
  as lead if they disagree.
* **ZP keeps** M1: T10–T14 (#11–#15). What was agreed on #26 still holds: `CHECK_COLUMNS` and
  `CHECK_TIME_COLUMNS` in `schema.py`, and second columns passed through `details`. ZP also does
  ZP's 50 labels (#23) and reviews.
* **MM keeps** the code MM wrote (T1–T7 and the T8 code): fixes from reviews, questions about
  it, and reviews of SP's and ZP's PRs. MM still does MM's 50 labels (#22).

Credit stays with whoever did the work (`CONTRIBUTIONS.md`, CLAUDE.md section 10).

This is an exception to CLAUDE.md section 1 for P2: MM no longer owns a build workstream. MM's P2
work is upkeep of finished code and reviews.

Risks:
* SP leads P2 and P3, and P3 has the rover hardware, which only SP can work on. With the cap of
  two active workstreams (CLAUDE.md section 11), SP's P1 work (trial protocol, scoring) and P5
  work (shared evaluation script, compute accounting, plots) wait while P2 and P3 are active,
  unless the P1 lead (ZP) and the P5 lead (MM) reassign them. Open, raised by SP on #41: ZP for
  P1 and MM for P5 settle at the weekly sync whether that work waits or is reassigned, and the
  answer is added here.
* P5 starts after P2's M3 (CLAUDE.md section 1). M3's results now wait on SP's evaluation run,
  after ZP's scan and the three label files.
* SP does the M3 results, M4 and M5 in turn, so the plan's weeks no longer hold. SP sets new
  dates as lead.
* MM or ZP reviews SP's PRs; MM or SP reviews ZP's.

## 2026-12-02 · D17 · P2 merges pull requests with merge commits

Decided by MM, as lead, on 2026-12-02. For this repo it replaces "Rebase and merge" in CLAUDE.md
section 3; ZP and SP review it on its PR. (D16 is ZP's thresholds entry on #44.)

Why: "Rebase and merge" gives every merged commit a new SHA. In a stack, each merge then forces a
rebase of every PR above it, MM's, ZP's and SP's, and `main`'s stale-review rule resets the next
PR's approval once it moves onto `main`. That is how #26 lost ZP's approval. New SHAs also break
the `tool_commit` that results cite, which is why the `prov/<sha>` tags exist.

"Create a merge commit" keeps every commit as it is: same SHA, same author and committer. So:
* every line in `main` still shows who wrote it, which was the point of the rebase rule;
* merging a PR does not change the PR above it, so nobody rebases and approvals stay valid;
* the `tool_commit` SHAs in `results/` stay on `main`.

How: merge in stack order with "Create a merge commit". Before deleting a merged branch,
retarget the next PR to `main` (CLAUDE.md section 3). Never squash: it would credit a whole PR
to one author. A PR that conflicts with `main` gets `main` merged into it, not a rebase.

Cost: `main`'s history is not linear; `git log --first-parent main` shows one line per PR. The
`prov/<sha>` tags stay; they are harmless. Other repos keep CLAUDE.md's rule unless their lead
decides otherwise.
