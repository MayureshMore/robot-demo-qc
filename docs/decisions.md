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

The repo is private under the `MayureshMore` account. GitHub refused branch protection on
`main` (HTTP 403: it needs GitHub Pro or a public repo). Instead, `.githooks/pre-push` refuses
any push that would update or delete `main`, checking every ref in the push. All work happens on
one machine, so one installed hook covers every person. A pre-commit `pre-push` hook was not used:
pre-commit checks only the first pushable ref and skips refs whose commits are already on the
remote, so `git push origin <branch>:main` would get through.

Limits: `git push --no-verify` skips the hook, and the GitHub web UI can still merge without an
approval or green CI. Required review and required CI stay team rules until the repo gets
branch protection (GitHub Pro, or a public repo).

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

## 2026-11-30 · D16 · Thresholds: D5 confirmed, with the reference rules made explicit (ZP)

_Numbered D16: D12 and D13 are on the judge branches, D14 is the judge-prompt freeze (#32) and D15 the restructure (#41)._

Confirms D5: each threshold is the 95th percentile of its score over a profile's human
reference demos, raised to a floor, and lives only in `configs/thresholds.yaml`. Code has no
default thresholds: a check without its threshold raises instead of guessing.

Reference rules, applied by `demo-qc calibrate`:
- The reference is the human demos (`source == human`) of the dataset being scanned, so the
  same command recalibrates for a new robot or fps (jerk changes with fps, D5).
- Episodes that are evaluated must not set their own thresholds. `--exclude` keeps them out of
  the reference; the ArmnetBench profile excludes the test split of `configs/sample.yaml` (D7).
- `length_z` is calibrated on |z|, since it flags episodes that are too short and too long.
- A check skipped during calibration (`--no-video` skips camera) gets its floor, and the profile
  records which checks were skipped.

Floors (in the YAML) exist because clean demos make some percentiles degenerate: 0 frozen
frames gives p95 = 0, which would flag one frozen sample. Each profile stores its score
distribution (p50/p90/p95/p99/max, n, whether the floor applied), and the per-episode scores go
to `results/calibration/<profile>_scores.csv` with a stamped summary next to it.

Joint limits (#12, #13): from `signal.joint_limits` per joint, never narrower than the data;
joints not listed fall back to the dataset's observed min and max. The YAML lists the SO-100/
SO-101 calibrated range (arm joints -100..100, gripper 0..100), which is what LeRobot writes
for these arms. Without it, each joint's own extremes in the data count as its limits, so a
joint that never comes near its real stop still reads as near-limit at the end of its
travel. The side of a joint the arm rests against is not counted.

Jerk smoothing (#11, raised by SP on #42): positions are smoothed over `signal.jerk_smooth_s`
= 0.1 s before the three derivatives, and the frames the smoothing's edge padding touches are
left out. Three derivatives amplify encoder quantization (about 0.08 units per step in
`lerobot/svla_so101_pickplace`). On synthetic episodes, 0.1 s damps the score of a one-step
rounding but keeps a 4-8 Hz tremor far above it; 0.25 s averaged a 4 Hz tremor away, so it is
too long. On the 50 svla_so101 demos the raw scores sit well above the synthetic quantization
floor and the ranking barely changes with smoothing, so the change is for robustness on noisier
recordings; the thresholds were recalibrated with it.

Joint ranges travel with the profile (raised by SP on #44): most scores are normalized by each
joint's p0.5..p99.5 range and the gripper levels, which used to come from whichever episodes
were loaded, so `scan --episodes 0-9` measured on a different scale from the calibration's.
`calibrate` now stores them under the profile's `normalization`, and `scan` uses them when the
dataset's joint names match (it prints which it used). Other joints get a warning and the loaded
episodes' ranges. Calibration never reuses another profile's ranges.
