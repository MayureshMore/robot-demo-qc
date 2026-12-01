# robot-demo-qc

Scan every episode of a LeRobot robot-demo dataset, flag bad demos with rule-based checks, judge
task success with a vision-language model (VLM), measure that judge against operator labels,
and turn every flagged episode into an issue with a video clip and screenshot.

Team of 3 · lead: Shradha Pujari (Mayuresh More until D15) · plan: [docs/project-2-plan.md](docs/project-2-plan.md) ·
team rules: [CLAUDE.md](CLAUDE.md) · status: [docs/STATUS.md](docs/STATUS.md)

> Status: team setup. Code lands one workstream PR at a time.

## Workstreams

Owners since decision D15 ([docs/decisions.md](docs/decisions.md)). Work done before D15 stays
credited to whoever did it ([CONTRIBUTIONS.md](CONTRIBUTIONS.md)).

| Workstream | Owner | Milestones |
|---|---|---|
| Rule-based checks, thresholds, scan CSV and HTML report | Shradha Pujari (@Shradhapujari) | M1 |
| Evaluation results, judge error analysis, integration run and P1 hand-off | Shradha Pujari (@Shradhapujari) | M3 |
| Issue log, clips, shift report, Gradio Space | Shradha Pujari (@Shradhapujari) | M4, M5 |
| Setup, loader, VLM judge and judge runs, metrics, evaluation code (built; upkeep and reviews) | Mayuresh More (@MayureshMore) | M0, M2 |
| Reviews | Zeel Patel (@zeelpatel2) | |
| 50 own labels (shared) | all three, independently | M2 |

## Scan CSV schema (interface contract)

One row per episode. The columns below are fixed, in this order. New columns are only appended
at the end. Project 1's datasets are scanned against this contract (`demo-qc scan <repo_id>`).
Exact units and value sets are pinned in the interfaces PR.

| # | Column | Meaning |
|---|---|---|
| 1 | `dataset` | Hugging Face dataset repo id |
| 2 | `episode_index` | Episode index in the dataset |
| 3 | `task` | Task text of the episode |
| 4 | `source` | `human` or `policy:<name>` |
| 5 | `length_s` | Episode length in seconds |
| 6 | `idle_share` | Share of frames with joint speed below the idle threshold |
| 7 | `idle_max_pause_s` | Longest idle pause in seconds |
| 8 | `jerk` | Jerkiness score of joint positions (mean squared jerk) |
| 9 | `regrasps` | Gripper close/open cycles |
| 10 | `length_z` | z-score of episode length within its task |
| 11 | `camera_frozen` | Frozen-camera score (frame-to-frame difference near zero) |
| 12 | `camera_dark` | Dark-camera score (low brightness) |
| 13 | `tracking_err` | Commanded action vs. next measured state |
| 14 | `joint_limit_share` | Share of time near joint limits |
| 15 | `flags` | Semicolon-separated names of the checks that flagged |
| 16 | `worst_t_sec` | Episode-relative time of the worst moment, in seconds |
| 17 | `judge_setup` | Judge setup that produced the verdict; empty if not judged |
| 18 | `judge_verdict` | Judge verdict; empty if not judged |
| 19 | `judge_reason` | Judge's short reason; empty if not judged |
| 20 | `label` | Operator label, if the dataset has one |
| 21 | `scanned_at` | When the row was written |
| 22 | `tool_commit` | Git commit of the tool that wrote the row |

## Labeling your 50 episodes

All three of us label the same 50 episodes from the test split, independently (D7). The app
shows the task and the front and top camera views; it never shows the operator label, the policy
or whether the episode is a human demo.

```bash
pip install -e ".[lerobot,app]"
```

```bash
demo-qc label --labeler <your initials>
```

It opens at `http://localhost:7860`, saves each label to `labels/own_50_<initials>.csv` at once,
and starts again at your first unlabeled episode. Don't open or share anyone else's label file
until all three are done.

## Results

Every table here is copied from `results/` by a script. Nobody types numbers into this file.

### Judge setups on the test split
<!-- results:eval_judge -->
_Not generated yet._
<!-- /results:eval_judge -->

### Rule checks as a failure detector
<!-- results:rule_layer_full -->
_Not generated yet._
<!-- /results:rule_layer_full -->

### Own labels vs. operator labels
<!-- results:eval_own_labels -->
_Not generated yet._
<!-- /results:eval_own_labels -->

## Development

Python 3.12+.

```bash
pip install -e ".[dev]"
```

To open real datasets, add LeRobot (it pulls in PyTorch):

```bash
pip install -e ".[dev,lerobot]"
```

```bash
pre-commit install
```

```bash
cp .githooks/pre-push .git/hooks/pre-push
```

The last command installs a guard that refuses any push to `main`; `main` changes only through
a reviewed pull request (decision D10). It works on any OS, including Git Bash on Windows. Copy it
again when `.githooks/pre-push` changes. Don't set `core.hooksPath` instead: pre-commit refuses to
install its hooks while it is set.

```bash
pre-commit run --all-files
```

```bash
pytest -q
```

Tests that download real datasets are skipped unless asked for:

```bash
pytest -q --run-network
```

API keys go in a `.env` file at the repo root (git-ignored; names in `.env.example`); `demo-qc`
reads it. Never put a key on a command line.

Branches, commit format, authorship and PR rules are in [CLAUDE.md](CLAUDE.md). Who did what is
in [CONTRIBUTIONS.md](CONTRIBUTIONS.md). Decisions are in [docs/decisions.md](docs/decisions.md).

## What failed and how I fixed it

Each owner adds entries for their own workstream.

- **M0 (MM): LeRobot refused to open ArmnetBench.** LeRobot 0.7 resolves a revision from the
  repo's version tags, and ArmnetBench's tags make that check raise. Fix: pass an explicit
  revision, and pin the evaluation sample to one commit (D4).
- **M0 (MM): no `ffmpeg` on the machine for AV1 video.** PyAV's bundled FFmpeg has an AV1
  decoder (`libdav1d`) and H.264 encoders, so all decoding and clip encoding goes through PyAV
  and nothing shells out to `ffmpeg` (D3).
- **M0 (MM): frame times were wrong in packed videos.** LeRobot v3.0 packs many episodes into one
  MP4 per camera, so episode time 0 is not file time 0. Fix: add the episode's
  `from_timestamp` in one place, the video reader, and give every caller episode-relative
  times (D3).
