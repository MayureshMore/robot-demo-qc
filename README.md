# robot-demo-qc

Scan every episode of a LeRobot robot-demo dataset, flag bad demos with rule-based checks, judge
task success with a vision-language model (VLM), measure that judge against operator labels,
and turn every flagged episode into an issue with a video clip and screenshot.

Team of 3 · lead: Mayuresh More · plan: [docs/project-2-plan.md](docs/project-2-plan.md) ·
team rules: [CLAUDE.md](CLAUDE.md) · status: [docs/STATUS.md](docs/STATUS.md)

> Status: team setup. Code lands one workstream PR at a time.

## Workstreams

| Workstream | Owner | Milestones |
|---|---|---|
| Setup, VLM judge, evaluation and statistics, integration | Mayuresh More (@MayureshMore) | M0, M2, M3 |
| Rule-based checks, thresholds, scan CSV and HTML report | Zeel Patel (@zeelpatel2) | M1 |
| Issue log, clips, shift report, Gradio Space | Shradha Pujari (@Shradhapujari) | M4, M5 |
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

## Rule checks and the scan report (M1, Zeel Patel)

Seven checks score every episode from its joint data and video. Each one gives a score, a flag
and the episode time of its worst moment (`demo_qc/checks.py`).

| Check | Score | What it catches |
|---|---|---|
| Idle time | share of frames where no arm joint moves, and the longest pause inside the motion | hesitation, pauses over 1 s |
| Jerkiness | log10 mean squared jerk (third derivative) of range-normalized arm joints | shaky, uneven motion |
| Re-grasps | gripper closes beyond the most common count for the task | failed or repeated grasps |
| Length outlier | z-score of episode length within its task | episodes far too short or long |
| Frozen/dark camera | sampled frames that do not change while the arm moves, or are dark | camera dropouts, lighting |
| Tracking error | mean gap between the commanded action and the next measured state, % of joint range | calibration or motor faults |
| Joint limits | share of moving frames with a joint near its limit (not the stop it rests on) | strained poses |

Thresholds are not in code. Each is the 95th percentile of its score on a profile's human demos,
raised to a floor where that percentile is degenerate, kept in `configs/thresholds.yaml`
(decisions D5 and D16). To set thresholds for a new robot or dataset:

```bash
demo-qc calibrate lerobot/svla_so101_pickplace --profile svla_so101 --revision f641879e22172be7e8161d5e6c1503c2d2feb657
```

To scan a dataset and write the scan CSV and the HTML report:

```bash
demo-qc scan lerobot/svla_so101_pickplace --revision f641879e22172be7e8161d5e6c1503c2d2feb657 --html report.html
```

`--sample configs/sample.yaml --split test` scans only the evaluation sample, and `--no-video`
skips the camera check (its columns stay empty). The report shows episodes flagged per check,
the 10 worst episodes and, for each, six frames with the worst moment outlined. Example:
[examples/svla_so101_pickplace/report.html](examples/svla_so101_pickplace/report.html).

A p95 rule flags about 5% of the reference demos per check by construction, so flags on human
demos are expected, not errors.

**Caveat on ArmnetBench: the length check is confounded.** ArmnetBench trims successful and
suboptimal episodes at the end but not failures (D1). So `length` flags failures partly because
of how the dataset was cut, not because of the demo. The evaluation therefore reports "any rule
flag" and "any flag except length" separately.

**The camera check is off in the ArmnetBench scans.** Streaming the videos from the Hub stalled
twice, so `scripts/scan_armnet.py` runs without it by default and the camera columns of
`results/scan/armnet__armnetbench_v01_lerobot_so101/` are empty. The rules side of the
evaluation on ArmnetBench is therefore six checks, not seven. `--sample-video` reruns the sample
with the camera check.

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
ln -sf ../../.githooks/pre-push .git/hooks/pre-push
```

The second command installs a guard that refuses any push to `main`; `main` changes only through
a reviewed pull request (decision D10).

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
- **M1 (ZP): every joint looked "near its limit".** With no limits configured, the joint-limit
  check used each joint's own extremes in the data as its limits, so ordinary motion at the end
  of a joint's travel counted as strained. Fix: the SO-100/SO-101 calibrated range (arm joints
  -100..100, gripper 0..100) goes in `configs/thresholds.yaml`; other robots still fall back to
  the data range (D16).
