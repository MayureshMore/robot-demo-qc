# robot-demo-qc

Score every episode in a LeRobot robot-demonstration dataset, flag bad demos, and judge task
success with a vision-language model, then measure that judge against human labels.

![Demo quality report for lerobot/svla_so101_pickplace](docs/report_screenshot.png)

*Sample report: [`examples/svla_so101_pickplace/report.html`](examples/svla_so101_pickplace/report.html)
(50 SO-101 pick-and-place demos, scanned in about 4 seconds).*

## Results so far

**Rule-based checks vs. human evaluation, ArmnetBench v0.1 (all 2,499 episodes).**
ArmnetBench ships a success/failure label from human evaluation for every policy rollout. With
the 400 human teleop demos as the reference set, the joint-data checks alone (no video) separate
failed rollouts from successful ones:

| On 2,099 policy rollouts (1,584 failures) | Failure recall | Failure precision | Fires on |
|---|---|---|---|
| Any rule flag | 89% | 89% | 76% of rollouts |
| Any rule flag except length | 86% | 89% | 73% |
| Re-grasps (extra gripper closes) | 83% | 90% | 70% |
| Length outlier | 60% | 93% | 49% |
| Idle time | 13% | 99% | 10% |
| Jerkiness | 7% | 80% | 7% |
| Joint limits | 4% | 96% | 3% |
| Tracking error | 1% | 71% | 1% |

On the 400 human demos, 20% get at least one flag, mostly an extra gripper close (17%).
Length is partly a leak on this dataset: failed rollouts run to the time limit, while successful
ones were trimmed at the moment of success. The "except length" row is the fairer number.
Full table: [`results/armnet_full/qc.csv`](results/armnet_full/qc.csv).

**VLM judge, four setups on 150 labeled episodes.** The pipeline is built and tested; the runs
are not done yet. See [Running the judge](#running-the-judge). When they are, `demo-qc evaluate`
writes the comparison table to [`results/judge_comparison.md`](results/) and this section gets
the numbers.

## Install

```bash
conda create -n demoqc python=3.12 -y && conda activate demoqc
pip install -e ".[judge,app,plots,dev]"
pytest
```

## Scan a dataset

```bash
demo-qc scan lerobot/svla_so101_pickplace
```

Writes `reports/<repo_id>/qc.csv` (one row per episode, every score) and `report.html` (summary
charts, worst 10 episodes, a thumbnail strip for each flagged episode, and how each check works).

Useful options:

| Option | What it does |
|---|---|
| `--episodes 0-49` | Download and scan only these episodes |
| `--only labels/armnet_150.csv` | Check only these episodes, but compute dataset statistics from all of them |
| `--reference policy_type=teleoperated` | Compute dataset statistics from a trusted subset (human demos) |
| `--no-video` | Don't download videos; stream the frames the camera check needs from the Hub |
| `--skip camera` | Skip a check |
| `--cameras front,top` | Cameras for the camera check |

## The seven checks

Each check is one function in [`demo_qc/checks.py`](demo_qc/checks.py) returning a score, a
severity (score ÷ threshold, so 1 = at threshold for every check) and a flag.

| Check | How it is computed | Flag when | Catches |
|---|---|---|---|
| Idle time | Share of frames where no arm joint moves faster than 3% of its range per second, plus pauses of 1 s or more inside the motion | idle share > 45% or a pause > 3 s | Hesitation, distraction |
| Jerkiness | log10 mean squared jerk (3rd derivative) of range-normalized joint positions | robust z > 3 vs. reference | Shaky, uneven demos |
| Re-grasps | Open-to-closed transitions of the commanded gripper, minus the most common count for the task | 1 or more extra closes | Failed or repeated grasps |
| Length outlier | z-score of episode length within its task | \|z\| > 2.5 | Far too short or long |
| Frozen/dark camera | Pixel change between sampled frames while the arm moved; mean brightness | > 20% of samples frozen or dark | Camera dropouts, lighting |
| Tracking error | Mean \|action[t] − state[t+1]\| as % of joint range | robust z > 3 or > 10% of range | Calibration, motor problems |
| Joint limits | Share of moving frames within 3% of a joint limit, not counting the stop the arm rests on | > 15% of moving frames | Strained poses |

**How thresholds were chosen.** Two kinds:

* *Physical* thresholds, where the unit means the same thing on any robot: seconds of pause,
  grey level 0-255, share of frames. These were set by looking at the SO-101 data (for example,
  the idle speed sits between encoder noise and the slowest deliberate motion).
* *Dataset-relative* thresholds, where raw units depend on the robot and its calibration.
  Joint motion is divided by each joint's range in the dataset, and jerk and tracking error are
  compared to the reference set's median with a robust z-score (median and MAD, so a few bad
  episodes can't move the baseline). On a new robot these adapt automatically; only the
  physical ones need a look, and every one is a field of `QCConfig`.

## Ground truth

`labels/armnet_150.csv` holds 150 ArmnetBench episodes: 30 human teleop demos and 120 policy
rollouts, one success and one failure per (policy, task) cell where possible, across all 7
policies and 8 tasks (79 successes, 71 failures by the dataset's labels).

ArmnetBench already has human-evaluation labels (`success_class`: successful, failure,
suboptimal). They are kept in `dataset_label`. Suboptimal completions count as failures, as in
the dataset's own binary `success` flag. Hand labels go in `hand_label` and `hand_reason`:

```bash
demo-qc label labels/armnet_150.csv --camera front,top
```

The labeling app plays each episode as an animated clip and hides both the dataset label and
the policy name, so they can't anchor the decision. It autosaves to the CSV after every click.
`demo-qc evaluate` reports agreement (and Cohen's kappa) between hand and dataset labels, and
uses hand labels wherever they exist.

## Running the judge

The judge gets the task instruction and frames from the front and top cameras (tiled side by
side, 640 px per view) and returns `success` or `failure` with a confidence and a one-line reason.

| Setup | Frames | Calls per episode |
|---|---|---|
| `last` | last frame | 1 |
| `key3` | first, middle, last | 1 |
| `even8` | 8 evenly spaced | 1 |
| `skeptic` | the same 8; an advocate argues success, a critic argues failure, a judge decides | 3 |

The panel uses the same frames as `even8`, so the comparison isolates what the debate adds.

**Claude API** (needs `ANTHROPIC_API_KEY`):

```bash
demo-qc judge --backend anthropic --setup all --cameras front,top --limit 5   # check cost first
demo-qc judge --backend anthropic --setup all --cameras front,top
```

Defaults to `claude-opus-5-5` at effort `medium` with structured JSON output. Server-side refusal
fallback (`fallbacks: "default"`) is on, so a safety decline is re-run on Anthropic's
recommended fallback model instead of returning no answer.

**Open model on a free Colab GPU** (Qwen-VL): open
[`notebooks/judge_qwen_colab.ipynb`](notebooks/judge_qwen_colab.ipynb), or serve the model with
vLLM and use `--backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct`.

Runs append to `results/judge_runs.jsonl` and are resumable. Then:

```bash
demo-qc evaluate --labels labels/armnet_150.csv --runs results/judge_runs.jsonl --scan results/armnet_150/qc.csv
```

This writes `results/judge_comparison.{md,csv,png}` (accuracy, precision and recall on failures
with bootstrap 95% CIs, cost and time per episode), `judge_errors.csv` (every wrong verdict
with the model's reason), `judge_by_group.csv` (human vs. policy episodes) and `layers.md`
(which failures the rules catch that the VLM misses, and the reverse).

**Why failure is the positive class.** A missed failure is the costly mistake: a bad episode
goes into a training set or inflates a policy's success rate. A false alarm costs a minute of
human review. So the headline metrics are recall and precision on failures, and an episode the
judge can't answer (refusal, unparseable reply) is counted as "failure", meaning it goes to a
human, with the count reported.

## Hugging Face Space

```bash
python space/build_space.py \
  --dataset lerobot/svla_so101_pickplace examples/svla_so101_pickplace/qc.csv --revision - \
  --dataset armnet/armnetbench_v01_lerobot_so101 results/armnet_150/qc.csv --revision main \
  --labels labels/armnet_150.csv --runs results/judge_runs.jsonl
python space/app.py                      # try it locally
huggingface-cli upload <you>/robot-demo-qc space/ . --repo-type space
```

The Space shows precomputed scores and verdicts (it never calls a paid API) and streams key
frames from the Hub.

## What failed and how I fixed it

1. **LeRobot refused to load ArmnetBench.** LeRobot picks a revision from the repo's version
   tags; ArmnetBench tags releases `v1.0`, which LeRobot reads as an incompatible codebase
   version and raises from inside its compatibility error. The loader now retries on `main`
   when the version-tag check fails.
2. **The joint-limit check flagged all 50 clean SO-101 demos.** The SO-101 home pose rests
   folded against the shoulder and elbow hard stops (about −99 and +99), so every episode
   "spent time at a limit". The check now ignores the stop each joint rests on; after the fix,
   6 of 50 are flagged, all for the wrist pushed to the end of its range.
3. **Re-grasps were counted wrong on normal demos.** A pick-and-place closes the gripper twice
   (grasp, then back to rest after release), but the release opening is small and brief, so
   the first hysteresis threshold missed it and 7 clean demos looked like re-grasps. A sweep of
   threshold pairs on the 50 demos moved the "open" level down until 48 of 50 showed the
   expected two closes.
4. **Jerk and tracking error never fired on ArmnetBench.** The baseline mixed seven policies and
   human demos, so the spread was wide and nothing looked unusual. Statistics can now come from
   a reference subset (`--reference policy_type=teleoperated`): policy rollouts are judged
   against human behaviour.
5. **ArmnetBench video is about 13 GB per camera.** The judge needs a handful of frames per
   episode, so the loader opens Hub videos through `HfFileSystem` and decodes with PyAV using
   HTTP range reads: three frames from a 112 MB file cost about 5 MB and 0.4 s each.
6. **Tiled camera views were too small to judge.** Two 1024-px cameras side by side, shrunk to
   768 px in total, left about 380 px per view, too little to tell which tool is missing from
   a toolbox. The size limit now applies per view.
7. **Episode length leaks the label on ArmnetBench.** Failures run to the time limit and
   successes were trimmed at completion, so length alone catches 60% of failures at 93%
   precision. Results are reported with and without it.
8. **OpenCV and PyAV ship duplicate FFmpeg libraries on macOS**, which prints class-collision
   warnings and can crash. The core code uses PyAV and Pillow only.

## Scaling to 10,000 episodes a day

* **Rules first, everywhere.** The joint-data checks run at hundreds of episodes per second on
  one CPU (all 2,499 ArmnetBench episodes in under 2 s after loading). The camera check samples
  a few frames per camera.
* **VLM where it pays.** Send every rule-flagged episode plus a random sample of clean ones to
  the judge, and use the cheapest setup whose failure recall holds up on the labeled set. At
  scale, use the Message Batches API (half price, results within 24 h).
* **Range reads, not downloads.** Frames stream from object storage; nothing downloads whole
  video files.
* **Watch drift.** Recompute the reference statistics per robot and per week, and keep
  re-checking a labeled sample so threshold or model drift shows up as a number.

## Repo layout

```
demo_qc/
  load.py       LeRobotDataset loading; frame decoding from packed MP4s (local or streamed)
  checks.py     one function per rule-based check; dataset context; scan
  report.py     CSV + self-contained HTML report
  judge.py      VLM judge, four setups, Claude / OpenAI-compatible / local Qwen / mock backends
  labels.py     stratified sample for hand labeling; blind labeling app
  evaluate.py   metrics with bootstrap CIs, rules vs. VLM comparison, plots
  cli.py        demo-qc scan | sample-labels | label | judge | evaluate
labels/armnet_150.csv      episodes to label (+ ArmnetBench labels)
results/                   scans and judge evaluations
examples/                  sample report (SO-101)
space/                     Hugging Face Space app
notebooks/                 Colab notebook for the open-model judge
tests/                     35 tests, no network needed
```

## Data

* [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace): 50 SO-101 pick-and-place demos.
* [`armnet/armnetbench_v01_lerobot_so101`](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101): ArmnetBench v0.1, human teleop plus rollouts from 7 policies on 8 tasks, with human-evaluation labels.
