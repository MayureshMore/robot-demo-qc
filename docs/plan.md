# Plan: robot-demo-qc (P2)

Status: **approved by MM on 2026-11-29; issues created** (#2–#24). ZP and SP confirm the
interfaces when they review T1 (#2). The scope and milestones come from [project-2-plan.md](project-2-plan.md);
this file adds the order, the interfaces between workstreams, and the issue list.
Updated on 2026-12-01 after SP's review of #25: I3–I6 and the test fixtures now match the code
on the open PRs, and sections 4 and 5 are current.

**Owners changed by D15 (2026-12-01):** SP is the lead and takes over MM's remaining work. ZP
keeps M1. Work done before D15 stays credited to whoever did it. The owners in sections 2 and 3
are updated to match.

| Workstream | Owner | Milestones | Branch prefix |
|---|---|---|---|
| Rule-based checks, thresholds, scan CSV and HTML report | ZP | M1 | `zp/` |
| Evaluation results, judge error analysis, second judge model, integration (from MM) | SP | M3 | `sp/` |
| Issue log, clips, shift report, Gradio Space | SP | M4, M5 | `sp/` |
| Paper: first draft | SP | after M3 | `sp/` |
| Setup, loader, VLM judge and judge runs, metrics, evaluation code (built; upkeep) | MM | M0, M2 | `mm/` |
| Reviews | MM for both; ZP for SP's; SP for ZP's | | |
| 50 own labels | all three, independently | M2 | per person |

## 1. Milestones, weeks and dependencies

The interfaces (section 2) let the three workstreams run in parallel instead of in the
original day order: SP builds the issue log and clips against test fixtures while ZP builds
the checks and MM builds the judge. Weeks are rough.

| Week | MM | ZP | SP |
|---|---|---|---|
| 1 (Nov 30 – Dec 6) | Interfaces PR (T1), loader (T2), sample (T3), labeling app (T4) | Review T1; joint-data checks (T10) | Review T1; issue log (T15), clips (T16) |
| 2 (Dec 7 – 13) | Judge (T5), metrics (T7), judge runs (T6) | Camera, tracking, limit checks (T11), thresholds (T12), scan (T13) | Drafts from scans (T17), shift report (T18) |
| 3 (Dec 14 – 20) | Evaluation report (T8), integration run (T9) | HTML report (T14) | Gradio app (T19), Space, README GIF and video (T20) |

Each of the three labels 50 episodes (T21–T23) as soon as the labeling app (T4) is merged,
alongside their own workstream.

Cross-workstream dependencies:
- Everything waits on the interfaces PR (T1).
- Real-data checks (ZP), real clips (SP) and the sample (MM) wait on the loader (T2).
- The evaluation report (T8) waits on the judge runs (T6), the scan of the sample (T13) and
  all three label files (T21–T23).
- Issue drafts from real scans wait on T13. Until then SP works from the fixture scan CSV.
- The app's real data (T19) waits on T13 and T6. The README results wait on T8.
- Outside this repo: scanning Project 1's datasets waits on P1 publishing them. P2 needs no
  hardware.

## 2. Interfaces between workstreams

These are agreed first and land in the first PR after setup (T1, `mm/feat/interfaces`). T1
adds types, schemas, stubs and test fixtures only, with no check, judge or issue logic. ZP
and SP review it. After it merges, a change to any interface needs a review from every owner
who uses it. Names below are proposals; T1 is where they get fixed.

### I1 · Episode and video (owner MM, `demo_qc/load.py`; used by ZP and SP)

```python
@dataclass
class Episode:
    index: int
    task: str
    fps: float
    timestamps: np.ndarray  # (T,) seconds from the start of the episode
    state: np.ndarray  # (T, D) measured joint positions
    action: np.ndarray  # (T, D) commanded joint positions
    joint_names: list[str]
    camera_keys: list[str]
    info: dict  # success_class, policy_type, policy_repo_id when the dataset has them
    video: "VideoSource | None"


class VideoSource(Protocol):
    def frames(
        self, ep_index: int, camera: str, times: Sequence[float], max_side: int | None = None
    ) -> list[np.ndarray]: ...
    def iter_range(
        self, ep_index: int, camera: str, t_start: float, t_end: float, max_side: int | None = None
    ) -> Iterator[tuple[float, np.ndarray]]: ...
```

- Every time is episode-relative seconds. Frames are RGB `uint8`, `H × W × 3`.
- Only `VideoSource` adds the packed-file offset (`from_timestamp`, D3). No caller adds it.
- T1 ships `VideoSource` as a protocol plus an in-memory fake for tests; T2 ships the real
  PyAV + Hub implementation.

### I2 · Check result (type in `demo_qc/schema.py`; computed in `demo_qc/checks.py`, owner ZP; used by SP and MM)

```python
@dataclass
class CheckResult:
    name: str  # idle | jerk | regrasp | length | camera | tracking | limits
    column: str  # scan CSV column that holds `score`
    score: float
    flagged: bool
    t_sec: float  # worst moment, episode-relative; NaN if there is none
    details: dict


def run_checks(ep: Episode, ctx: DatasetContext, cfg: QCConfig) -> dict[str, CheckResult]: ...
```

- `camera` fills two scan columns (`camera_frozen`, `camera_dark`). ZP may split it in T1.
- Thresholds live in `configs/thresholds.yaml`, never in code (D5, ZP to confirm).

### I3 · Scan CSV (writer ZP; contract in `demo_qc/schema.py`, owned by all three)

Decided in T1 (#2): every shared type (`CheckResult`, `Draft`) and every file contract lives in
`demo_qc/schema.py`, so `checks.py` and `issues.py` each keep a single owner.

- The 22 columns in the README, in that order. Extra columns go after column 22 only, for
  example `<check>_flag` and `n_flags`. Readers select columns by name.
- `worst_t_sec` is one time per episode. Per-check times `t_idle` … `t_limits` follow after
  column 22, in `CHECK_NAMES` order, NaN when a check has no single moment. ZP adds them in
  T10 (#11) as `CHECK_TIME_COLUMNS` in `schema.py`, next to `CHECK_COLUMNS` (score column
  first, then the check's extra columns).
- `flags`: check names joined by `;` in the I2 order; empty string when nothing flagged.
- `label`: the operator's `success_class` (`successful`, `failure`, `suboptimal`) or empty.
- `judge_setup`, `judge_verdict`, `judge_reason`: empty unless `scan` is given judge runs (I4).
- `scanned_at`: ISO 8601 UTC. `tool_commit`: short git SHA, with `+dirty` for uncommitted code.
- `schema.py` provides `SCAN_COLUMNS`, `validate_scan(df)` (raises on a missing or moved
  column), `read_scan(path)` and `write_scan(df, path)` (writes `.partial`, then renames).

### I4 · Judge runs (owner MM, `results/judge/<dataset-slug>/runs.jsonl`; used by SP and ZP)

One JSON object per line per attempt, append-only. The key is (episode, setup, model,
`prompts_sha`); readers take the last record per key:

`dataset, revision, episode_index, setup, backend, model, verdict, confidence, reason,
n_calls, n_images, input_tokens, output_tokens, cost_usd, latency_s, error, split,
prompts_sha, tool_commit, created_at`

- `setup` is `last`, `key3`, `even8` or `skeptic`. `split` is `tune` or `test`.
- `verdict` is `success`, `failure` or `null`. Evaluation counts `null` as failure (D6).
- A rerun skips keys that already have a final answer (a verdict, a refusal or an unparseable
  reply). A network or frame error is retried on the next run and appends a new record. A new
  version of `configs/judge_prompts.yaml` (a new `prompts_sha`) is judged afresh.
- SP writes `attach_judge(scan_df, runs_df, setup, model) -> DataFrame` (moved from MM by D15; ZP and SP settle on #14 whether ZP's branch covers it), which ZP's `scan` calls to
  fill the three judge columns.

### I5 · Issue log (owner SP, `demo_qc/issues.py`, `issues.db`; `Draft` type in `demo_qc/schema.py`; used by MM and the app)

- One `issues` table with the columns in project-2-plan.md M4 (D8, SP to confirm).
- `Draft(dataset, episode_index, t_sec, type, severity, source, description)`.
- `drafts_from_scan(scan_df, runs_df | None, setup, model) -> list[Draft]`: one draft per
  flagged check and one per judge failure. A rule draft has `type` = check name and `t_sec` =
  the check's own time (`t_<check>`, I3) if the scan has it, else `worst_t_sec`, else the
  episode's end (`length_s`). A judge draft uses one setup and one model, the last record per
  episode (I4), and `t_sec` = the episode's end.
- Media files: `media/<dataset-slug>/<issue key>.mp4` and `.jpg`. `media/` and `*.db` are
  git-ignored.

### I6 · Clips (owner SP, `demo_qc/clips.py`; used by the issue log and the app)

```python
def clip_window(t_sec: float, duration_s: float, before: float = 5.0, after: float = 5.0) -> tuple[float, float]: ...
def write_clip(
    video: VideoSource,
    ep_index: int,
    camera: str,
    t_start: float,
    t_end: float,
    out_path: Path,
    *,
    codec: str | None = None,  # H.264 by default; tests may pass another encoder
) -> Path: ...
def write_screenshot(video: VideoSource, ep_index: int, camera: str, t_sec: float, out_path: Path) -> Path: ...
```

- H.264 MP4 that browsers play. Written to `.partial`, then renamed.

### I7 · Sample and labels (owner MM; label files owned by each labeler)

- `configs/sample.yaml`: dataset, pinned revision, seed, and every sampled episode with its
  `split` (D7). `scan --split` and `judge --split` read it.
- `labels/own_50_<initials>.csv`: `episode_index, own_label, own_reason, labeler, labeled_at`.
  `own_label` uses the operator classes (`successful`, `failure`, `suboptimal`), so agreement
  compares like with like. The labeling app shows neither the operator label nor the policy.

### I8 · CLI (owner MM, `demo_qc/cli.py`)

Each module registers its own subcommands, so three people never edit one parser:

```python
def register(subparsers: argparse._SubParsersAction) -> None: ...
```

| Subcommands | Module | Owner |
|---|---|---|
| `scan`, `calibrate` | `checks.py` / `report.py` | ZP |
| `sample`, `label`, `judge`, `evaluate` | `labels.py`, `judge.py`, `evaluate.py` | MM |
| `issues draft/list/start/resolve/check`, `report shift`, `app` | `issues.py`, `shift.py`, `app.py` | SP |

### I9 · Results files (owner MM)

Every script in `scripts/` writes `results/<name>.md` and `.csv` whose first line names the
tool commit, config hash, dataset and revision, and seed. `scripts/update_readme.py` copies
sections into the README markers. Nobody types numbers into the README.

### Test fixtures (owner MM, in T1)

`demo_qc/testing.py`: `make_episode(...)` builds synthetic episodes, and `FakeVideo` is an
in-memory `VideoSource` whose frames encode their frame number (`frame_number`).
`tests/fixtures/scan.csv` is a valid scan CSV and `tests/fixtures/runs.jsonl` a valid judge-runs
file. For a real encoded file, `tests/conftest.py` has `packed_video` (added in #38): one MP4
packed like LeRobot v3.0 with two episodes. ZP and SP can test everything without
downloading a dataset.

## 3. Issues

GitHub issue number = T-number + 1: T1 is #2, T10 is #11, T23 is #24 (PR #1 took number 1).
Every issue's acceptance criteria also include tests passing in CI and `CONTRIBUTIONS.md`
updated. Labels: `owner:<initials>`, `ws:<workstream>`, `type:<type>`; plus `blocked` while a
blocker is open.

### MM · `ws:judge-eval` (T8's results and T9 moved to SP by D15; T8's code stays MM's)

| ID | Title | Milestone | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| T1 | Interfaces: schema, Episode/VideoSource protocol, CLI skeleton, fixtures | M0 | I1–I9 merged as code or docs; `validate_scan` rejects a moved column; `demo-qc --help` lists every subcommand as a stub; ZP and SP approve | PR #1 |
| T2 | Loader with episode offsets and pinned runtime dependencies | M0 | Loads one episode from each dataset at a pinned revision; packed-video offset test passes; CI installs the pinned deps | T1 |
| T3 | Evaluation sample with tune/test split | M2 | `demo-qc sample` writes the same `configs/sample.yaml` from the same seed; balanced over tasks × human/policy; outcome not used | T2 |
| T4 | Blind labeling app and per-person label files | M2 | `demo-qc label --labeler <initials>` writes `labels/own_50_<initials>.csv`; hides operator label and policy; resumes where it stopped | T3 |
| T5 | Judge: 4 setups, backends, spending cap, resumable runs | M2 | Mock backend end to end; a paid backend refuses to start without `--max-usd`; rerun skips finished rows; I4 fields written | T2 |
| T6 | Tune prompts on the tune split, run the judge on the test split | M2 | `runs.jsonl` for 4 setups on the test split; spend within the cap; cost and time table from a script in `results/` | T3, T5 |
| T7 | Metrics: failure recall and precision, balanced accuracy, bootstrap CIs, kappa | M3 | Unit tests on hand-computed cases; paired bootstrap for setup differences | T1 |
| T8 | Evaluation report and README results | M3 | `results/eval/` from scripts, both suboptimal treatments, layer comparison, agreement among the three labelers and against operators; README markers filled | T6, T7, T13, T21–T23 |
| T9 | Integration run and P1 hand-off | M3 | One command sequence scan → judge → issues → shift report on a small subset, written up in the README; P1 dataset scanned once it exists | T8, T17, T18 |

### ZP · `ws:rule-checks`

| ID | Title | Milestone | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| T10 | Joint-data checks: idle, jerk, re-grasp, length | M1 | Each returns I2 with a worst moment; tests on synthetic episodes | T1 |
| T11 | Camera, tracking-error and joint-limit checks | M1 | Same as T10; camera check tested on the fake video | T1 |
| T12 | Threshold calibration from human demos | M1 | `demo-qc calibrate` writes p95 thresholds to `configs/thresholds.yaml`; decision entry confirming or replacing D5 | T2, T10, T11 |
| T13 | `demo-qc scan`: scan CSV, scans of the sample and of all rollouts | M1 | CSV passes `validate_scan`; scan of the evaluation sample and of all ArmnetBench rollouts in `results/` from a script | T3, T12 |
| T14 | HTML report and README section | M1 | Summary chart, worst 10 episodes, thumbnail strip marking the worst frame; example in `examples/`; README section for M1 | T13 |

### SP · `ws:issue-log`

| ID | Title | Milestone | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| T15 | Issue log: SQLite table, add/list/status/resolve, integrity check | M4 | No row without its clip and screenshot; re-drafting is idempotent; `issues check` lists missing media; decision entry confirming or replacing D8 | T1 |
| T16 | Clips and screenshots | M4 | ±5 s clamped to the episode; H.264 that a browser plays; correct frames on a packed fixture video; atomic writes | T1 |
| T17 | `issues draft` from scan CSV and judge runs | M4 | Drafts from `tests/fixtures/scan.csv` and `tests/fixtures/runs.jsonl`; `issues list`, `resolve --note` work end to end | T15, T16 |
| T18 | Shift report | M4 | `demo-qc report shift --since <time>` writes the Markdown in project-2-plan.md M4; example in `examples/` | T17 |
| T19 | Gradio app | M5 | Pick an episode; see check scores, judge verdict and reason, and the clip | T17 |
| T20 | Hugging Face Space, README GIF, 60–90 s video, README section | M5 | Space runs on published data; GIF and video in the README; README section for M4/M5 | T19, T8 |

### Shared · `ws:shared`

| ID | Title | Owner | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| T21 | Label 50 episodes (MM) | MM | `labels/own_50_mm.csv` complete, done blind | T4 |
| T22 | Label 50 episodes (ZP) | ZP | `labels/own_50_zp.csv` complete, done blind | T4 |
| T23 | Label 50 episodes (SP) | SP | `labels/own_50_sp.csv` complete, done blind | T4 |

### SP · added by D15

These get their own issue numbers when created, so the T-number + 1 rule stops at T23.

| ID | Title | Milestone | Acceptance criteria | Blocked by |
|---|---|---|---|---|
| T24 | Judge error analysis on the test split | M3 | A script in `scripts/` writes `results/eval/judge_errors.{md,csv}`: errors per setup by task, human vs. policy and operator class; confidence on right vs. wrong verdicts; wrong verdicts shown with clips and the model's reason | T8 |
| T25 | Second judge model on the test split | M3 | Model, quantization, settings and machine (SP's laptop; D15) recorded in a decision entry before the run, with timings not compared to D13's; same frozen prompts and frames (D14); records for the 144 test episodes; paired bootstrap against `qwen2.5vl:7b` in the report | T6, T8 |
| T26 | Paper: author order and first draft | after M3 | `paper/AUTHORS.md` agreed by all three before writing starts; every number traced to a `results/` file and commit; one full read by MM or ZP (CLAUDE.md section 9) | T8, T24 |

## 4. What can start now and what waits

- **Done:** PR #1 merged on 2026-12-01 after ZP's review. T1 is PR #26.
- **Since D15, SP's order:** finish the open PRs (#34–#36, #39, #40); `attach_judge` with ZP's
  scan (#14); T8's results once ZP's scan and the three label files are in, then T24 and T25;
  then T9 and T20; then T26. SP's 50 labels (T23) fit in once #5 is merged. SP sets the dates
  as lead.
- **ZP:** opens the M1 PRs (#11–#15) from the `zp/` branches; the sample scan feeds T8.
- **After T1:** T2, T5 and T7 (MM); T10 and T11 (ZP); T15 and T16 (SP), all in parallel.
- **After T2:** T3, then T4 and T21–T23; T12 (ZP).
- **Longest chain:** T1 → T2 → T3 → T4 → labels (T21–T23) → T8 → T20.
- **Waits on outside work:** scanning Project 1's datasets (part of T9).
- **Hardware:** none.

## 5. Decisions this plan needs from the team

1. Move the shift report into its own module `shift.py` (SP), out of `report.py` (ZP)? (D9)
2. The CLI `register()` pattern in I8, so `cli.py` is not edited by three people.
3. Label values: three operator classes, as in I7.
4. CI and LeRobot: settled in T2 by D11. LeRobot is optional, and CI runs without PyTorch.
5. ZP and SP each decide whether to start from their part of `mm/chore/prototype-snapshot`
   (credited in `CONTRIBUTIONS.md`) or write it fresh.
6. Open: issue severity across checks. Severity from the score column alone ranks a dark
   camera at 0, since the camera check's score column is `camera_frozen`, and the scales
   differ between checks (jerk vs. judge confidence). Since D15, SP and ZP settle it together,
   with SP deciding as lead if they disagree; options include the worse of the two camera
   values or score ÷ threshold (raised by SP on #26 and #39).

SP's answers (review of #25, 2026-12-01): 1 yes, done in #39 with a decisions entry; 2 yes;
3 agreed; 5 wrote T15–T19 fresh, with two prototype ideas credited in `CONTRIBUTIONS.md`.
