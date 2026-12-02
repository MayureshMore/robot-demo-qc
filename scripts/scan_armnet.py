"""Scans of ArmnetBench for the evaluation (#14), all from one load of the dataset.

    python scripts/scan_armnet.py

Writes, in order:
1. profile `armnet_teleop` in configs/thresholds.yaml, calibrated on ArmnetBench's human demos with
   the sample's test split kept out (D14), camera skipped (streaming every teleop video is not
   needed for a threshold whose floor applies on clean demos), and its scores in
   results/calibration/armnet_teleop_scores.{csv,md};
2. results/scan/armnet__armnetbench_v01_lerobot_so101/sample.csv: the 192 episodes of
   configs/sample.yaml, the input of the evaluation (#9);
3. results/scan/armnet__armnetbench_v01_lerobot_so101/all.csv: every episode.

Both scans skip the camera check by default: the videos are 60 GB, and streaming them from the Hub
stalled twice on the sample. `--sample-video` runs the sample with the camera check.

Loading ArmnetBench's joint data takes minutes, so the three commands share one DemoDataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from demo_qc import cli, load
from demo_qc.labels import read_sample

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = "armnet/armnetbench_v01_lerobot_so101"
REVISION = "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663"  # D4
SAMPLE = REPO_ROOT / "configs" / "sample.yaml"
RESULTS = REPO_ROOT / "results" / "scan" / DATASET.replace("/", "__")


def share_one_load() -> None:
    """Make every DemoDataset(...) call with the same arguments return the same object."""
    opened, real = {}, load.DemoDataset

    def cached(repo_id, root=None, episodes=None, download_videos=False, revision=None):
        key = (repo_id, None if episodes is None else tuple(episodes), revision)
        if key not in opened:
            opened[key] = real(
                repo_id, root=root, episodes=episodes, download_videos=download_videos, revision=revision
            )
        return opened[key]

    load.DemoDataset = cached


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skip-calibrate", action="store_true", help="keep the armnet_teleop profile as it is")
    p.add_argument("--skip-all", action="store_true", help="scan only the sample")
    p.add_argument("--sample-video", action="store_true", help="run the camera check on the sample (streams video)")
    args = p.parse_args(argv)
    share_one_load()
    test = read_sample(SAMPLE, split="test")[0]["episode_index"]
    steps = []
    if not args.skip_calibrate:
        exclude = ",".join(str(int(i)) for i in sorted(test))
        steps.append(
            ["calibrate", DATASET, "--revision", REVISION, "--profile", "armnet_teleop"]
            + ["--exclude", exclude, "--no-video"]
        )
    steps.append(
        ["scan", DATASET, "--revision", REVISION, "--profile", "armnet_teleop", "--sample", str(SAMPLE)]
        + ["--exclude-split", "test", "--out", str(RESULTS / "sample.csv")]
        + ([] if args.sample_video else ["--no-video"])
    )
    if not args.skip_all:
        steps.append(
            ["scan", DATASET, "--revision", REVISION, "--profile", "armnet_teleop", "--no-video"]
            + ["--sample", str(SAMPLE), "--all-episodes", "--exclude-split", "test"]
            + ["--out", str(RESULTS / "all.csv")]
        )
    for step in steps:
        print("demo-qc " + " ".join(s if len(s) < 60 else s[:57] + "..." for s in step), file=sys.stderr)
        rc = cli.main(step)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
