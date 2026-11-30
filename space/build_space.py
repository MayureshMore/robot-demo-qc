"""Bundle precomputed results into space/ so it can be pushed as a Hugging Face Space.

    python space/build_space.py \
        --dataset examples/svla_so101_pickplace/scan.csv \
        --dataset results/armnet_sample/scan.csv --runs results/judge_runs.jsonl --db issues.db

Then:  huggingface-cli upload <you>/robot-demo-qc space/ . --repo-type space
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

TITLES = {
    "lerobot/svla_so101_pickplace": "SO-101 pick and place (50 human demos)",
    "armnet/armnetbench_v01_lerobot_so101": "ArmnetBench v0.1 (evaluation sample)",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", action="append", required=True, metavar="SCAN_CSV")
    p.add_argument("--runs", help="Judge runs JSONL (attached to the dataset it covers)")
    p.add_argument("--db", help="issues.db: clips of these datasets' issues are bundled")
    args = p.parse_args()

    import pandas as pd

    from demo_qc.checks import read_scan
    from demo_qc.issues import IssueLog
    from demo_qc.load import open_video_source

    data = HERE / "data"
    if data.exists():
        shutil.rmtree(data)
    (data / "media").mkdir(parents=True)
    registry = {}
    for scan_path in args.dataset:
        scan = read_scan(scan_path)
        repo_id = str(scan["dataset"].iloc[0])
        slug = repo_id.replace("/", "__")
        src, meta, fps, cams = open_video_source(repo_id)
        cols = ["episode_index", "length"] + [c for c in meta.columns if c.startswith("videos/")]
        meta[meta["episode_index"].isin(scan["episode_index"])][cols].to_parquet(data / f"{slug}_episodes.parquet", index=False)
        scan.drop(columns=[c for c in ("camera_details",) if c in scan.columns]).to_csv(data / f"{slug}_scan.csv", index=False)
        registry[slug] = {"repo_id": repo_id, "revision": src.revision, "title": TITLES.get(repo_id, repo_id),
                          "fps": fps, "video_path": src.template, "camera_keys": cams}
        if args.runs and Path(args.runs).exists():
            runs = [json.loads(l) for l in Path(args.runs).read_text().splitlines() if l.strip()]
            mine = [r for r in runs if int(r["episode_index"]) in set(scan["episode_index"])]
            if mine:
                (data / f"{slug}_judge_runs.jsonl").write_text("\n".join(json.dumps(r) for r in mine) + "\n")
        if args.db and Path(args.db).exists():
            log = IssueLog(args.db)
            rows = [dict(r) for r in log.list(dataset=repo_id)]
            log.close()
            for r in rows:
                for key in ("clip_path", "screenshot_path"):
                    src_file = Path(r[key])
                    dst = Path("media") / slug / src_file.name
                    (data / dst).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src_file, data / dst)
                    r[key] = str(dst)
            if rows:
                pd.DataFrame(rows).to_csv(data / f"{slug}_issues.csv", index=False)
        src.close()
        print(f"{repo_id}: {len(scan)} episodes")
    (data / "datasets.json").write_text(json.dumps(registry, indent=2))
    dst = HERE / "demo_qc"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "demo_qc", dst, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Space ready in {HERE}")


if __name__ == "__main__":
    main()
