"""Command line interface: ``demo-qc <command>``. Run ``demo-qc -h`` for the list."""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import logging
import sys
import time
from pathlib import Path

from . import __version__

DEFAULT_THRESHOLDS = "configs/thresholds.yaml"
DEFAULT_SAMPLE = "configs/sample.yaml"


def _slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _progress(label: str):
    start = time.time()

    def cb(i: int, n: int) -> None:
        if i == n or i % max(1, n // 20) == 0:
            rate = i / max(time.time() - start, 1e-6)
            print(f"\r{label}: {i}/{n} episodes ({rate:.1f}/s)", end="" if i < n else "\n", file=sys.stderr, flush=True)

    return cb


def _filter(expr: str | None):
    """'policy_type=teleoperated' -> predicate over Episode.info."""
    if not expr:
        return None
    key, _, value = expr.partition("=")
    return lambda ep: str(ep.info.get(key.strip())) == value.strip()


def _episode_list(spec: str, split: str | None = None) -> set[int]:
    """An episode spec ('0-9,12'), a CSV with episode_index, or a sample YAML (optionally one split)."""
    from .load import parse_episode_spec

    if spec.endswith((".yaml", ".yml")) and Path(spec).exists():
        from .labels import read_sample

        return set(read_sample(spec, split)[0]["episode_index"].astype(int))
    if spec.endswith(".csv") and Path(spec).exists():
        import pandas as pd

        return set(pd.read_csv(spec, comment="#")["episode_index"].astype(int))
    return set(parse_episode_spec(spec) or [])


def _load_cfg(args, repo_id: str):
    from .checks import QCConfig

    path = getattr(args, "thresholds", None)
    if path and Path(path).exists():
        cfg = QCConfig.from_yaml(path, getattr(args, "profile", None), repo_id)
    else:
        print(f"No thresholds file at {path}; using built-in defaults.", file=sys.stderr)
        cfg = QCConfig()
    if getattr(args, "cameras", None):
        cfg.cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    return cfg


def _open_dataset(args):
    from .load import DemoDataset, parse_episode_spec

    episodes = parse_episode_spec(getattr(args, "episodes", None))
    if getattr(args, "max_episodes", None) and episodes is None:
        episodes = list(range(args.max_episodes))
    print(f"Loading {args.repo_id} ...", file=sys.stderr)
    ds = DemoDataset(args.repo_id, root=getattr(args, "root", None), episodes=episodes,
                     download_videos=not args.no_video, revision=args.revision)
    print(f"{len(ds)} episodes, {ds.fps:g} fps, cameras: {', '.join(ds.camera_keys) or 'none'}", file=sys.stderr)
    return ds


def _skip_list(args) -> list[str]:
    from .checks import CHECKS

    skip = [s.strip() for s in (args.skip or "").split(",") if s.strip()]
    unknown = set(skip) - set(CHECKS)
    if unknown:
        raise SystemExit(f"Unknown checks in --skip: {', '.join(sorted(unknown))}. Known: {', '.join(CHECKS)}")
    return skip


# ---------------------------------------------------------------------------------------
# scan / calibrate
# ---------------------------------------------------------------------------------------


def cmd_scan(args: argparse.Namespace) -> int:
    from .checks import DatasetContext, scan_episodes
    from .load import resolve_camera
    from .report import write_csv, write_html

    ds = _open_dataset(args)
    eps = list(ds)
    skip = _skip_list(args)
    cfg = _load_cfg(args, args.repo_id)
    print(f"Thresholds profile: {cfg.profile}", file=sys.stderr)
    ref_filter = _filter(args.reference)
    reference = [e for e in eps if ref_filter(e)] if ref_filter else None
    if reference is not None:
        print(f"Reference set ({args.reference}): {len(reference)} episodes", file=sys.stderr)
    ctx = DatasetContext.from_episodes(eps, cfg, ds.robot_type, reference=reference)
    if args.only:
        only = _episode_list(args.only, args.split)
        eps = [e for e in eps if e.index in only]
        print(f"Checking {len(eps)} episodes (--only); dataset context uses all loaded episodes.", file=sys.stderr)
    df = scan_episodes(eps, ctx, cfg, skip=skip, workers=args.workers, progress=_progress("Checks"), dataset=args.repo_id)
    if args.judge_runs:
        df = _attach_judge(df, args.judge_runs, args.judge_setup, args.judge_model)

    out = Path(args.out or Path("reports") / _slug(args.repo_id))
    csv_path = write_csv(df, out / "scan.csv")
    thumb_cam = resolve_camera(args.thumb_camera, ds.camera_keys) if ds.camera_keys else None
    html_path = write_html(df, out / "report.html", repo_id=args.repo_id, fps=ds.fps, cameras=ds.camera_keys, cfg=cfg,
                           ctx=ctx, robot_type=ds.robot_type, episode_loader=None if args.no_thumbnails else ds.episode,
                           camera=thumb_cam, max_flagged=args.max_flagged, skipped=skip, version=__version__)
    print(f"{int((df['flags'] != '').sum())}/{len(df)} episodes flagged.")
    print(f"CSV:    {csv_path}\nReport: {html_path}")
    return 0


def _attach_judge(df, runs_path: str, setup: str, model: str | None):
    from .evaluate import load_runs

    runs = load_runs(runs_path)
    runs = runs[runs["setup"] == setup]
    if model:
        runs = runs[runs["model"] == model]
    elif runs["model"].nunique() > 1:
        raise SystemExit(f"Several models in {runs_path}; pick one with --judge-model")
    m = runs.set_index("episode_index")
    hit = df["episode_index"].isin(m.index)
    df.loc[hit, "judge_setup"] = setup
    df.loc[hit, "judge_verdict"] = df.loc[hit, "episode_index"].map(m["verdict"]).fillna("no answer")
    df.loc[hit, "judge_reason"] = df.loc[hit, "episode_index"].map(m["reason"]).fillna("")
    return df


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Score the reference human demos and write their p<percentile> as a thresholds profile."""
    import yaml

    from .checks import DatasetContext, QCConfig, calibrate, scan_episodes
    from .provenance import tool_commit

    path = Path(args.thresholds)
    doc = yaml.safe_load(path.read_text())
    cfg = QCConfig.from_yaml(path, profile=None)  # signal settings; thresholds don't affect scores
    if args.cameras:
        cfg.cameras = [c.strip() for c in args.cameras.split(",")]
    ds = _open_dataset(args)
    eps = list(ds)
    flt = _filter(args.filter)
    ref = [e for e in eps if flt(e)] if flt else eps
    print(f"Reference: {len(ref)} episodes{f' ({args.filter})' if args.filter else ''}", file=sys.stderr)
    ctx = DatasetContext.from_episodes(eps, cfg, ds.robot_type, reference=ref)
    skip = _skip_list(args)
    df = scan_episodes(ref, ctx, cfg, skip=skip, workers=args.workers, progress=_progress("Calibrating"), dataset=args.repo_id)
    pct = float(args.percentile or doc.get("percentile", 95))
    thresholds, dist = calibrate(df, pct, doc.get("floors") or {})
    profile = {
        "reference": {"repo_id": args.repo_id, "revision": ds.ds.revision, "filter": args.filter,
                      "n_episodes": len(ref), "skipped_checks": skip},
        "percentile": pct,
        "calibrated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "tool_commit": tool_commit(),
        "thresholds": thresholds,
        "distribution": dist,
    }
    profiles = doc.get("profiles") or {}
    profiles[args.profile] = profile
    # Rewrite only the `profiles:` block so the hand-written rule, floors and comments survive.
    text = path.read_text()
    head = text[: text.index("\nprofiles:")] if "\nprofiles:" in text else text.rstrip()
    body = yaml.safe_dump({"profiles": profiles}, sort_keys=False, default_flow_style=False, width=120)
    path.write_text(head + "\n# Written by `demo-qc calibrate`. Do not hand-edit; re-run calibrate.\n" + body)
    print(f"Profile '{args.profile}' written to {path}:")
    for k, v in thresholds.items():
        print(f"  {k:18s} {v:>9.4f}   (p{pct:g} {dist[k]['p95'] if pct == 95 else ''}{', floor applied' if dist[k]['floor_applied'] else ''})")
    return 0


# ---------------------------------------------------------------------------------------
# sample / labels
# ---------------------------------------------------------------------------------------


def cmd_sample(args: argparse.Namespace) -> int:
    from .labels import build_sample_file, read_sample, write_own_labels_template

    build_sample_file(args.config, force=args.force)
    df, _ = read_sample(args.config)
    print(f"Sample fixed in {args.config}: {len(df)} episodes; "
          f"{(df['split'] == 'tune').sum()} tune / {(df['split'] == 'test').sum()} test; {int(df['own_label'].sum())} for own labels")
    if args.own_labels:
        print(f"Own-label template: {write_own_labels_template(args.config, args.own_labels)}")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    from .labels import launch_labeler

    launch_labeler(args.labels, sample_path=args.sample, camera=args.camera, share=args.share)
    return 0


# ---------------------------------------------------------------------------------------
# judge / evaluate
# ---------------------------------------------------------------------------------------


def cmd_judge(args: argparse.Namespace) -> int:
    from .judge import SETUPS, make_backend, run_judge

    setups = list(SETUPS) if args.setup == "all" else [s.strip() for s in args.setup.split(",")]
    extra: dict = {}
    if args.backend == "anthropic":
        extra["effort"] = args.effort
    elif args.backend == "openai":
        extra.update(price_in=args.price_in, price_out=args.price_out)
    elif args.backend == "qwen":
        extra["gpu_usd_per_hour"] = args.gpu_usd_per_hour
    backend = make_backend(args.backend, model=args.model, base_url=args.base_url, **extra)
    res = run_judge(args.sample, setups, backend, args.out, args.max_usd, split=args.split,
                    cameras=[c.strip() for c in args.cameras.split(",")] if args.cameras else None,
                    limit=args.limit, workers=args.workers, max_side=args.max_side, prompts_path=args.prompts)
    return 3 if res.get("stopped") else 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import evaluate

    evaluate(args.sample, args.runs, args.scan, args.own_labels, args.out, split=args.split)
    return 0


# ---------------------------------------------------------------------------------------
# issues
# ---------------------------------------------------------------------------------------


def _video_for(dataset: str, revision: str | None):
    from .load import open_video_source

    return open_video_source(dataset, revision=revision)


def cmd_issues_draft(args: argparse.Namespace) -> int:
    from .checks import read_scan
    from .issues import IssueLog, drafts_from_scan, materialize
    from .load import resolve_camera

    scan = read_scan(args.scan)
    if args.only:
        scan = scan[scan["episode_index"].isin(_episode_list(args.only))]
    drafts = drafts_from_scan(scan)
    if args.limit:
        drafts = drafts[: args.limit]
    print(f"{len(drafts)} draft issue(s) from {args.scan}")
    log = IssueLog(args.db)
    total = {"created": 0, "skipped_existing": 0, "failed": 0, "errors": []}
    for dataset in sorted({d.dataset for d in drafts}):
        video, meta, fps, cams = _video_for(dataset, args.revision)
        cam = resolve_camera(args.camera, cams)
        durations = dict(zip(meta["episode_index"].astype(int), (meta["length"] - 1) / fps))
        s = materialize(log, [d for d in drafts if d.dataset == dataset], video, durations, fps, cam, args.media,
                        args.before, args.after, progress=lambda m: print("  " + m))
        for k in ("created", "skipped_existing", "failed"):
            total[k] += s[k]
        total["errors"] += s["errors"]
        video.close()
    print(f"created {total['created']}, already existed {total['skipped_existing']}, failed {total['failed']}")
    for e in total["errors"][:10]:
        print("  error:", e)
    log.close()
    return 1 if total["failed"] else 0


def cmd_issues_add(args: argparse.Namespace) -> int:
    """File a human issue in one command: clip and screenshot are cut automatically."""
    from .issues import Draft, IssueLog, materialize
    from .load import resolve_camera

    video, meta, fps, cams = _video_for(args.dataset, args.revision)
    durations = dict(zip(meta["episode_index"].astype(int), (meta["length"] - 1) / fps))
    if args.episode not in durations:
        raise SystemExit(f"Episode {args.episode} not in {args.dataset}")
    t = durations[args.episode] if args.t is None else args.t
    log = IssueLog(args.db)
    d = Draft(args.dataset, args.episode, float(t), args.type, args.severity, "human", args.note or "")
    s = materialize(log, [d], video, durations, fps, resolve_camera(args.camera, cams), args.media, args.before, args.after)
    video.close()
    if s["created"]:
        row = log.conn.execute("SELECT * FROM issues ORDER BY id DESC LIMIT 1").fetchone()
        print(f"Issue #{row['id']} filed: {row['clip_path']}")
        return 0
    print("Not filed:", "; ".join(s["errors"]))
    return 1


def cmd_issues_list(args: argparse.Namespace) -> int:
    from .issues import IssueLog

    log = IssueLog(args.db)
    rows = log.list(status=args.status, dataset=args.dataset)
    if not rows:
        print("No issues.")
    for r in rows:
        sev = "" if r["severity"] is None else f" sev {r['severity']:.2f}"
        print(f"#{r['id']:<4} [{r['status']}] {r['dataset']} ep {r['episode_index']} @ {r['t_sec']:.1f}s  {r['type']} "
              f"({r['source']}{sev})  {r['description'] or ''}\n       clip: {r['clip_path']}")
    log.close()
    return 0


def cmd_issues_status(args: argparse.Namespace) -> int:
    from .issues import IssueLog

    log = IssueLog(args.db)
    if args.cmd_issue == "resolve":
        log.resolve(args.id, args.note)
    else:
        log.set_status(args.id, "in_progress", args.note)
    r = log.get(args.id)
    print(f"#{r['id']} is now {r['status']}" + (f": {r['resolution_note']}" if r["resolution_note"] else ""))
    log.close()
    return 0


def cmd_issues_check(args: argparse.Namespace) -> int:
    from .issues import IssueLog

    log = IssueLog(args.db)
    missing = log.missing_media()
    total = len(log.list())
    for r in missing:
        print(f"#{r['id']} missing media: clip={r['clip_path']} screenshot={r['screenshot_path']}")
    print(f"{len(missing)} of {total} issues have missing media.")
    log.close()
    return 1 if missing else 0


# ---------------------------------------------------------------------------------------
# report shift / app
# ---------------------------------------------------------------------------------------


def cmd_report_shift(args: argparse.Namespace) -> int:
    from .report import shift_report

    paths = sorted({p for pattern in args.scan for p in glob.glob(pattern, recursive=True)})
    out = args.out or f"reports/shift_{_dt.datetime.now():%Y%m%d_%H%M}.md"
    print(f"Shift report: {shift_report(args.since, paths, args.db, out, args.until)} ({len(paths)} scan file(s))")
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    from .app import build_app, bundle_from_scan

    bundles = [bundle_from_scan(p, runs=args.runs, db=args.db, revision=args.revision) for p in args.scan]
    build_app(bundles).launch(share=args.share)
    return 0


# ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="demo-qc", description="Score robot demo episodes, judge success, log issues.")
    p.add_argument("--version", action="version", version=f"demo-qc {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def dataset_args(sp, video_default_off: bool = False):
        sp.add_argument("repo_id", help="Hugging Face dataset id, e.g. lerobot/svla_so101_pickplace")
        sp.add_argument("--root", help="Local dataset directory (default: LeRobot cache)")
        sp.add_argument("--revision", help="Dataset git revision (branch, tag or commit)")
        sp.add_argument("--episodes", help="Episodes to load, e.g. '0-49' or '3,7,10-12' (default: all)")
        sp.add_argument("--max-episodes", type=int, help="Load only the first N episodes")
        sp.add_argument("--no-video", action="store_true", help="Don't download videos; stream frames from the Hub")
        sp.add_argument("--skip", help="Comma-separated checks to skip, e.g. 'camera'")
        sp.add_argument("--cameras", help="Cameras for the camera check (default: all), e.g. 'front,top'")
        sp.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
        sp.add_argument("--workers", type=int, default=8)

    s = sub.add_parser("scan", help="Run the rule-based checks; write scan.csv + report.html.")
    dataset_args(s)
    s.add_argument("--profile", help="Thresholds profile (default: the one calibrated on this dataset, else default_profile)")
    s.add_argument("--only", help="Check only these episodes: spec, CSV with episode_index, or a sample YAML")
    s.add_argument("--split", help="With --only <sample.yaml>: tune | test")
    s.add_argument("--reference", help="Context (per-task lengths, typical closes) from a subset, e.g. 'policy_type=teleoperated'")
    s.add_argument("--out", help="Output directory (default: reports/<repo_id>)")
    s.add_argument("--thumb-camera", help="Camera for report thumbnails (default: a third-person view)")
    s.add_argument("--no-thumbnails", action="store_true")
    s.add_argument("--max-flagged", type=int, default=40, help="Max flagged episodes shown with thumbnails")
    s.add_argument("--judge-runs", help="Fill the judge_* columns from a judge JSONL")
    s.add_argument("--judge-setup", default="even8")
    s.add_argument("--judge-model")
    s.set_defaults(func=cmd_scan)

    c = sub.add_parser("calibrate", help="Set thresholds to the p95 of each score on human demos.")
    dataset_args(c)
    c.add_argument("--profile", required=True, help="Profile name to write, e.g. svla_so101")
    c.add_argument("--filter", help="Reference subset, e.g. 'policy_type=teleoperated' (default: every episode)")
    c.add_argument("--percentile", type=float, help="Override the percentile in the YAML")
    c.set_defaults(func=cmd_calibrate)

    sm = sub.add_parser("sample", help="Draw the fixed evaluation sample defined in configs/sample.yaml.")
    sm.add_argument("--config", default=DEFAULT_SAMPLE)
    sm.add_argument("--own-labels", default="labels/own_50.csv", help="Write the blind own-label template here")
    sm.add_argument("--force", action="store_true", help="Redraw an existing sample (only before any results exist)")
    sm.set_defaults(func=cmd_sample)

    lb = sub.add_parser("label", help="Label episodes blind in a local web app.")
    lb.add_argument("labels", nargs="?", default="labels/own_50.csv")
    lb.add_argument("--sample", default=DEFAULT_SAMPLE)
    lb.add_argument("--camera", default="front,top")
    lb.add_argument("--share", action="store_true")
    lb.set_defaults(func=cmd_label)

    j = sub.add_parser("judge", help="Run VLM judge setups on the sample.")
    j.add_argument("--sample", default=DEFAULT_SAMPLE)
    j.add_argument("--split", default="test", help="test | tune | all")
    j.add_argument("--setup", default="all", help="last, key3, even8, skeptic, a comma list, or 'all'")
    j.add_argument("--backend", default="anthropic", help="anthropic | openai | qwen | mock")
    j.add_argument("--model", help="Model id for the backend")
    j.add_argument("--max-usd", type=float, help="Spending cap for this model in the output file (required for paid backends)")
    j.add_argument("--base-url", help="OpenAI-compatible server URL (vLLM, Ollama, ...)")
    j.add_argument("--effort", default="medium", help="anthropic: low | medium | high | xhigh | max")
    j.add_argument("--price-in", type=float, default=0.0, help="openai: USD per million input tokens")
    j.add_argument("--price-out", type=float, default=0.0, help="openai: USD per million output tokens")
    j.add_argument("--gpu-usd-per-hour", type=float, default=0.0, help="qwen: GPU price, for cost per episode")
    j.add_argument("--cameras", default="front,top", help="Cameras tiled side by side in each frame")
    j.add_argument("--max-side", type=int, default=640, help="Longest side of each camera view sent to the model")
    j.add_argument("--prompts", help="Prompt file (default: configs/judge_prompts.yaml)")
    j.add_argument("--out", default="results/judge_runs.jsonl")
    j.add_argument("--limit", type=int, help="Judge only the first N episodes")
    j.add_argument("--workers", type=int, default=4)
    j.set_defaults(func=cmd_judge)

    e = sub.add_parser("evaluate", help="Metrics with bootstrap CIs, layer comparison, label agreement.")
    e.add_argument("--sample", default=DEFAULT_SAMPLE)
    e.add_argument("--split", default="test")
    e.add_argument("--runs", default="results/judge_runs.jsonl")
    e.add_argument("--scan", default="results/armnet_sample/scan.csv")
    e.add_argument("--own-labels", default="labels/own_50.csv")
    e.add_argument("--out", default="results/eval")
    e.set_defaults(func=cmd_evaluate)

    iss = sub.add_parser("issues", help="Issue log: draft, add, list, start, resolve, check.")
    isub = iss.add_subparsers(dest="cmd_issue", required=True)

    def db_args(sp):
        sp.add_argument("--db", default="issues.db")
        sp.add_argument("--media", default="media")
        sp.add_argument("--revision")
        sp.add_argument("--camera", default=None, help="Camera for clips (default: a third-person view)")
        sp.add_argument("--before", type=float, default=5.0)
        sp.add_argument("--after", type=float, default=5.0)

    d = isub.add_parser("draft", help="One issue per flagged episode or judge failure in a scan CSV.")
    d.add_argument("scan")
    d.add_argument("--only", help="Only these episodes (spec, CSV or sample YAML)")
    d.add_argument("--limit", type=int)
    db_args(d)
    d.set_defaults(func=cmd_issues_draft)
    a = isub.add_parser("add", help="File a human issue; the clip is cut automatically.")
    a.add_argument("dataset")
    a.add_argument("episode", type=int)
    a.add_argument("--t", type=float, help="Seconds into the episode (default: last frame)")
    a.add_argument("--type", default="operator_report")
    a.add_argument("--severity", type=float)
    a.add_argument("--note", default="")
    db_args(a)
    a.set_defaults(func=cmd_issues_add)
    ls = isub.add_parser("list")
    ls.add_argument("--status", choices=["open", "in_progress", "resolved"])
    ls.add_argument("--dataset")
    ls.add_argument("--db", default="issues.db")
    ls.set_defaults(func=cmd_issues_list)
    for name in ("start", "resolve"):
        sp = isub.add_parser(name)
        sp.add_argument("id", type=int)
        sp.add_argument("--note", required=name == "resolve")
        sp.add_argument("--db", default="issues.db")
        sp.set_defaults(func=cmd_issues_status)
    ck = isub.add_parser("check", help="List issues whose clip or screenshot is missing.")
    ck.add_argument("--db", default="issues.db")
    ck.set_defaults(func=cmd_issues_check)

    rp = sub.add_parser("report", help="Reports.")
    rsub = rp.add_subparsers(dest="cmd_report", required=True)
    sh = rsub.add_parser("shift", help="End-of-shift Markdown report.")
    sh.add_argument("--since", required=True, help="ISO time, e.g. 2026-11-29T08:00")
    sh.add_argument("--until")
    sh.add_argument("--scan", nargs="+", default=["reports/**/scan.csv", "results/**/scan.csv", "examples/**/scan.csv"])
    sh.add_argument("--db", default="issues.db")
    sh.add_argument("--out")
    sh.set_defaults(func=cmd_report_shift)

    ap = sub.add_parser("app", help="Gradio app: episode scores, judge verdict, issue clip.")
    ap.add_argument("--scan", nargs="+", required=True)
    ap.add_argument("--runs", help="Judge runs JSONL")
    ap.add_argument("--db", default="issues.db")
    ap.add_argument("--revision")
    ap.add_argument("--share", action="store_true")
    ap.set_defaults(func=cmd_app)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
