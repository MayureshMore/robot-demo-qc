"""VLM success judge (M2): four setups on the same frames, resumable runs and a spending cap.

Setups (same episodes, cameras and image size):
  last     the last frame
  key3     the first, middle and last frame
  even8    8 evenly spaced frames, first and last included
  skeptic  on the even8 frames, an advocate argues success, a critic argues failure, and a judge
           decides. Same frames as even8, so the comparison isolates the debate, at 3x the calls.

Each run appends one judge-run record (I4) per (episode, setup, model, prompt version) to a JSONL
file. A record with a final answer is never redone for the same prompt version; a new version of
configs/judge_prompts.yaml (a new prompts_sha) is judged afresh. A network or frame error is
retried on the next run, so readers take the last record per key. A refusal or an unparseable
reply is final: no verdict, scored as failure (D6).

`--count-only` builds the same requests and asks the provider how many input tokens they hold,
without generating: a free way to size a run before paying for it.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from demo_qc.backends import Backend, Completion, make_backend
from demo_qc.schema import JUDGE_SETUPS, validate_run

SETUPS = {"last": ("last", False), "key3": ("key3", False), "even8": ("even8", False), "skeptic": ("even8", True)}
assert tuple(SETUPS) == JUDGE_SETUPS
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["success", "failure"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "confidence", "reason"],
    "additionalProperties": False,
}
FINAL_ERRORS = ("refusal", "unparseable reply")  # answers, not failures to retry
DEFAULT_PROMPTS = "configs/judge_prompts.yaml"
PROMPT_KEYS = ("system", "frame_label", "judge", "advocate", "critic", "panel_judge")


def load_prompts(path: str | Path = DEFAULT_PROMPTS) -> dict:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in PROMPT_KEYS if k not in doc]
    if missing:
        raise ValueError(f"{path} is missing prompts {missing}")
    return {k: doc[k] for k in PROMPT_KEYS}


def frame_times(duration_s: float, kind: str) -> list[float]:
    last = max(duration_s, 0.0)
    return {"last": [last], "key3": [0.0, last / 2, last], "even8": list(np.linspace(0.0, last, 8))}[kind]


@dataclass
class Frame:
    index: int  # 1-based position in the set the model sees
    t: float
    jpeg: bytes


def to_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def episode_frames(video, ep_index: int, cameras: Sequence[str], duration_s: float, kinds, max_side: int):
    """Every frame the requested frame sets need, fetched once per camera; cameras side by side."""
    from demo_qc.labels import side_by_side

    wanted = {k: frame_times(duration_s, k) for k in kinds}
    times = sorted({round(t, 4) for ts in wanted.values() for t in ts})
    per_cam = [dict(zip(times, video.frames(ep_index, cam, times, max_side=max_side), strict=True)) for cam in cameras]
    return {
        k: [Frame(i + 1, t, to_jpeg(side_by_side([pc[round(t, 4)] for pc in per_cam]))) for i, t in enumerate(ts)]
        for k, ts in wanted.items()
    }


def parse_verdict(text: str) -> dict:
    """{verdict, confidence, reason} from a reply: JSON, JSON inside prose, or one clear class word.

    Without JSON, the reply counts only when it names exactly one class: "success or failure" or
    "not a success: failure" is an unparseable reply (D12), not the first word found.
    """
    text = (text or "").strip()
    for candidate in [text, *re.findall(r"\{.*?\}", text, flags=re.S), *re.findall(r"\{.*\}", text, flags=re.S)]:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and str(obj.get("verdict", "")).lower() in ("success", "failure"):
            try:
                conf = float(obj.get("confidence"))
            except (TypeError, ValueError):
                conf = None
            return {"verdict": obj["verdict"].lower(), "confidence": conf, "reason": str(obj.get("reason", ""))[:500]}
    words = re.findall(r"\b(success|failure|succeeded|failed)\b", text, flags=re.I)
    classes = {"success" if w.lower().startswith("succ") else "failure" for w in words}
    if len(classes) == 1:
        return {"verdict": classes.pop(), "confidence": None, "reason": text[:300]}
    return {"verdict": None, "confidence": None, "reason": text[:300]}


def _image_parts(frames: Sequence[Frame], duration_s: float, prompts: dict) -> list[tuple[str, object]]:
    """Each frame as a label line followed by its image, in time order."""
    parts: list[tuple[str, object]] = []
    for f in frames:
        label = prompts["frame_label"].format(index=f.index, count=len(frames), t=f.t, duration=duration_s)
        parts += [("text", label), ("image", f.jpeg)]
    return parts


def judge_episode(backend: Backend, setup: str, task: str, frames: Sequence[Frame], duration_s: float, prompts: dict):
    """One setup on one episode's frames. Returns the answer part of a judge-run record."""
    kind, panel = SETUPS[setup]
    images = _image_parts(frames, duration_s, prompts)
    system, arguments = prompts["system"], None
    if not panel:
        calls: list[Completion] = [
            backend.complete(system, [*images, ("text", prompts["judge"].format(task=task))], VERDICT_SCHEMA)
        ]
        latency = calls[0].latency_s
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:  # the two arguments are independent
            asks = [prompts[role].format(task=task) for role in ("advocate", "critic")]
            adv, cri = pool.map(lambda ask: backend.complete(system, [*images, ("text", ask)], None), asks)
        arguments = {"advocate": adv.text.strip(), "critic": cri.text.strip()}
        ask = prompts["panel_judge"].format(
            task=task, advocate=arguments["advocate"] or "(no argument)", critic=arguments["critic"] or "(no argument)"
        )
        calls = [adv, cri, backend.complete(system, [*images, ("text", ask)], VERDICT_SCHEMA)]
        latency = max(adv.latency_s, cri.latency_s) + calls[2].latency_s
    parsed = parse_verdict(calls[-1].text)
    error = None
    if parsed["verdict"] is None:
        error = "refusal" if calls[-1].stop_reason == "refusal" else "unparseable reply"
    return {
        **parsed,
        "n_calls": len(calls),
        "n_images": len(frames) * len(calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "cost_usd": round(sum(c.cost_usd for c in calls), 6),
        "latency_s": round(latency, 3),
        "error": error,
        "served_by": sorted({c.model for c in calls if c.model}),
        "arguments": arguments,
    }


def count_episode(
    backend: Backend, setup: str, task: str, frames: Sequence[Frame], duration_s: float, prompts: dict
) -> tuple[int, int]:
    """(input tokens, calls) that one setup would send for one episode, counted without generating.

    The panel's deciding call holds the two arguments, which only exist after generating; it is
    counted with them empty, so the skeptic count is a lower bound.
    """
    images, system = _image_parts(frames, duration_s, prompts), prompts["system"]
    if not SETUPS[setup][1]:
        return backend.count_tokens(system, [*images, ("text", prompts["judge"].format(task=task))], VERDICT_SCHEMA), 1
    decide = prompts["panel_judge"].format(task=task, advocate="(no argument)", critic="(no argument)")
    asks = [(prompts["advocate"].format(task=task), None), (prompts["critic"].format(task=task), None)]
    asks.append((decide, VERDICT_SCHEMA))
    return sum(backend.count_tokens(system, [*images, ("text", ask)], schema) for ask, schema in asks), 3


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut short by a crash: its episode is simply redone
            continue
    return out


def finished(path: Path) -> set[tuple[int, str, str, str]]:
    """(episode, setup, model, prompts_sha) keys that already have a final answer."""
    return {
        (int(r["episode_index"]), r["setup"], r["model"], r.get("prompts_sha"))
        for r in _records(path)
        if r.get("verdict") is not None or r.get("error") in FINAL_ERRORS
    }


def run_judge(
    sample_path: str | Path,
    setups: Sequence[str],
    backend: Backend,
    out_path: str | Path,
    max_usd: float | None = None,
    split: str = "test",
    cameras: Sequence[str] = ("front", "top"),
    limit: int | None = None,
    workers: int = 4,
    max_side: int = 640,
    prompts_path: str | Path = DEFAULT_PROMPTS,
    source=None,
) -> dict:
    """Judge every sample episode in `split` with every setup; append records to `out_path`.

    Spend already recorded for this model counts toward `max_usd`, whatever the prompt version.
    Before each episode the run estimates its cost from the average so far and stops if the cap
    would be crossed. The first
    episode runs alone, so the cap can be passed by at most the `workers` episodes in flight.
    `source` is (video, episodes metadata, fps, camera keys); by default it is read from the Hub.
    """
    from demo_qc.labels import read_sample
    from demo_qc.load import resolve_camera
    from demo_qc.provenance import config_hash, tool_commit

    unknown = [s for s in setups if s not in SETUPS]
    if unknown:
        raise ValueError(f"unknown setups {unknown}; choose from {list(SETUPS)}")
    if backend.paid and max_usd is None:
        raise ValueError(f"{backend.name} is a paid backend: set a spending cap with --max-usd")
    prompts = load_prompts(prompts_path)
    prompts_sha, commit = config_hash(prompts), tool_commit()
    sample, definition = read_sample(sample_path, split)
    tasks = dict(zip(sample["episode_index"].astype(int), sample["task"], strict=True))
    ids = list(tasks)[:limit] if limit else list(tasks)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = finished(out_path)
    todo = [(i, [s for s in setups if (i, s, backend.model, prompts_sha) not in done]) for i in ids]
    todo = [(i, ss) for i, ss in todo if ss]
    spent0 = sum(float(r.get("cost_usd") or 0) for r in _records(out_path) if r.get("model") == backend.model)
    state = {"n": 0, "cost": 0.0, "reserved": 0.0, "stopped": False}
    if not todo:
        return {"judged": 0, "spent": spent0, "stopped": False}
    if source is None:
        from demo_qc.load import open_video_source

        source = open_video_source(definition["dataset"], definition.get("revision"))
    video, eps, fps, cam_keys = source
    cams = [resolve_camera(c, cam_keys) for c in cameras]
    length = dict(zip(eps["episode_index"].astype(int), eps["length"].astype(int), strict=True))
    lock = threading.Lock()

    def record(ep: int, setup: str, answer: dict) -> dict:
        base = {"dataset": definition["dataset"], "revision": definition.get("revision"), "episode_index": ep}
        base |= {"setup": setup, "backend": backend.name, "model": backend.model}
        rec = base | answer | {"split": split, "prompts_sha": prompts_sha, "tool_commit": commit}
        rec["created_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        validate_run(rec)
        return rec

    def failed(error: str) -> dict:
        empty = dict.fromkeys(("n_calls", "n_images", "input_tokens", "output_tokens"), 0)
        return {"verdict": None, "confidence": None, "reason": "", **empty, "cost_usd": 0.0, "latency_s": 0.0} | {
            "error": error[:300]
        }

    def work(item) -> None:
        ep, setups_left = item
        with lock:
            est = state["cost"] / state["n"] if state["n"] else 0.0
            if max_usd is not None and spent0 + state["cost"] + state["reserved"] + est > max_usd:
                state["stopped"] = True
                return
            state["reserved"] += est
        duration = (length[ep] - 1) / fps
        try:
            frames = episode_frames(video, ep, cams, duration, {SETUPS[s][0] for s in setups_left}, max_side)
            answers = {}
            for s in setups_left:
                try:
                    answers[s] = judge_episode(backend, s, tasks[ep], frames[SETUPS[s][0]], duration, prompts)
                except Exception as e:  # API or network error: recorded, retried next run
                    answers[s] = failed(f"{type(e).__name__}: {e}")
        except Exception as e:
            answers = {s: failed(f"frames: {type(e).__name__}: {e}") for s in setups_left}
        records = [record(ep, s, a) for s, a in answers.items()]
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            state["reserved"] = max(0.0, state["reserved"] - est)
            state["n"] += 1
            state["cost"] += sum(r["cost_usd"] for r in records)

    work(todo[0])
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, todo[1:]))
    return {"judged": state["n"], "spent": round(spent0 + state["cost"], 6), "stopped": state["stopped"]}


def count_tokens_run(
    sample_path: str | Path,
    setups: Sequence[str],
    backend: Backend,
    out_path: str | Path,
    split: str = "tune",
    cameras: Sequence[str] = ("front", "top"),
    limit: int | None = None,
    max_side: int = 640,
    prompts_path: str | Path = DEFAULT_PROMPTS,
    source=None,
) -> pd.DataFrame:
    """Count the input tokens every (episode, setup) would send; write them to `out_path`.

    Returns per setup: episodes, mean and max input tokens per episode. Nothing is generated.
    """
    from demo_qc.labels import read_sample
    from demo_qc.load import resolve_camera
    from demo_qc.provenance import config_hash, tool_commit
    from demo_qc.schema import _atomic_write

    if not hasattr(backend, "count_tokens"):
        raise ValueError(f"the {backend.name} backend cannot count tokens; use claude")
    prompts = load_prompts(prompts_path)
    prompts_sha, commit = config_hash(prompts), tool_commit()
    sample, definition = read_sample(sample_path, split)
    tasks = dict(zip(sample["episode_index"].astype(int), sample["task"], strict=True))
    ids = list(tasks)[:limit] if limit else list(tasks)
    if source is None:
        from demo_qc.load import open_video_source

        source = open_video_source(definition["dataset"], definition.get("revision"))
    video, eps, fps, cam_keys = source
    cams = [resolve_camera(c, cam_keys) for c in cameras]
    length = dict(zip(eps["episode_index"].astype(int), eps["length"].astype(int), strict=True))
    rows = []
    for ep in ids:
        duration = (length[ep] - 1) / fps
        frames = episode_frames(video, ep, cams, duration, {SETUPS[s][0] for s in setups}, max_side)
        for s in setups:
            tokens, calls = count_episode(backend, s, tasks[ep], frames[SETUPS[s][0]], duration, prompts)
            rows.append(
                {"dataset": definition["dataset"], "revision": definition.get("revision"), "episode_index": ep}
                | {"setup": s, "model": backend.model, "split": split, "input_tokens": tokens, "n_calls": calls}
                | {"prompts_sha": prompts_sha, "tool_commit": commit}
            )
    df = pd.DataFrame(rows)
    _atomic_write(out_path, lambda tmp: df.to_csv(tmp, index=False))
    summary = df.groupby("setup", sort=False)["input_tokens"].agg(episodes="size", mean="mean", max="max")
    return summary.reset_index()


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("judge", help="Judge task success with a vision-language model")
    p.add_argument("--backend", required=True, choices=["claude", "openai", "mock"])
    p.add_argument("--model", help="model id (claude default: claude-opus-5-5)")
    p.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1")
    p.add_argument("--setups", default=",".join(SETUPS), help="comma-separated (default: all four)")
    p.add_argument("--split", default="test", choices=["tune", "test"])
    p.add_argument("--sample", default="configs/sample.yaml")
    p.add_argument("--out", help="runs file (default results/judge/<dataset>/runs.jsonl)")
    p.add_argument("--max-usd", type=float, help="spending cap; required for paid backends")
    p.add_argument("--price-in", type=float, help="USD per million input tokens, if the model's price is not built in")
    p.add_argument("--price-out", type=float, help="USD per million output tokens")
    p.add_argument("--effort", default="medium", help="claude effort: low, medium, high, xhigh, max")
    p.add_argument("--cameras", default="front,top")
    p.add_argument("--limit", type=int, help="only the first N episodes")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prompts", default=DEFAULT_PROMPTS)
    p.add_argument("--count-only", action="store_true", help="count input tokens (free); generate nothing")
    p.set_defaults(func=_cmd_judge)


def _cmd_judge(args: argparse.Namespace) -> int:
    from demo_qc.labels import read_sample

    if args.count_only:
        return _cmd_count(args)
    if args.backend == "claude" and args.max_usd is None:  # before any client is created
        print("demo-qc judge: claude is a paid backend: set a spending cap with --max-usd", file=sys.stderr)
        return 2
    try:
        backend = make_backend(args.backend, args.model, args.base_url, args.effort, args.price_in, args.price_out)
        dataset = read_sample(args.sample)[1]["dataset"]
        out = args.out or f"results/judge/{dataset.replace('/', '__')}/runs.jsonl"
        t0 = time.perf_counter()
        result = run_judge(
            args.sample, [s.strip() for s in args.setups.split(",") if s.strip()], backend, out, args.max_usd,
            args.split, [c.strip() for c in args.cameras.split(",") if c.strip()], args.limit, args.workers,
            prompts_path=args.prompts,
        )  # fmt: skip
    except ValueError as e:
        print(f"demo-qc judge: {e}", file=sys.stderr)
        return 2
    note = " Stopped at the spending cap; rerun with a higher --max-usd to continue." if result["stopped"] else ""
    print(f"{out}: {result['judged']} episodes judged in {time.perf_counter() - t0:.0f} s; "
          f"${result['spent']:.2f} spent with {backend.model} so far.{note}")  # fmt: skip
    return 0


def _cmd_count(args: argparse.Namespace) -> int:
    from demo_qc.labels import read_sample

    try:
        backend = make_backend(args.backend, args.model, args.base_url, args.effort, args.price_in, args.price_out)
        dataset = read_sample(args.sample)[1]["dataset"]
        out = args.out or f"results/judge/{dataset.replace('/', '__')}/input_tokens_{args.split}.csv"
        setups = [s.strip() for s in args.setups.split(",") if s.strip()]
        cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
        summary = count_tokens_run(
            args.sample, setups, backend, out, args.split, cameras, args.limit, prompts_path=args.prompts
        )
    except ValueError as e:
        print(f"demo-qc judge: {e}", file=sys.stderr)
        return 2
    print(f"{out}: input tokens per episode with {backend.model} (counted, nothing generated)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    print("skeptic is a lower bound: its deciding call is counted without the two arguments.")
    return 0
