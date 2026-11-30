"""VLM success judge: four setups, several backends.

Setups (same episodes, same camera, same image size):

* ``last``    the last frame only
* ``key3``    first, middle and last frame
* ``even8``   8 evenly spaced frames (first and last included)
* ``skeptic`` a panel on the 8 frames: an advocate argues success, a critic argues failure,
              and a judge reads both arguments, looks at the frames again, and decides.
              The panel uses the same frames as ``even8`` so the comparison isolates the
              effect of the debate, at 3x the calls.

Backends:

* ``anthropic``  Claude through the Anthropic SDK (default model ``claude-opus-5-5``),
                 JSON verdicts via structured outputs, refusal fallback opted in.
* ``openai``     any OpenAI-compatible server, e.g. vLLM or Ollama serving Qwen2.5-VL / Qwen3-VL
                 (``--base-url http://localhost:8000/v1``) or a hosted router.
* ``qwen``       an open VLM run in-process with ``transformers`` (Colab/Kaggle GPU).
* ``mock``       deterministic fake answers for tests and dry runs. Never use for results.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

SETUPS: dict[str, dict] = {
    "last": {"frames": "last", "panel": False},
    "key3": {"frames": "key3", "panel": False},
    "even8": {"frames": "even8", "panel": False},
    "skeptic": {"frames": "even8", "panel": True},
}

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

# USD per million tokens (input, output). Anthropic first-party prices as of 2026-11.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
}

# ---------------------------------------------------------------------------------------
# Prompts (configs/judge_prompts.yaml)
# ---------------------------------------------------------------------------------------

DEFAULT_PROMPTS = Path(__file__).resolve().parent.parent / "configs" / "judge_prompts.yaml"
PROMPT_KEYS = ("system", "frame_label", "judge", "advocate", "critic", "panel_judge")


def load_prompts(path: str | Path | None = None) -> dict:
    import yaml

    doc = yaml.safe_load(Path(path or DEFAULT_PROMPTS).read_text())
    missing = [k for k in PROMPT_KEYS if k not in doc]
    if missing:
        raise ValueError(f"Prompt file is missing {missing}")
    return {k: doc[k] for k in PROMPT_KEYS}


# ---------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------


def frame_times(duration_s: float, kind: str) -> list[float]:
    """Episode-relative sample times (s) for a frame set."""
    last = max(duration_s, 0.0)
    if kind == "last":
        return [last]
    if kind == "key3":
        return [0.0, last / 2, last]
    if kind == "even8":
        return list(np.linspace(0.0, last, 8))
    raise ValueError(f"Unknown frame set {kind!r}")


def tile(images: Sequence[np.ndarray]) -> np.ndarray:
    """Place same-moment views from several cameras side by side (heights matched)."""
    if len(images) == 1:
        return images[0]
    from PIL import Image

    h = min(im.shape[0] for im in images)
    resized = []
    for im in images:
        if im.shape[0] != h:
            w = int(round(im.shape[1] * h / im.shape[0]))
            im = np.asarray(Image.fromarray(im).resize((w, h)))
        resized.append(im)
    gap = np.full((h, 6, 3), 255, np.uint8)
    out = [resized[0]]
    for im in resized[1:]:
        out += [gap, im]
    return np.concatenate(out, axis=1)


def to_jpeg(img: np.ndarray, max_side: int, quality: int = 85) -> bytes:
    from PIL import Image

    im = Image.fromarray(img)
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@dataclass
class Frame:
    index: int  # 1-based position in the set shown to the model
    t: float
    jpeg: bytes


def frames_content(frames: Sequence[Frame], duration_s: float, label: str) -> list[tuple[str, object]]:
    """Interleave a text label before each image: ('text', str) | ('image', bytes)."""
    parts: list[tuple[str, object]] = []
    for f in frames:
        parts.append(("text", label.format(index=f.index, count=len(frames), t=f.t, duration=duration_s)))
        parts.append(("image", f.jpeg))
    return parts


# ---------------------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------------------


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""
    stop_reason: str = ""


class Backend:
    name = "base"
    model = ""

    def complete(self, system: str, parts: list[tuple[str, object]], schema: dict | None = None) -> Completion:
        raise NotImplementedError


class AnthropicBackend(Backend):
    """Claude via the Anthropic SDK. Credentials come from ANTHROPIC_API_KEY (or an `ant` profile)."""

    name = "anthropic"

    def __init__(self, model: str | None = None, effort: str = "medium", max_tokens: int = 16000):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or "claude-opus-5-5"
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, system, parts, schema=None) -> Completion:
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(value).decode()},
                })
        output_config: dict = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        t0 = time.time()
        # Server-side refusal fallback: if a safety classifier declines, the API re-runs the
        # request on Anthropic's recommended fallback model inside the same call.
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config=output_config,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        latency = time.time() - t0
        served_by = getattr(resp, "model", self.model) or self.model
        usage = resp.usage
        in_tok = (usage.input_tokens or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0) + (
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )
        out_tok = usage.output_tokens or 0
        price_in, price_out = PRICES.get(served_by, PRICES.get(self.model, (0.0, 0.0)))
        cost = (in_tok * price_in + out_tok * price_out) / 1e6
        if resp.stop_reason == "refusal":
            text = ""
        else:
            text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        return Completion(text, in_tok, out_tok, cost, latency, served_by, str(resp.stop_reason))


class OpenAICompatBackend(Backend):
    """Any OpenAI-compatible chat endpoint (vLLM, Ollama, LM Studio, hosted routers).

    For an open model on a Colab GPU:  vllm serve Qwen/Qwen2.5-VL-7B-Instruct --max-model-len 16384
    then  --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct
    Cost is computed from --price-in/--price-out (USD per million tokens), default 0.
    """

    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, price_in: float = 0.0, price_out: float = 0.0,
                 max_tokens: int = 600):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.model = model
        self.price = (price_in, price_out)
        self.max_tokens = max_tokens

    def complete(self, system, parts, schema=None) -> Completion:
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                url = "data:image/jpeg;base64," + base64.b64encode(value).decode()
                content.append({"type": "image_url", "image_url": {"url": url}})
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            max_tokens=self.max_tokens,
            temperature=0,
        )
        latency = time.time() - t0
        usage = resp.usage
        in_tok = getattr(usage, "prompt_tokens", 0) or 0
        out_tok = getattr(usage, "completion_tokens", 0) or 0
        cost = (in_tok * self.price[0] + out_tok * self.price[1]) / 1e6
        text = resp.choices[0].message.content or ""
        return Completion(text, in_tok, out_tok, cost, latency, self.model, resp.choices[0].finish_reason or "")


class QwenLocalBackend(Backend):
    """An open VLM run in-process with transformers (for a Colab/Kaggle GPU).

    Default `Qwen/Qwen2.5-VL-3B-Instruct` fits a free 16 GB T4. Larger models
    (Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct) need an L4/A100. Cost is GPU time x
    `gpu_usd_per_hour` (0 for free Colab); latency is what the comparison should report.
    """

    name = "qwen"

    def __init__(self, model: str | None = None, max_new_tokens: int = 400, gpu_usd_per_hour: float = 0.0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model = model or "Qwen/Qwen2.5-VL-3B-Instruct"
        self.processor = AutoProcessor.from_pretrained(self.model)
        self.net = AutoModelForImageTextToText.from_pretrained(self.model, torch_dtype="auto", device_map="auto")
        self.max_new_tokens = max_new_tokens
        self.gpu_usd_per_hour = gpu_usd_per_hour
        self._lock = threading.Lock()  # one GPU: run requests one at a time
        self._torch = torch

    def complete(self, system, parts, schema=None) -> Completion:
        from PIL import Image

        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                content.append({"type": "image", "image": Image.open(io.BytesIO(value)).convert("RGB")})
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        with self._lock:
            t0 = time.time()
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(self.net.device)
            with self._torch.inference_mode():
                out = self.net.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            new = out[:, inputs["input_ids"].shape[1]:]
            text = self.processor.batch_decode(new, skip_special_tokens=True)[0]
            latency = time.time() - t0
        in_tok, out_tok = int(inputs["input_ids"].shape[1]), int(new.shape[1])
        return Completion(text, in_tok, out_tok, latency / 3600 * self.gpu_usd_per_hour, latency, self.model, "")


class MockBackend(Backend):
    """Deterministic fake model for tests and pipeline dry runs. Its verdicts are noise."""

    name = "mock"

    def __init__(self, model: str | None = None):
        self.model = model or "mock"

    def complete(self, system, parts, schema=None) -> Completion:
        texts = " ".join(v for k, v in parts if k == "text")
        n_img = sum(1 for k, _ in parts if k == "image")
        h = int(hashlib.sha1((texts + str(n_img)).encode()).hexdigest(), 16)
        if schema is None:
            side = "succeeded" if "advocate" in texts.lower() else "failed"
            text = f"Frame {1 + h % max(n_img, 1)} suggests the robot {side}."
        else:
            verdict = "success" if h % 2 else "failure"
            text = json.dumps({"verdict": verdict, "confidence": round(0.5 + (h % 50) / 100, 2), "reason": "mock"})
        return Completion(text, 100 * n_img + 50, 40, 0.0, 0.0, self.model, "end_turn")


def make_backend(name: str, model: str | None = None, base_url: str | None = None, **kwargs) -> Backend:
    name = name.lower()
    if name == "anthropic":
        return AnthropicBackend(model=model, **kwargs)
    if name == "openai":
        if not model:
            raise ValueError("--model is required for the openai backend")
        return OpenAICompatBackend(model=model, base_url=base_url, **kwargs)
    if name == "qwen":
        return QwenLocalBackend(model=model, **kwargs)
    if name == "mock":
        return MockBackend(model=model)
    raise ValueError(f"Unknown backend {name!r}: use anthropic, openai, qwen or mock")


# ---------------------------------------------------------------------------------------
# Verdict parsing
# ---------------------------------------------------------------------------------------


def parse_verdict(text: str) -> dict:
    """Pull {verdict, confidence, reason} out of a model reply; tolerant of prose around JSON."""
    text = (text or "").strip()
    candidates = [text] + re.findall(r"\{.*?\}", text, flags=re.S) + re.findall(r"\{.*\}", text, flags=re.S)
    for c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and str(obj.get("verdict", "")).lower() in ("success", "failure"):
            conf = obj.get("confidence")
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                conf = None
            return {"verdict": obj["verdict"].lower(), "confidence": conf, "reason": str(obj.get("reason", ""))[:500]}
    m = re.search(r"\b(success|failure|succeeded|failed)\b", text, flags=re.I)
    if m:
        word = m.group(1).lower()
        return {"verdict": "success" if word.startswith("succ") else "failure", "confidence": None,
                "reason": text[:300], "parsed_loosely": True}
    return {"verdict": None, "confidence": None, "reason": text[:300]}


# ---------------------------------------------------------------------------------------
# Judging one episode
# ---------------------------------------------------------------------------------------


@dataclass
class JudgeResult:
    episode_index: int
    setup: str
    backend: str
    model: str
    verdict: str | None
    confidence: float | None
    reason: str
    n_calls: int
    n_images: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    served_by: list[str] = field(default_factory=list)
    arguments: dict | None = None
    error: str | None = None
    created_at: str = ""
    split: str = ""
    prompts_sha: str = ""
    tool_commit: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def judge_episode(
    backend: Backend,
    setup: str,
    task: str,
    frames: Sequence[Frame],
    duration_s: float,
    episode_index: int = -1,
    prompts: dict | None = None,
) -> JudgeResult:
    """Run one setup on pre-selected frames."""
    P = prompts or load_prompts()
    spec = SETUPS[setup]
    imgs = frames_content(frames, duration_s, P["frame_label"])
    system = P["system"]
    calls: list[Completion] = []
    arguments = None
    if not spec["panel"]:
        c = backend.complete(system, imgs + [("text", P["judge"].format(task=task))], VERDICT_SCHEMA)
        calls.append(c)
        final_text = c.text
    else:
        # Advocate and critic are independent, so they run in parallel.
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(backend.complete, system, imgs + [("text", P["advocate"].format(task=task))], None)
            fc = pool.submit(backend.complete, system, imgs + [("text", P["critic"].format(task=task))], None)
            adv, cri = fa.result(), fc.result()
        calls += [adv, cri]
        arguments = {"advocate": adv.text.strip(), "critic": cri.text.strip()}
        ask = P["panel_judge"].format(task=task, advocate=arguments["advocate"] or "(no argument)",
                                      critic=arguments["critic"] or "(no argument)")
        c = backend.complete(system, imgs + [("text", ask)], VERDICT_SCHEMA)
        calls.append(c)
        final_text = c.text
    parsed = parse_verdict(final_text)
    error = None
    if parsed["verdict"] is None:
        error = "refusal" if calls[-1].stop_reason == "refusal" else "unparseable reply"
    # Panel latency: the two arguments overlap, so wall time = max(arg) + judge.
    latency = (max(calls[0].latency_s, calls[1].latency_s) + calls[2].latency_s) if spec["panel"] else calls[0].latency_s
    return JudgeResult(
        episode_index=episode_index,
        setup=setup,
        backend=backend.name,
        model=backend.model,
        verdict=parsed["verdict"],
        confidence=parsed["confidence"],
        reason=parsed["reason"],
        n_calls=len(calls),
        n_images=len(frames) * len(calls),
        input_tokens=sum(c.input_tokens for c in calls),
        output_tokens=sum(c.output_tokens for c in calls),
        cost_usd=round(sum(c.cost_usd for c in calls), 6),
        latency_s=round(latency, 3),
        served_by=sorted({c.model for c in calls if c.model}),
        arguments=arguments,
        error=error,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


# ---------------------------------------------------------------------------------------
# Running all setups over the labeled episodes
# ---------------------------------------------------------------------------------------


def load_done(out_jsonl: Path) -> set[tuple[int, str, str]]:
    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("verdict") is not None:  # retry errors on the next run
                done.add((int(r["episode_index"]), r["setup"], r["model"]))
    return done


def episode_frames(ep, kinds: Sequence[str], cameras: Sequence[str] | None, max_side: int) -> dict[str, list[Frame]]:
    """Fetch every frame the requested setups need in one pass per camera."""
    from .load import resolve_camera

    cams = [resolve_camera(c, ep.camera_keys) for c in (cameras or [None])]
    duration = (ep.length - 1) / ep.fps
    wanted = {k: frame_times(duration, k) for k in kinds}
    all_times = sorted({round(t, 4) for ts in wanted.values() for t in ts})
    # `max_side` applies to each camera view; views are then placed side by side.
    per_cam = {cam: dict(zip(all_times, ep.frames(all_times, camera=cam, max_side=max_side))) for cam in cams}
    out = {}
    for k, ts in wanted.items():
        out[k] = [
            Frame(i + 1, t, to_jpeg(tile([per_cam[cam][round(t, 4)] for cam in cams]), max_side * len(cams)))
            for i, t in enumerate(ts)
        ]
    return out


class SpendCapReached(RuntimeError):
    pass


def spent_so_far(out_jsonl: Path, model: str) -> float:
    total = 0.0
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("model") == model:
                total += float(r.get("cost_usd") or 0.0)
    return total


def run_judge(
    sample_yaml: str | Path,
    setups: Sequence[str],
    backend: Backend,
    out_jsonl: str | Path,
    max_usd: float | None,
    split: str = "test",
    cameras: Sequence[str] | None = None,
    limit: int | None = None,
    workers: int = 4,
    max_side: int = 640,
    prompts_path: str | Path | None = None,
) -> dict:
    """Judge every sample episode in `split` with every setup; append to a JSONL (resumable).

    Spending cap: spend already recorded in the JSONL for this model counts. Before each
    episode the run estimates its cost from the episodes so far and stops if the estimate
    would cross `max_usd`. Paid backends must set a cap.
    """
    from .labels import read_sample
    from .load import DemoDataset
    from .provenance import config_hash, tool_commit

    for s in setups:
        if s not in SETUPS:
            raise ValueError(f"Unknown setup {s!r}; choose from {list(SETUPS)}")
    if max_usd is None and backend.name in ("anthropic", "openai"):
        raise ValueError("Set a spending cap with --max-usd before running a paid backend.")
    prompts = load_prompts(prompts_path)
    psha = config_hash(prompts)
    commit = tool_commit()
    sample, definition = read_sample(sample_yaml, split)
    ids = [int(i) for i in sample["episode_index"]]
    tasks = dict(zip(sample["episode_index"].astype(int), sample["task"]))
    if limit:
        ids = ids[:limit]
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_jsonl)
    todo = [(i, [s for s in setups if (i, s, backend.model) not in done]) for i in ids]
    todo = [(i, ss) for i, ss in todo if ss]
    spent0 = spent_so_far(out_jsonl, backend.model)
    print(f"{len(todo)} episodes to judge on split={split} ({len(ids) - len(todo)} done) with "
          f"{backend.name}:{backend.model}; spent so far ${spent0:.2f}" + (f", cap ${max_usd:.2f}" if max_usd else ""))
    if not todo:
        return {"judged": 0, "spent": spent0, "stopped": False}
    ds = DemoDataset(definition["dataset"], episodes=sorted({i for i, _ in todo}), download_videos=False,
                     revision=definition.get("revision"))
    lock = threading.Lock()
    state = {"n": 0, "cost": 0.0, "stopped": False, "reserved": 0.0}

    def work(item):
        ep_index, ss = item
        with lock:
            avg = state["cost"] / state["n"] if state["n"] else 0.0
            if max_usd is not None and spent0 + state["cost"] + state["reserved"] + avg > max_usd:
                state["stopped"] = True
                return
            state["reserved"] += avg
        ep = ds.episode(ep_index)
        task = tasks.get(ep_index) or ep.task
        duration = (ep.length - 1) / ep.fps
        try:
            frames = episode_frames(ep, sorted({SETUPS[s]["frames"] for s in ss}), cameras, max_side)
        except Exception as exc:
            logger.exception("frames failed for episode %s", ep_index)
            results = [JudgeResult(ep_index, s, backend.name, backend.model, None, None, "", 0, 0, 0, 0, 0.0, 0.0,
                                   error=f"frames: {exc}"[:300]) for s in ss]
        else:
            results = []
            for s in ss:
                try:
                    results.append(judge_episode(backend, s, task, frames[SETUPS[s]["frames"]], duration, ep_index, prompts))
                except Exception as exc:  # network/API errors: record and move on
                    logger.warning("judge failed: episode %s setup %s: %s", ep_index, s, exc)
                    results.append(JudgeResult(ep_index, s, backend.name, backend.model, None, None, "", 0, 0, 0, 0,
                                               0.0, 0.0, error=f"{type(exc).__name__}: {exc}"[:300]))
        for r in results:
            r.split, r.prompts_sha, r.tool_commit = split, psha, commit
            r.created_at = r.created_at or time.strftime("%Y-%m-%dT%H:%M:%S")
        with lock:
            with out_jsonl.open("a") as f:
                for r in results:
                    f.write(r.to_json() + "\n")
            state["reserved"] = max(0.0, state["reserved"] - avg)
            state["n"] += 1
            state["cost"] += sum(r.cost_usd for r in results)
            print(f"\r  {state['n']}/{len(todo)} episodes, ${spent0 + state['cost']:.2f} total", end="", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, todo))
    print()
    if state["stopped"]:
        print(f"Stopped at the spending cap (${max_usd:.2f}). Rerun with a higher --max-usd to continue.")
    if ds.video:
        ds.video.close()
    return {"judged": state["n"], "spent": spent0 + state["cost"], "stopped": state["stopped"]}
