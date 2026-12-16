"""Vision-language model backends for the judge. One provider per module; `make_backend` picks one.

A backend turns (system prompt, interleaved text and JPEG images, optional JSON schema) into a
`Completion` with token counts, cost and latency. `paid` backends must run under a spending cap.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

Parts = list[tuple[str, object]]  # ("text", str) or ("image", JPEG bytes), in order


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""  # the model that answered, as the provider reports it
    stop_reason: str = ""


class Backend(Protocol):
    name: str
    model: str
    paid: bool

    def complete(self, system: str, parts: Parts, schema: dict | None = None) -> Completion: ...


class MockBackend:
    """Deterministic fake model for tests and dry runs. Its verdicts are noise: never report them."""

    name, paid = "mock", False

    def __init__(self, model: str | None = None) -> None:
        self.model = model or "mock"

    def complete(self, system: str, parts: Parts, schema: dict | None = None) -> Completion:
        texts = " ".join(str(v) for k, v in parts if k == "text")
        n_img = sum(1 for k, _ in parts if k == "image")
        h = int(hashlib.sha1(f"{texts}|{n_img}".encode()).hexdigest(), 16)
        if schema is None:  # a panel argument
            text = f"Frame {1 + h % max(n_img, 1)} shows the end state."
        else:
            verdict = "success" if h % 2 else "failure"
            text = json.dumps({"verdict": verdict, "confidence": round(0.5 + (h % 50) / 100, 2), "reason": "mock"})
        return Completion(text, 100 * n_img + 50, 40, 0.0, 0.0, self.model, "end_turn")

    def count_tokens(self, system: str, parts: Parts, schema: dict | None = None) -> int:
        return 100 * sum(1 for k, _ in parts if k == "image") + 50


def make_backend(
    name: str,
    model: str | None = None,
    base_url: str | None = None,
    effort: str = "medium",
    price_in: float | None = None,
    price_out: float | None = None,
) -> Backend:
    if name == "mock":
        return MockBackend(model)
    if name == "claude":
        from demo_qc.backends.claude import ClaudeBackend

        return ClaudeBackend(model, effort=effort, price_in=price_in, price_out=price_out)
    if name == "openai":
        from demo_qc.backends.openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(model, base_url=base_url, price_in=price_in or 0.0, price_out=price_out or 0.0)
    raise ValueError(f"unknown backend {name!r}: use claude, openai or mock")
