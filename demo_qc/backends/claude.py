"""Claude through the Anthropic SDK. The key comes from ANTHROPIC_API_KEY.

Verdicts use structured outputs (`output_config.format` with a JSON schema); `output_config.effort`
sets how hard the model thinks. No server-side refusal fallback: it would let another model answer,
and the judge comparison must know which model gave each verdict. A refusal returns no text.
"""

from __future__ import annotations

import base64
import time

from demo_qc.backends import Completion, Parts

# USD per million tokens (input, output), as listed in the Claude API reference on 2026-11-30.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),  # for prompts of 100K tokens or fewer
    "claude-fable-5-2": (8.0, 40.0),
}
DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeBackend:
    name, paid = "claude", True

    def __init__(
        self,
        model: str | None = None,
        effort: str = "medium",
        price_in: float | None = None,
        price_out: float | None = None,
        max_tokens: int = 16000,
        client=None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        if price_in is None or price_out is None:
            if self.model not in PRICES:
                raise ValueError(f"no price known for {self.model}; pass --price-in and --price-out (USD per MTok)")
            price_in, price_out = PRICES[self.model]
        self.price = (float(price_in), float(price_out))
        self.effort, self.max_tokens = effort, max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    @staticmethod
    def _messages(parts: Parts) -> list[dict]:
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                data = base64.standard_b64encode(value).decode("utf-8")
                source = {"type": "base64", "media_type": "image/jpeg", "data": data}
                content.append({"type": "image", "source": source})
        return [{"role": "user", "content": content}]

    def _output_config(self, schema: dict | None) -> dict:
        config: dict = {"effort": self.effort}
        if schema is not None:
            config["format"] = {"type": "json_schema", "schema": schema}
        return config

    def count_tokens(self, system: str, parts: Parts, schema: dict | None = None) -> int:
        """Input tokens of the request `complete` would send. Token counting does not generate."""
        resp = self.client.messages.count_tokens(
            model=self.model, system=system, messages=self._messages(parts), output_config=self._output_config(schema)
        )
        return int(resp.input_tokens)

    def complete(self, system: str, parts: Parts, schema: dict | None = None) -> Completion:
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=self._messages(parts),
            output_config=self._output_config(schema),
        )
        latency = time.perf_counter() - t0
        u = resp.usage
        # Cache tokens are billed below the input price; counting them as input keeps the cap on the safe side.
        cached = (getattr(u, "cache_creation_input_tokens", 0) or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0)
        in_tok, out_tok = (u.input_tokens or 0) + cached, u.output_tokens or 0
        cost = (in_tok * self.price[0] + out_tok * self.price[1]) / 1e6
        refused = resp.stop_reason == "refusal"
        text = "" if refused else next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        return Completion(text, in_tok, out_tok, cost, latency, resp.model or self.model, str(resp.stop_reason))
