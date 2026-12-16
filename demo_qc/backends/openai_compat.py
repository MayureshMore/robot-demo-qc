"""An open VLM behind an OpenAI-compatible endpoint, e.g. Qwen-VL served by vLLM or Ollama.

On a Colab GPU:  vllm serve Qwen/Qwen2.5-VL-7B-Instruct --max-model-len 16384
then:            demo-qc judge --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct

The cap only knows the prices it is given (--price-in/--price-out, USD per million tokens; default 0
for a free local server). With a price, the backend counts as paid and needs --max-usd.
"""

from __future__ import annotations

import base64
import os
import time

from demo_qc.backends import Completion, Parts


class OpenAICompatBackend:
    name = "openai"

    def __init__(
        self,
        model: str | None,
        base_url: str | None = None,
        price_in: float = 0.0,
        price_out: float = 0.0,
        max_tokens: int = 600,
        client=None,
    ) -> None:
        if not model:
            raise ValueError("the openai backend needs --model")
        self.model, self.max_tokens = model, max_tokens
        self.price = (float(price_in), float(price_out))
        self.paid = self.price != (0.0, 0.0)
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.client = client

    def complete(self, system: str, parts: Parts, schema: dict | None = None) -> Completion:
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                url = "data:image/jpeg;base64," + base64.b64encode(value).decode()
                content.append({"type": "image_url", "image_url": {"url": url}})
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            max_tokens=self.max_tokens,
            temperature=0,
        )
        latency = time.perf_counter() - t0
        in_tok = getattr(resp.usage, "prompt_tokens", 0) or 0
        out_tok = getattr(resp.usage, "completion_tokens", 0) or 0
        cost = (in_tok * self.price[0] + out_tok * self.price[1]) / 1e6
        choice = resp.choices[0]
        return Completion(
            choice.message.content or "", in_tok, out_tok, cost, latency, self.model, choice.finish_reason or ""
        )
