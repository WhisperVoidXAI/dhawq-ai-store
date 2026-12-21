"""Thin Gemini client (OpenAI-compatible endpoint): chat with JSON output and embeddings."""
from __future__ import annotations

import asyncio
import json
import re
import time

import httpx

from .config import Settings


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


class LLM:
    def __init__(self, s: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.s = s
        self._transport = transport

    @property
    def enabled(self) -> bool:
        return self.s.ai_enabled

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.gemini_api_key}"}

    def _url(self, path: str) -> str:
        return self.s.base_url.rstrip("/") + path

    def _chat_body(self, prompt: str | list, temperature: float, system: str | None) -> dict:
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        return {"model": self.s.text_model, "messages": msgs, "temperature": temperature,
                "response_format": {"type": "json_object"}}

    # ---- async (used by the web app)
    async def chat_json(self, prompt: str | list, temperature: float = 0.3, system: str | None = None):
        body = self._chat_body(prompt, temperature, system)
        last: Exception | None = None
        async with httpx.AsyncClient(timeout=40, transport=self._transport) as c:
            for attempt in range(2):
                try:
                    r = await c.post(self._url("/chat/completions"), headers=self._headers(), json=body)
                    r.raise_for_status()
                    return parse_json(r.json()["choices"][0]["message"]["content"])
                except Exception as e:  # noqa: BLE001
                    last = e
                    await asyncio.sleep(1.5)
        raise RuntimeError(f"LLM call failed: {last}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=30, transport=self._transport) as c:
            r = await c.post(self._url("/embeddings"), headers=self._headers(),
                             json={"model": self.s.embed_model, "input": texts, "dimensions": self.s.embed_dim})
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]

    # ---- sync (used by offline scripts)
    def chat_json_sync(self, prompt: str, temperature: float = 0.3):
        r = httpx.post(self._url("/chat/completions"), headers=self._headers(),
                       json=self._chat_body(prompt, temperature, None), timeout=120)
        r.raise_for_status()
        return parse_json(r.json()["choices"][0]["message"]["content"])

    def embed_sync(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(6):
            try:
                r = httpx.post(self._url("/embeddings"), headers=self._headers(),
                               json={"model": self.s.embed_model, "input": texts, "dimensions": self.s.embed_dim},
                               timeout=60)
                r.raise_for_status()
                return [d["embedding"] for d in r.json()["data"]]
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(15 * (attempt + 1))   # free tier: back off on 429 per-minute limits
        return []
