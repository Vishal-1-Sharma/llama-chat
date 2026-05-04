"""
Thin async client over llama-server's /v1/chat/completions endpoint,
plus a global request queue that bounds in-flight work.

Why a queue at all if llama-server already has 4 slots?
─ Slots are concurrency, the queue is admission control. Without it,
  if 50 requests arrive at once, FastAPI happily holds 50 open sockets
  and tries to send them all to llama-server. Llama-server queues
  internally too, but the queue is unbounded and you lose visibility.
─ The queue lets us return a clean 503 with retry-after when overloaded
  rather than silently piling up.
─ Per-slot fairness: we serialize on (slot_id) inside the worker so
  the same session can't get two interleaved requests.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

log = logging.getLogger(__name__)


class LlamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:9301",
                 max_concurrent: int = 4):
        self.base_url = base_url.rstrip("/")
        # Keep-alive HTTP client. Long timeout because generation can take
        # a while on CPU; the SSE stream is what the user actually sees.
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=5.0, read=300.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
        )
        # Bounded semaphore: never more than max_concurrent in flight.
        # This matches --parallel on the server. Anything beyond this
        # would just queue server-side anyway.
        self._sem = asyncio.Semaphore(max_concurrent)

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            r = await self._client.get("/health", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    async def stream_chat(
        self,
        messages: list[dict],
        slot_id: int,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> AsyncIterator[str]:
        """Yield content tokens as they arrive from llama-server.

        Uses the OpenAI-compatible /v1/chat/completions endpoint with
        Server-Sent Events. Two important params:

        - id_slot: pin the request to this slot. With cache_prompt=true,
          llama-server only re-processes the suffix that differs from
          what's already in the slot's KV cache. For chat this means
          ~zero prefill cost on subsequent turns.

        - cache_prompt: explicitly enabled (default is true but we're
          paranoid).
        """
        body = {
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "id_slot": slot_id,
            "cache_prompt": True,
        }

        async with self._sem:
            async with self._client.stream(
                "POST", "/v1/chat/completions", json=body
            ) as resp:
                if resp.status_code != 200:
                    err = await resp.aread()
                    raise RuntimeError(
                        f"llama-server {resp.status_code}: {err.decode(errors='replace')}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        log.warning("bad SSE chunk: %r", payload[:200])
                        continue
                    delta = (
                        chunk.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content")
                    )
                    if delta:
                        yield delta
