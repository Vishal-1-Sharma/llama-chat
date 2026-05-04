"""
FastAPI app for the chat service.

Endpoints:
  POST /sessions                     create a new chat session
  GET  /sessions?user_id=...         list sessions for a user
  GET  /sessions/{id}/messages       fetch full history
  POST /sessions/{id}/chat           send a message, stream the reply (SSE)
  DELETE /sessions/{id}              delete a session
  GET  /health                       liveness + llama-server check
  GET  /stats                        slot pool + queue stats

Auth note: this template uses a header `X-User-Id` for simplicity.
Replace with real auth (JWT, OAuth, etc.) before exposing publicly.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .context import build_prompt_messages, estimate_tokens
from .llama_client import LlamaClient
from .slot_pool import SlotPool
from .store import ChatStore

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("llama-chat")

# ── config (env-driven, sensible defaults) ─────────────────────────────

DB_PATH = os.environ.get("CHAT_DB_PATH", "/home/ec2-user/llama-chat/chat.db")
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:9301")
NUM_SLOTS = int(os.environ.get("NUM_SLOTS", "4"))
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "You are a helpful, concise assistant. Keep answers focused and clear.",
)

# ── lifecycle ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ChatStore(DB_PATH)
    await app.state.store.connect()
    app.state.llama = LlamaClient(LLAMA_URL, max_concurrent=NUM_SLOTS)
    app.state.pool = SlotPool(num_slots=NUM_SLOTS)

    # Wait for llama-server to come up. Systemd may start us in parallel.
    for attempt in range(30):
        if await app.state.llama.health():
            log.info("llama-server is healthy")
            break
        log.info("waiting for llama-server (attempt %d)", attempt + 1)
        await asyncio.sleep(2)
    else:
        log.error("llama-server never came up; serving will return 503")

    yield

    await app.state.llama.close()
    await app.state.store.close()


app = FastAPI(title="llama-chat", lifespan=lifespan)


# ── auth shim ──────────────────────────────────────────────────────────

def require_user(x_user_id: str | None = Header(default=None)) -> str:
    if not x_user_id:
        raise HTTPException(401, "missing X-User-Id header")
    return x_user_id


# ── models ─────────────────────────────────────────────────────────────

class CreateSessionReq(BaseModel):
    title: str | None = None


class ChatReq(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    max_tokens: int = Field(default=512, ge=16, le=1024)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


# ── endpoints ──────────────────────────────────────────────────────────

@app.get("/health")
async def health(request: Request):
    ok = await request.app.state.llama.health()
    return {"status": "ok" if ok else "degraded", "llama_server": ok}


@app.get("/stats")
async def stats(request: Request):
    return {"pool": request.app.state.pool.stats()}


@app.post("/sessions")
async def create_session(
    body: CreateSessionReq,
    request: Request,
    user_id: str = Depends(require_user),
):
    sid = await request.app.state.store.create_session(user_id, body.title)
    return {"session_id": sid}


@app.get("/sessions")
async def list_sessions(
    request: Request,
    user_id: str = Depends(require_user),
):
    return {"sessions": await request.app.state.store.list_sessions(user_id)}


@app.get("/sessions/{session_id}/messages")
async def get_messages(
    session_id: str,
    request: Request,
    user_id: str = Depends(require_user),
):
    sess = await request.app.state.store.get_session(session_id)
    if not sess or sess["user_id"] != user_id:
        raise HTTPException(404, "session not found")
    return {"messages": await request.app.state.store.get_messages(session_id)}


@app.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    request: Request,
    user_id: str = Depends(require_user),
):
    sess = await request.app.state.store.get_session(session_id)
    if not sess or sess["user_id"] != user_id:
        raise HTTPException(404, "session not found")
    await request.app.state.store.delete_session(session_id)
    return {"deleted": True}


@app.post("/sessions/{session_id}/chat")
async def chat(
    session_id: str,
    body: ChatReq,
    request: Request,
    user_id: str = Depends(require_user),
):
    """Stream the assistant's reply as Server-Sent Events.

    Flow:
      1. Validate session ownership.
      2. Persist the user message.
      3. Acquire a slot (warm if this session was here recently).
      4. Build the prompt with the sliding-window manager.
      5. Stream tokens from llama-server, forwarding to the client AND
         buffering for persistence.
      6. On completion, persist the full assistant reply.

    The per-slot lock ensures two concurrent requests for the same
    session can't interleave on the same slot.
    """
    store: ChatStore = request.app.state.store
    pool: SlotPool = request.app.state.pool
    llama: LlamaClient = request.app.state.llama

    sess = await store.get_session(session_id)
    if not sess or sess["user_id"] != user_id:
        raise HTTPException(404, "session not found")

    # Persist the user turn FIRST. If generation fails, the user message
    # is still saved — they can retry without retyping.
    await store.add_message(
        session_id, "user", body.message, tokens=estimate_tokens(body.message)
    )

    # Pull full history (now including the just-saved user message).
    history = await store.get_messages(session_id)
    prompt_messages, dropped = build_prompt_messages(
        [{"role": m["role"], "content": m["content"]} for m in history],
        system_prompt=DEFAULT_SYSTEM_PROMPT,
    )
    if dropped:
        log.info("session %s: dropped %d old messages to fit context",
                 session_id, dropped)

    assignment = await pool.assign(session_id)
    slot_lock = pool.lock_for(assignment.slot_id)

    async def event_stream():
        full_reply: list[str] = []
        try:
            # Per-slot serialization. If a previous request to this slot
            # is still streaming, this awaits it.
            async with slot_lock:
                # Tell client which slot they're on (debug aid).
                yield _sse({
                    "type": "meta",
                    "slot": assignment.slot_id,
                    "warm": assignment.is_warm,
                    "dropped": dropped,
                })
                async for token in llama.stream_chat(
                    messages=prompt_messages,
                    slot_id=assignment.slot_id,
                    max_tokens=body.max_tokens,
                    temperature=body.temperature,
                ):
                    full_reply.append(token)
                    yield _sse({"type": "token", "content": token})

                yield _sse({"type": "done"})
        except Exception as e:
            log.exception("generation failed")
            yield _sse({"type": "error", "error": str(e)})
        finally:
            # Persist whatever we got, even on partial failure.
            text = "".join(full_reply)
            if text:
                await store.add_message(
                    session_id, "assistant", text,
                    tokens=estimate_tokens(text),
                )
            await store.touch_session(session_id, assignment.slot_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering if proxied
        },
    )


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"
