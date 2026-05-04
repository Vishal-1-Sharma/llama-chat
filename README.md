# llama-chat — Llama 3.2 3B on EC2 t2.xlarge

A small but production-shaped chat service:

- **llama.cpp** (`llama-server`) for inference, with continuous batching and 4 parallel slots.
- **FastAPI** in front for sessions, persistence, and SSE streaming.
- **SQLite** (WAL) for chat history.
- **Slot affinity** — each session is pinned to a llama-server slot so the KV cache stays warm across turns. Subsequent messages skip prefill of the prior history.

## Hardware budget (t2.xlarge: 4 vCPU, 16 GiB RAM)

| Component | RAM |
|---|---|
| Llama 3.2 3B Q4_K_M weights | ~2.0 GiB |
| KV cache (8192 ctx, q8_0 K/V) | ~1.0 GiB |
| llama-server overhead | ~0.5 GiB |
| FastAPI + Python | ~0.2 GiB |
| OS + buffers | ~2 GiB |
| **Total used** | **~6 GiB** |
| Headroom | ~10 GiB |

You're nowhere near memory-bound. The bottleneck is CPU memory bandwidth.

## Realistic performance (3–4 users)

- Single-stream generation: **~6–10 tok/s** (Q4_K_M, 4 threads).
- With continuous batching, 4 simultaneous streams aggregate to ~15–22 tok/s — but each individual stream slows to ~3–5 tok/s.
- First message of a session: full prefill, ~2–6 s before first token.
- Subsequent messages in the same session: prefill is a few hundred ms because the prior context is already in the slot's KV cache.

T2's burstable CPU is the wildcard. If your team uses it heavily for hours on end, enable T2 Unlimited (5¢/vCPU-hour over baseline) or you'll throttle to ~13.5% of one vCPU. Watch `CPUCreditBalance` in CloudWatch.

## Deploy

```bash
# On your laptop:
scp -r llama-chat ec2-user@<ec2-host>:~/

# On the EC2 box (Amazon Linux 2023):
ssh ec2-user@<ec2-host>
cd ~/llama-chat
chmod +x scripts/bootstrap.sh
./scripts/bootstrap.sh
```

The bootstrap will:

1. Install build deps.
2. Clone + build llama.cpp with native CPU optimizations.
3. Download the Q4_K_M GGUF (~2 GB).
4. Create the Python venv and install requirements.
5. Install + enable both systemd units.
6. Start everything.

Total: ~10–15 minutes (the build is the slow part on a 4-vCPU box).

## Use

Create a session and send a message:

```bash
# 1. Create a session (returns {"session_id": "..."}).
SID=$(curl -sX POST http://<host>:9300/sessions \
    -H "X-User-Id: alice" \
    -H "Content-Type: application/json" \
    -d '{"title":"first chat"}' | jq -r .session_id)

# 2. Send a message and stream the reply.
curl -N -X POST http://<host>:9300/sessions/$SID/chat \
    -H "X-User-Id: alice" \
    -H "Content-Type: application/json" \
    -d '{"message":"Explain memory bandwidth in one paragraph."}'

# 3. Fetch full history.
curl -s http://<host>:9300/sessions/$SID/messages \
    -H "X-User-Id: alice" | jq

# 4. List all sessions for the user.
curl -s "http://<host>:9300/sessions" \
    -H "X-User-Id: alice" | jq

# 5. Slot pool stats (which sessions are warm right now).
curl -s http://<host>:9300/stats | jq
```

The SSE stream emits:

- `{"type":"meta","slot":N,"warm":true|false,"dropped":N}` — once at start
- `{"type":"token","content":"..."}` — many
- `{"type":"done"}` — at end
- `{"type":"error","error":"..."}` — on failure

## What was optimized, and why

| Concern | What we did |
|---|---|
| Memory | Q4_K_M weights + Q8 KV cache + `--mlock` + `--no-mmap` |
| Per-session memory | Slot affinity via `id_slot` + `cache_prompt` |
| Concurrency | `--parallel 4 --cont-batching` matches vCPU and user count |
| Admission control | FastAPI semaphore = NUM_SLOTS (no unbounded queueing) |
| Per-session correctness | Per-slot `asyncio.Lock` (no interleaved streams on one slot) |
| Long conversations | Sliding-window context manager drops oldest turns |
| Persistence | SQLite WAL, user message saved before generation runs |
| Crash recovery | `Restart=on-failure`, slot-save-path for KV checkpoints |
| Streaming UX | SSE forwarding, `X-Accel-Buffering: no` |
| Resource isolation | `OOMScoreAdjust=-200` so app crash doesn't take llama down |

## What I deliberately did NOT do

- **Multiple uvicorn workers** — would split the SlotPool into N inconsistent views. One worker is correct here. If you ever scale, move the session→slot map to Redis and shard upstream.
- **Redis** — total overkill for 3–4 users. SQLite WAL handles this load with room to spare.
- **vLLM / TGI** — these need GPUs to shine. On CPU, llama.cpp wins.
- **Real auth** — `X-User-Id` is a stub. Plug in JWT/OAuth before any external exposure.
- **HTTPS** — terminate TLS at an ALB or nginx reverse proxy in front.

## Tuning levers if it's too slow

1. **Drop to Llama 3.2 1B** — same architecture, 3× faster, edit one line in `llama-server.service`.
2. **Lower `--parallel` to 2** — gives each slot 4096 ctx and ~2× single-stream speed at the cost of queueing more.
3. **Cap `max_tokens`** in the request — the user-facing latency is response_length / tok_per_sec.
4. **Move off t2** — t3.xlarge or m6i.xlarge cost similar but don't burst-throttle.
