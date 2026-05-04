"""
Context window manager.

Each slot gets ctx_size_per_slot tokens (8192 / 4 = 2048 in our config).
That has to hold: system prompt + full conversation + room for the
response. If we just kept appending, the slot would overflow and
llama-server would either truncate badly or refuse the request.

Strategy: rough sliding window.
  - Always keep the system prompt.
  - Always keep the last N user/assistant turn pairs that fit.
  - If older messages get dropped, the slot's KV cache for those
    positions becomes stale anyway — that's fine, llama-server will
    just reprocess the (smaller) trimmed history.

We use a cheap char-based token estimate (chars/4) instead of the real
tokenizer. For chat this is accurate enough (±15%) and avoids having
to ship the tokenizer to the FastAPI side.
"""
from __future__ import annotations

# Per-slot context = total ctx / parallel slots. Match llama-server config.
CTX_PER_SLOT = 2048
# Reserve room for the model's response.
RESPONSE_RESERVE = 512
# Safety margin for tokenizer estimation error.
SAFETY_MARGIN = 128
# Effective budget for input messages.
INPUT_BUDGET = CTX_PER_SLOT - RESPONSE_RESERVE - SAFETY_MARGIN  # 1408


def estimate_tokens(text: str) -> int:
    """Cheap heuristic: ~4 chars per token for English."""
    return max(1, len(text) // 4)


def build_prompt_messages(
    history: list[dict],
    system_prompt: str | None = None,
    budget: int = INPUT_BUDGET,
) -> tuple[list[dict], int]:
    """Trim history to fit budget. Returns (messages, dropped_count).

    `history` is oldest-first list of {role, content} dicts.
    System prompt (if any) is always preserved as the first message.
    Otherwise we drop oldest user/assistant pairs until we fit.
    """
    out: list[dict] = []
    used = 0

    if system_prompt:
        sys_msg = {"role": "system", "content": system_prompt}
        used += estimate_tokens(system_prompt) + 8  # role overhead
        out.append(sys_msg)

    # Walk newest -> oldest, accumulate until we hit the budget,
    # then reverse so the final list is in chronological order.
    kept_reverse: list[dict] = []
    for msg in reversed(history):
        cost = estimate_tokens(msg["content"]) + 8
        if used + cost > budget:
            break
        used += cost
        kept_reverse.append(msg)

    out.extend(reversed(kept_reverse))
    dropped = len(history) - len(kept_reverse)
    return out, dropped
