"""
Slot pool manager.

llama-server keeps a separate KV cache per slot. To get the chat-history
optimization (don't reprocess the conversation every turn), we pin each
session to a slot. When all slots are taken and a new session arrives,
we evict the least-recently-used session.

This is purely an in-memory bookkeeping layer — the actual KV cache lives
inside llama-server. We just decide WHICH slot a request should target.
"""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class SlotAssignment:
    slot_id: int
    # Whether this is a fresh slot (cache is cold, server will need to
    # process the full history) or a warm one we're reusing.
    is_warm: bool


class SlotPool:
    """LRU pool over a fixed set of slot IDs.

    Usage:
        pool = SlotPool(num_slots=4)
        async with pool.acquire(session_id) as assignment:
            # send request to llama-server with id_slot=assignment.slot_id
            ...
    """

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        # Ordered map: session_id -> slot_id. Order = LRU; oldest first.
        self._session_to_slot: "OrderedDict[str, int]" = OrderedDict()
        # Slots not currently assigned to any session.
        self._free_slots: list[int] = list(range(num_slots))
        # Per-slot lock so two requests for the same session don't
        # interleave and corrupt the slot's KV cache.
        self._slot_locks: dict[int, asyncio.Lock] = {
            i: asyncio.Lock() for i in range(num_slots)
        }
        self._pool_lock = asyncio.Lock()

    async def assign(self, session_id: str) -> SlotAssignment:
        """Return the slot this session should use.

        If the session already has a slot, return it warm.
        If there's a free slot, take it (cold).
        Otherwise, evict the LRU session and reuse its slot (cold).
        """
        async with self._pool_lock:
            # Case 1: existing assignment — warm cache hit.
            if session_id in self._session_to_slot:
                slot_id = self._session_to_slot.pop(session_id)
                self._session_to_slot[session_id] = slot_id  # move to end
                return SlotAssignment(slot_id=slot_id, is_warm=True)

            # Case 2: free slot available.
            if self._free_slots:
                slot_id = self._free_slots.pop(0)
                self._session_to_slot[session_id] = slot_id
                return SlotAssignment(slot_id=slot_id, is_warm=False)

            # Case 3: evict LRU. The OrderedDict's first item is oldest.
            evicted_session, slot_id = self._session_to_slot.popitem(last=False)
            self._session_to_slot[session_id] = slot_id
            return SlotAssignment(slot_id=slot_id, is_warm=False)

    def lock_for(self, slot_id: int) -> asyncio.Lock:
        """Per-slot serialization lock.

        We hold this for the duration of a single request to that slot,
        because llama-server's slot cache is mutated as tokens generate.
        Two parallel requests to the same slot would mangle each other.
        """
        return self._slot_locks[slot_id]

    def stats(self) -> dict:
        return {
            "num_slots": self.num_slots,
            "in_use": len(self._session_to_slot),
            "free": len(self._free_slots),
            "sessions": list(self._session_to_slot.keys()),
        }
