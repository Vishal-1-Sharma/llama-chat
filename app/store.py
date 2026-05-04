"""
SQLite persistence for chat sessions and messages.

We use aiosqlite for async access and WAL mode (set in schema.sql) so
read queries don't block writes. For a 3-4 user load this is plenty —
SQLite handles thousands of req/s easily for this workload.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Optional

import aiosqlite


class ChatStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        schema = (Path(__file__).parent / "schema.sql").read_text()
        await self._db.executescript(schema)
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()

    # ── sessions ────────────────────────────────────────────────────

    async def create_session(self, user_id: str, title: str | None = None) -> str:
        assert self._db is not None
        session_id = str(uuid.uuid4())
        now = int(time.time())
        await self._db.execute(
            "INSERT INTO sessions (session_id, user_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, user_id, title, now, now),
        )
        await self._db.commit()
        return session_id

    async def get_session(self, session_id: str) -> Optional[dict]:
        assert self._db is not None
        async with self._db.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def list_sessions(self, user_id: str, limit: int = 50) -> list[dict]:
        assert self._db is not None
        async with self._db.execute(
            "SELECT session_id, title, created_at, updated_at, token_count "
            "FROM sessions WHERE user_id = ? "
            "ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]

    async def touch_session(self, session_id: str, slot_id: int | None) -> None:
        """Update updated_at and slot_id atomically."""
        assert self._db is not None
        await self._db.execute(
            "UPDATE sessions SET updated_at = ?, slot_id = ? WHERE session_id = ?",
            (int(time.time()), slot_id, session_id),
        )
        await self._db.commit()

    async def delete_session(self, session_id: str) -> None:
        assert self._db is not None
        await self._db.execute(
            "DELETE FROM sessions WHERE session_id = ?", (session_id,)
        )
        await self._db.commit()

    # ── messages ────────────────────────────────────────────────────

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tokens: int | None = None,
    ) -> int:
        assert self._db is not None
        now = int(time.time())
        cur = await self._db.execute(
            "INSERT INTO messages (session_id, role, content, tokens, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, tokens, now),
        )
        msg_id = cur.lastrowid
        # Bump token_count and updated_at on the parent session.
        if tokens:
            await self._db.execute(
                "UPDATE sessions SET token_count = token_count + ?, updated_at = ? "
                "WHERE session_id = ?",
                (tokens, now, session_id),
            )
        await self._db.commit()
        return msg_id  # type: ignore

    async def get_messages(self, session_id: str) -> list[dict]:
        assert self._db is not None
        async with self._db.execute(
            "SELECT role, content, tokens, created_at FROM messages "
            "WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]
