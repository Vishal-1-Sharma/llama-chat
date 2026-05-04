-- Chat history persistence schema.
-- Idempotent: safe to run on every app start.

PRAGMA journal_mode = WAL;        -- Allow concurrent reads while writing.
PRAGMA synchronous = NORMAL;      -- Good durability/speed tradeoff.
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;       -- Wait up to 5s on lock contention.

CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    title        TEXT,
    created_at   INTEGER NOT NULL,    -- unix epoch seconds
    updated_at   INTEGER NOT NULL,
    -- The slot this session is currently pinned to in llama-server.
    -- NULL means "not currently active" (cache may have been evicted).
    slot_id      INTEGER,
    -- Token count of full history; used for context-window decisions.
    token_count  INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sessions_user
    ON sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id)
                  ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN ('system','user','assistant')),
    content      TEXT NOT NULL,
    tokens       INTEGER,             -- approximate token count, nullable
    created_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages (session_id, id);
