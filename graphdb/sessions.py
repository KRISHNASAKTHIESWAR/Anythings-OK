"""
graphdb/sessions.py
Chat sessions and messages, stored in a local SQLite file (standard library only).
Kept apart from the Neo4j knowledge graph on purpose: chat history is not knowledge.
"""

import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(os.getenv("SESSIONS_DB", "") or Path(__file__).resolve().parent.parent / "data" / "sessions.db")
TITLE_MAX = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id                 TEXT PRIMARY KEY,
    title              TEXT NOT NULL,
    parent_session_id  TEXT,
    summary            TEXT,
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    session_id       TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'done',
    sources          TEXT,
    rewritten_query  TEXT,
    metrics          TEXT,
    created_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_session ON messages(session_id, created_at);
"""


_migrated = False


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that chat databases created by an earlier version do not have yet."""
    global _migrated
    if _migrated:
        return
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
    if "metrics" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN metrics TEXT")
    _migrated = True


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """One short-lived connection per call: safe across the API's worker threads."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.executescript(_SCHEMA)
        _migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _title_from(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= TITLE_MAX else one_line[: TITLE_MAX - 1].rstrip() + "…"


def _message(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["sources"] = json.loads(d["sources"]) if d["sources"] else []
    d["metrics"] = json.loads(d["metrics"]) if d.get("metrics") else None
    return d


def create_session(title: str = "New chat", parent_session_id: Optional[str] = None,
                   summary: Optional[str] = None) -> Dict[str, Any]:
    now = time.time()
    session = {"id": str(uuid.uuid4()), "title": title, "parent_session_id": parent_session_id,
               "summary": summary, "created_at": now, "updated_at": now}
    with _connect() as c:
        c.execute(
            "INSERT INTO sessions (id, title, parent_session_id, summary, created_at, updated_at) "
            "VALUES (:id, :title, :parent_session_id, :summary, :created_at, :updated_at)",
            session,
        )
    return session


def list_sessions(query: str = "") -> List[Dict[str, Any]]:
    """Newest first. A query matches titles and message text."""
    sql = "SELECT s.*, (SELECT count(*) FROM messages m WHERE m.session_id = s.id) AS message_count FROM sessions s"
    params: tuple = ()
    if query.strip():
        like = f"%{query.strip()}%"
        sql += " WHERE s.title LIKE ? OR EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.content LIKE ?)"
        params = (like, like)
    sql += " ORDER BY s.updated_at DESC"
    with _connect() as c:
        return [dict(r) for r in c.execute(sql, params)]


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """The session with its messages in order, or None."""
    with _connect() as c:
        row = c.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        session = dict(row)
        session["messages"] = [
            _message(r) for r in c.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at, rowid", (session_id,))
        ]
    return session


def rename_session(session_id: str, title: str) -> bool:
    title = _title_from(title) or "New chat"
    with _connect() as c:
        return c.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, session_id)).rowcount > 0


def delete_session(session_id: str) -> bool:
    with _connect() as c:
        return c.execute("DELETE FROM sessions WHERE id = ?", (session_id,)).rowcount > 0


def add_message(session_id: str, role: str, content: str = "", status: str = "done",
                sources: Optional[List[Any]] = None, rewritten_query: Optional[str] = None) -> Dict[str, Any]:
    """Append a message. The first user message also becomes the session title."""
    now = time.time()
    msg = {"id": str(uuid.uuid4()), "session_id": session_id, "role": role, "content": content,
           "status": status, "sources": json.dumps(sources) if sources else None,
           "rewritten_query": rewritten_query, "metrics": None, "created_at": now}
    with _connect() as c:
        c.execute(
            "INSERT INTO messages (id, session_id, role, content, status, sources, rewritten_query, metrics, created_at) "
            "VALUES (:id, :session_id, :role, :content, :status, :sources, :rewritten_query, :metrics, :created_at)",
            msg,
        )
        c.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        if role == "user":
            c.execute("UPDATE sessions SET title = ? WHERE id = ? AND title = 'New chat'",
                      (_title_from(content), session_id))
    return {**msg, "sources": sources or []}


def finish_message(message_id: str, content: str, status: str = "done",
                   metrics: Optional[Dict[str, Any]] = None) -> None:
    with _connect() as c:
        c.execute("UPDATE messages SET content = ?, status = ?, metrics = ? WHERE id = ?",
                  (content, status, json.dumps(metrics) if metrics else None, message_id))


def set_rewritten_query(message_id: str, text: str) -> None:
    """Remember the standalone version of a follow-up question (shown as "Searched for" in the UI)."""
    with _connect() as c:
        c.execute("UPDATE messages SET rewritten_query = ? WHERE id = ?", (text, message_id))


def recover_interrupted() -> int:
    """Answers left 'streaming' by a crash or restart can never finish; mark them as errors."""
    with _connect() as c:
        return c.execute(
            "UPDATE messages SET status = 'error', "
            "content = CASE WHEN content = '' THEN 'Interrupted: the server restarted before this answer finished.' ELSE content END "
            "WHERE status = 'streaming'"
        ).rowcount
