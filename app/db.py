from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-я0-9_]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text)}


@dataclass(frozen=True)
class MemoryRow:
    id: int
    tg_user_id: int
    category: str
    key: str
    value: str
    fact_text: str
    confidence: float
    source_msg_id: int | None
    last_seen_at: str


class Database:
    def __init__(self, path: str):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tg_user_id INTEGER NOT NULL,
                tg_chat_id INTEGER NOT NULL,
                tg_msg_id INTEGER,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_user_created
                ON messages (tg_user_id, created_at);

            CREATE TABLE IF NOT EXISTS memory_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tg_user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                confidence REAL NOT NULL,
                source_msg_id INTEGER,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                expires_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(tg_user_id, category, key, value)
            );

            CREATE INDEX IF NOT EXISTS idx_memory_user_active
                ON memory_items (tg_user_id, is_active, last_seen_at);

            CREATE TABLE IF NOT EXISTS conversation_summaries (
                tg_user_id INTEGER NOT NULL,
                tg_chat_id INTEGER NOT NULL,
                summary_text TEXT NOT NULL,
                message_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tg_user_id, tg_chat_id)
            );

            CREATE TABLE IF NOT EXISTS yuka_state (
                tg_user_id INTEGER NOT NULL,
                tg_chat_id INTEGER NOT NULL,
                mood TEXT NOT NULL DEFAULT 'нейтральная',
                last_proactive_at TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tg_user_id, tg_chat_id)
            );
            """
        )
        # Migrate: add embedding column if missing
        try:
            cur.execute("ALTER TABLE memory_items ADD COLUMN embedding BLOB")
            self._conn.commit()
        except sqlite3.OperationalError:
            pass  # column already exists

    def add_message(
        self,
        *,
        tg_user_id: int,
        tg_chat_id: int,
        tg_msg_id: int | None,
        role: str,
        text: str,
    ) -> int:
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO messages (tg_user_id, tg_chat_id, tg_msg_id, role, text, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (tg_user_id, tg_chat_id, tg_msg_id, role, text, utc_now_iso()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_recent_messages(self, tg_user_id: int, limit: int = 12) -> list[dict[str, Any]]:
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT role, text, created_at
            FROM messages
            WHERE tg_user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (tg_user_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def deactivate_conflicting_values(
        self,
        *,
        tg_user_id: int,
        category: str,
        key: str,
        keep_value: str,
    ) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            UPDATE memory_items
            SET is_active = 0
            WHERE tg_user_id = ?
              AND category = ?
              AND key = ?
              AND value != ?
            """,
            (tg_user_id, category, key, keep_value),
        )
        self._conn.commit()

    def upsert_memory_fact(
        self,
        *,
        tg_user_id: int,
        category: str,
        key: str,
        value: str,
        fact_text: str,
        confidence: float,
        source_msg_id: int | None,
        expires_at: str | None = None,
        embedding: bytes | None = None,
    ) -> None:
        now = utc_now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO memory_items (
                tg_user_id, category, key, value, fact_text,
                confidence, source_msg_id, created_at, last_seen_at, expires_at, is_active, embedding
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(tg_user_id, category, key, value)
            DO UPDATE SET
                fact_text = excluded.fact_text,
                confidence = CASE
                    WHEN excluded.confidence > memory_items.confidence THEN excluded.confidence
                    ELSE memory_items.confidence
                END,
                source_msg_id = excluded.source_msg_id,
                last_seen_at = excluded.last_seen_at,
                expires_at = excluded.expires_at,
                is_active = 1,
                embedding = COALESCE(excluded.embedding, memory_items.embedding)
            """,
            (
                tg_user_id, category, key, value, fact_text,
                confidence, source_msg_id, now, now, expires_at, embedding,
            ),
        )
        self._conn.commit()

    def count_messages(self, tg_user_id: int) -> int:
        cur = self._conn.cursor()
        return cur.execute(
            "SELECT COUNT(*) FROM messages WHERE tg_user_id = ?", (tg_user_id,)
        ).fetchone()[0]

    def get_older_messages(self, tg_user_id: int, window_size: int, max_older: int = 30) -> list[dict]:
        """Messages older than the context window, chronological order."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT role, text FROM messages
            WHERE tg_user_id = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (tg_user_id, max_older, window_size),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_summary(self, tg_user_id: int, tg_chat_id: int) -> tuple[str, int] | None:
        cur = self._conn.cursor()
        row = cur.execute(
            "SELECT summary_text, message_count FROM conversation_summaries WHERE tg_user_id = ? AND tg_chat_id = ?",
            (tg_user_id, tg_chat_id),
        ).fetchone()
        return (row["summary_text"], row["message_count"]) if row else None

    def save_summary(self, tg_user_id: int, tg_chat_id: int, text: str, count: int) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO conversation_summaries (tg_user_id, tg_chat_id, summary_text, message_count, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tg_user_id, tg_chat_id) DO UPDATE SET
                summary_text = excluded.summary_text,
                message_count = excluded.message_count,
                updated_at = excluded.updated_at
            """,
            (tg_user_id, tg_chat_id, text, count, utc_now_iso()),
        )
        self._conn.commit()

    def get_mood(self, tg_user_id: int, tg_chat_id: int) -> str:
        cur = self._conn.cursor()
        row = cur.execute(
            "SELECT mood FROM yuka_state WHERE tg_user_id = ? AND tg_chat_id = ?",
            (tg_user_id, tg_chat_id),
        ).fetchone()
        return row["mood"] if row else "нейтральная"

    def set_mood(self, tg_user_id: int, tg_chat_id: int, mood: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO yuka_state (tg_user_id, tg_chat_id, mood, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(tg_user_id, tg_chat_id) DO UPDATE SET
                mood = excluded.mood,
                updated_at = excluded.updated_at
            """,
            (tg_user_id, tg_chat_id, mood, utc_now_iso()),
        )
        self._conn.commit()

    def clear_user_data(self, tg_user_id: int) -> dict:
        cur = self._conn.cursor()
        msg_count = cur.execute("DELETE FROM messages WHERE tg_user_id = ?", (tg_user_id,)).rowcount
        mem_count = cur.execute("DELETE FROM memory_items WHERE tg_user_id = ?", (tg_user_id,)).rowcount
        cur.execute("DELETE FROM conversation_summaries WHERE tg_user_id = ?", (tg_user_id,))
        cur.execute("DELETE FROM yuka_state WHERE tg_user_id = ?", (tg_user_id,))
        self._conn.commit()
        return {"messages": msg_count, "memory": mem_count}

    def get_all_memory(self, tg_user_id: int) -> list[dict]:
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT category, key, value, fact_text, confidence
            FROM memory_items
            WHERE tg_user_id = ? AND is_active = 1
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY category, key
            """,
            (tg_user_id, utc_now_iso()),
        ).fetchall()
        return [dict(r) for r in rows]

    def forget_memory(self, tg_user_id: int, keyword: str) -> int:
        kw = f"%{keyword.lower()}%"
        cur = self._conn.cursor()
        n = cur.execute(
            """
            UPDATE memory_items SET is_active = 0
            WHERE tg_user_id = ? AND is_active = 1
              AND (LOWER(key) LIKE ? OR LOWER(value) LIKE ? OR LOWER(fact_text) LIKE ?)
            """,
            (tg_user_id, kw, kw, kw),
        ).rowcount
        self._conn.commit()
        return n

    def get_users_for_proactive(self, min_hours: int) -> list[dict]:
        """Private-chat users who were silent >= min_hours and haven't received a proactive recently."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT m.tg_user_id, m.tg_chat_id,
                   MAX(m.created_at) AS last_msg_at,
                   s.last_proactive_at
            FROM messages m
            LEFT JOIN yuka_state s
                ON s.tg_user_id = m.tg_user_id AND s.tg_chat_id = m.tg_chat_id
            WHERE m.role = 'user'
              AND m.tg_user_id = m.tg_chat_id
            GROUP BY m.tg_user_id, m.tg_chat_id
            HAVING (julianday('now') - julianday(last_msg_at)) * 24 >= ?
              AND (s.last_proactive_at IS NULL
                   OR (julianday('now') - julianday(s.last_proactive_at)) * 24 >= ?)
            """,
            (min_hours, min_hours),
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_proactive_sent(self, tg_user_id: int, tg_chat_id: int) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO yuka_state (tg_user_id, tg_chat_id, mood, last_proactive_at, updated_at)
            VALUES (?, ?, 'нейтральная', ?, ?)
            ON CONFLICT(tg_user_id, tg_chat_id) DO UPDATE SET
                last_proactive_at = excluded.last_proactive_at,
                updated_at = excluded.updated_at
            """,
            (tg_user_id, tg_chat_id, utc_now_iso(), utc_now_iso()),
        )
        self._conn.commit()

    def get_relevant_memory(
        self,
        tg_user_id: int,
        query: str,
        top_k: int,
        query_embedding: list[float] | None = None,
    ) -> list[MemoryRow]:
        import struct

        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT id, tg_user_id, category, key, value, fact_text, confidence, source_msg_id, last_seen_at, embedding
            FROM memory_items
            WHERE tg_user_id = ?
              AND is_active = 1
              AND (expires_at IS NULL OR expires_at > ?)
            """,
            (tg_user_id, utc_now_iso()),
        ).fetchall()

        q_tokens = _tokens(query)
        scored: list[tuple[float, sqlite3.Row]] = []

        for row in rows:
            sem_score = 0.0
            if query_embedding and row["embedding"]:
                fact_vec = struct.unpack(f"{len(row['embedding']) // 4}f", row["embedding"])
                dot = sum(a * b for a, b in zip(query_embedding, fact_vec))
                norm_q = sum(x * x for x in query_embedding) ** 0.5
                norm_f = sum(x * x for x in fact_vec) ** 0.5
                sem_score = dot / (norm_q * norm_f) if norm_q and norm_f else 0.0

            fact_tokens = _tokens(row["fact_text"])
            overlap = len(q_tokens.intersection(fact_tokens))
            lex_score = overlap / max(1, len(q_tokens))

            if query_embedding and row["embedding"]:
                score = sem_score * 0.7 + float(row["confidence"]) * 0.3
            else:
                score = lex_score * 0.6 + float(row["confidence"]) * 0.4

            scored.append((score, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [r for _, r in scored[:top_k]]
        return [
            MemoryRow(**{k: v for k, v in dict(r).items() if k != "embedding"})
            for r in selected
        ]
