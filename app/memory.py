from __future__ import annotations

import logging
import struct
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import Settings
from app.db import Database
from app.llm import OllamaClient

logger = logging.getLogger(__name__)

_ALLOWED_CATEGORIES = {"profile", "preference", "episode"}


def _pack_embedding(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


class MemoryService:
    def __init__(self, db: Database, llm: OllamaClient, settings: Settings):
        self._db = db
        self._llm = llm
        self._settings = settings

    async def retrieve_for_prompt(self, *, tg_user_id: int, user_text: str) -> list[str]:
        query_embedding: list[float] | None = None
        try:
            query_embedding = await self._llm.embed_text(user_text)
        except Exception:
            logger.debug("Embedding query failed, falling back to lexical search")

        rows = self._db.get_relevant_memory(
            tg_user_id=tg_user_id,
            query=user_text,
            top_k=self._settings.memory_top_k,
            query_embedding=query_embedding,
        )
        return [row.fact_text for row in rows]

    async def update_memory_from_dialogue(
        self,
        *,
        tg_user_id: int,
        source_msg_id: int | None,
        dialogue: list[dict[str, Any]],
    ) -> None:
        extracted = await self._llm.extract_facts(
            dialogue=[{"role": d["role"], "text": d["text"]} for d in dialogue]
        )
        for item in extracted:
            category = str(item.get("category", "")).strip().lower()
            key = str(item.get("key", "")).strip().lower().replace(" ", "_")
            value = str(item.get("value", "")).strip()
            fact_text = str(item.get("fact_text", "")).strip()
            confidence = float(item.get("confidence", 0.0) or 0.0)

            if category not in _ALLOWED_CATEGORIES:
                continue
            if not key or not value or not fact_text:
                continue
            if confidence < self._settings.memory_write_min_confidence:
                continue

            ttl_days = item.get("ttl_days")
            expires_at = None
            if category == "episode" and isinstance(ttl_days, int) and ttl_days > 0:
                expires_at = (datetime.now(timezone.utc) + timedelta(days=min(ttl_days, 30))).isoformat()

            if category in {"profile", "preference"}:
                self._db.deactivate_conflicting_values(
                    tg_user_id=tg_user_id,
                    category=category,
                    key=key,
                    keep_value=value,
                )

            embedding: bytes | None = None
            try:
                vec = await self._llm.embed_text(fact_text)
                embedding = _pack_embedding(vec)
            except Exception:
                logger.debug("Embedding fact failed, storing without embedding")

            self._db.upsert_memory_fact(
                tg_user_id=tg_user_id,
                category=category,
                key=key,
                value=value,
                fact_text=fact_text,
                confidence=confidence,
                source_msg_id=source_msg_id,
                expires_at=expires_at,
                embedding=embedding,
            )
