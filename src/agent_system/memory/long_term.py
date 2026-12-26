"""Week 10 Cross-Conversation User Memory Store (semantic, episodic, procedural)."""

import hashlib
import re
from datetime import UTC, datetime
from typing import Literal

from agent_system.contracts.schemas import UserMemoryRecord

_MEMORY_PATTERNS: list[tuple[re.Pattern[str], Literal["semantic", "procedural"], str]] = [
    (
        re.compile(
            r"\b(?:prefer|use|always|keep)\b[^.!\n]*(?:concise|bullet|short|brief)[^.!\n]*", re.I
        ),
        "procedural",
        "response_format",
    ),
    (
        re.compile(r"\b(?:my (?:role|focus|domain|team) is|i work on|i am a[n]?)\b[^.!\n]+", re.I),
        "semantic",
        "user_profile",
    ),
    (
        re.compile(r"\bremember(?:\s+that)?\s+([^.!\n]+)", re.I),
        "semantic",
        "explicit_note",
    ),
]


class LongTermUserMemoryStore:
    """In-process durable cross-conversation memory store keyed by user_id."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, UserMemoryRecord]] = {}

    def save(
        self,
        *,
        user_id: str,
        memory_type: Literal["semantic", "episodic", "procedural"],
        key: str,
        content: str,
        source_thread_id: str,
    ) -> UserMemoryRecord:
        now = datetime.now(UTC)
        mem_id = f"mem-{hashlib.sha256(f'{user_id}:{memory_type}:{key}'.encode()).hexdigest()[:12]}"
        rec = UserMemoryRecord(
            memory_id=mem_id,
            user_id=user_id,
            memory_type=memory_type,
            key=key,
            content=content.strip(),
            source_thread_id=source_thread_id,
            created_at=now,
        )
        user_bucket = self._records.setdefault(user_id, {})
        user_bucket[mem_id] = rec
        return rec

    def list_for_user(self, user_id: str) -> list[UserMemoryRecord]:
        items = list(self._records.get(user_id, {}).values())
        items.sort(key=lambda r: r.created_at, reverse=True)
        return items

    def extract_from_message(
        self,
        *,
        user_id: str,
        thread_id: str,
        message: str,
    ) -> list[UserMemoryRecord]:
        saved: list[UserMemoryRecord] = []
        for pattern, mtype, key in _MEMORY_PATTERNS:
            match = pattern.search(message)
            if match:
                raw = match.group(1) if match.lastindex else match.group(0)
                cleaned = raw.strip(" .,")
                if len(cleaned) >= 4:
                    saved.append(
                        self.save(
                            user_id=user_id,
                            memory_type=mtype,
                            key=key,
                            content=cleaned,
                            source_thread_id=thread_id,
                        )
                    )
        return saved

    def signature(self, user_id: str) -> str:
        items = sorted(
            (m for m in self.list_for_user(user_id) if m.memory_type in {"semantic", "procedural"}),
            key=lambda m: m.key,
        )
        return "|".join(f"{m.key}:{m.content}" for m in items)
