"""Session memory for ai-data-analyst.

A small JSON store of past analyses so follow-up questions can build on
earlier work ("and what about by region?"). Retrieval is token-overlap
scoring — no embeddings, no network — and a corrupt store is reset rather
than crashing the agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "what", "how",
    "by", "for", "our", "does", "do", "was", "were", "show", "me", "us",
}


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return words - _STOPWORDS


@dataclass
class MemoryEntry:
    question: str
    report_path: str
    summary: str
    key_numbers: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "report_path": self.report_path,
            "summary": self.summary,
            "key_numbers": self.key_numbers,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        return cls(
            question=data["question"],
            report_path=data["report_path"],
            summary=data["summary"],
            key_numbers=dict(data.get("key_numbers", {})),
        )


class Memory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: list[MemoryEntry] = self._load()

    def _load(self) -> list[MemoryEntry]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return [MemoryEntry.from_dict(item) for item in data]
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([e.to_dict() for e in self.entries], indent=2),
            encoding="utf-8",
        )

    def remember(
        self, question: str, report_path: str, summary: str, key_numbers: dict[str, float]
    ) -> MemoryEntry:
        entry = MemoryEntry(
            question=question,
            report_path=report_path,
            summary=summary,
            key_numbers=key_numbers,
        )
        self.entries.append(entry)
        self._save()
        return entry

    def recall(self, question: str, top_k: int = 3) -> list[MemoryEntry]:
        query_tokens = _tokens(question)
        if not query_tokens:
            return []
        scored = []
        for entry in self.entries:
            overlap = len(query_tokens & _tokens(entry.question))
            if overlap:
                scored.append((overlap, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def recent(self, n: int = 5) -> list[MemoryEntry]:
        return list(reversed(self.entries[-n:]))
