"""Bounded working and episodic memory for multi-step agent execution."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryTurn:
    role: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ConversationMemory:
    """Maintains bounded sliding-window working memory and key-value scratchpad."""

    def __init__(self, max_turns: int = 12) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self._turns: deque[MemoryTurn] = deque(maxlen=max_turns)
        self._scratchpad: dict[str, Any] = {}

    def add_turn(self, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        self._turns.append(MemoryTurn(role=role, content=content, metadata=metadata or {}))

    def set_fact(self, key: str, value: Any) -> None:
        self._scratchpad[key] = value

    def get_fact(self, key: str, default: Any = None) -> Any:
        return self._scratchpad.get(key, default)

    def recent_turns(self) -> list[dict[str, Any]]:
        return [asdict(turn) for turn in self._turns]

    def summary_context(self) -> str:
        return "\n".join(f"[{t.role}] {t.content}" for t in self._turns)

    def clear(self) -> None:
        self._turns.clear()
        self._scratchpad.clear()
