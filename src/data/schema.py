from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SpanExample:
    id: str
    text: str
    gold_chars: set[int]
    source: str = "vihos"
    split: str = "unknown"

    @property
    def sentence_label(self) -> int:
        return int(bool(self.gold_chars))

