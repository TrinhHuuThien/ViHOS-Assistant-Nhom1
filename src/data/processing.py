from __future__ import annotations

import ast
import unicodedata
from pathlib import Path
from typing import Iterable

import pandas as pd
import regex

from src.data.schema import SpanExample


TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}_]+|[^\s]", regex.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without deleting evidence-bearing symbols."""
    return regex.sub(r"[\t\r\f\v ]+", " ", unicodedata.normalize("NFC", text)).strip()


def parse_indices(raw: object) -> set[int]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {int(value) for value in raw}
    parsed = ast.literal_eval(str(raw))
    return {int(value) for value in parsed}


def validate_indices(text: str, indices: Iterable[int]) -> set[int]:
    result = {int(index) for index in indices}
    invalid = [index for index in result if index < 0 or index >= len(text)]
    if invalid:
        raise ValueError(f"Chi so span nam ngoai van ban: {invalid[:5]} / len={len(text)}")
    return result


def load_vihos_split(path: str | Path, split: str | None = None) -> list[SpanExample]:
    source_path = Path(path)
    frame = pd.read_csv(source_path)
    if "content" not in frame or "index_spans" not in frame:
        raise ValueError(f"CSV thieu cot content/index_spans: {source_path}")
    output: list[SpanExample] = []
    split_name = split or source_path.stem
    for position, row in frame.iterrows():
        text = str(row["content"])
        chars = validate_indices(text, parse_indices(row["index_spans"]))
        output.append(
            SpanExample(
                id=f"vihos-{split_name}-{position}",
                text=text,
                gold_chars=chars,
                source="vihos",
                split=split_name,
            )
        )
    return output


def load_prepared_csv(path: str | Path) -> list[SpanExample]:
    source_path = Path(path)
    frame = pd.read_csv(source_path)
    required = {"id", "text", "index_spans", "source", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV thieu cot {sorted(required - set(frame.columns))}: {source_path}")
    return [
        SpanExample(
            id=str(row.id),
            text=str(row.text),
            gold_chars=validate_indices(str(row.text), parse_indices(row.index_spans)),
            source=str(row.source),
            split=str(row.split),
        )
        for row in frame.itertuples(index=False)
    ]


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    matches = list(TOKEN_RE.finditer(text))
    return [match.group(0) for match in matches], [
        (match.start(), match.end()) for match in matches
    ]


def bio_labels_for_offsets(
    offsets: Iterable[tuple[int, int]], gold_chars: set[int]
) -> list[str]:
    labels: list[str] = []
    previous_positive = False
    previous_end = -1
    for start, end in offsets:
        positive = start != end and any(index in gold_chars for index in range(start, end))
        if not positive:
            labels.append("O")
            previous_positive = False
        else:
            connected = previous_positive and all(
                index in gold_chars for index in range(previous_end, start)
            )
            labels.append("I-HOS" if connected else "B-HOS")
            previous_positive = True
        previous_end = end
    return labels


def chars_from_offsets_and_labels(
    text: str,
    offsets: Iterable[tuple[int, int]],
    labels: Iterable[str],
) -> set[int]:
    pairs = list(zip(offsets, labels))
    selected: set[int] = set()
    selected_offsets: list[tuple[int, int]] = []
    for (start, end), label in pairs:
        if label != "O" and start != end:
            selected.update(range(start, end))
            selected_offsets.append((start, end))
    for (_, left_end), (right_start, _) in zip(selected_offsets, selected_offsets[1:]):
        gap = text[left_end:right_start]
        if gap and gap.isspace():
            selected.update(range(left_end, right_start))
    return selected


def indices_to_spans(text: str, indices: set[int]) -> list[dict[str, object]]:
    if not indices:
        return []
    spans: list[dict[str, object]] = []
    ordered = sorted(indices)
    start = previous = ordered[0]
    for index in ordered[1:]:
        if index != previous + 1:
            spans.append({"text": text[start : previous + 1], "start": start, "end": previous + 1})
            start = index
        previous = index
    spans.append({"text": text[start : previous + 1], "start": start, "end": previous + 1})
    return spans


def marked_text_to_example(marked: str) -> tuple[str, set[int]]:
    """Convert [[offensive span]] notation into raw text and character indices."""
    output: list[str] = []
    selected: set[int] = set()
    source_index = 0
    inside = False
    while source_index < len(marked):
        if marked.startswith("[[", source_index):
            if inside:
                raise ValueError(f"Khong ho tro span long nhau: {marked}")
            inside = True
            source_index += 2
            continue
        if marked.startswith("]]", source_index):
            if not inside:
                raise ValueError(f"Dong span khong co mo span: {marked}")
            inside = False
            source_index += 2
            continue
        if inside:
            selected.add(len(output))
        output.append(marked[source_index])
        source_index += 1
    if inside:
        raise ValueError(f"Span chua dong: {marked}")
    return "".join(output), selected

