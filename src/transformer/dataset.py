from __future__ import annotations

import torch
from torch.utils.data import Dataset

from src.common.constants import LABEL_TO_ID
from src.data.processing import bio_labels_for_offsets
from src.data.schema import SpanExample


class EncodedSpanDataset(Dataset):
    def __init__(self, examples: list[SpanExample], tokenizer, max_length: int = 128):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "Can fast tokenizer co offset_mapping de dinh vi span chinh xac. "
                "Hay dung AutoTokenizer(..., use_fast=True)."
            )
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        encoding = self.tokenizer(
            example.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = [tuple(pair) for pair in encoding.pop("offset_mapping")]
        string_labels = bio_labels_for_offsets(offsets, example.gold_chars)
        labels = [
            -100 if start == end else LABEL_TO_ID[label]
            for (start, end), label in zip(offsets, string_labels)
        ]
        item = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encoding.items()
        }
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        item["offsets"] = torch.tensor(offsets, dtype=torch.long)
        item["sample_index"] = torch.tensor(index, dtype=torch.long)
        return item

