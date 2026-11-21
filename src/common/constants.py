from __future__ import annotations

SEED = 42
LABELS = ["O", "B-HOS", "I-HOS"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}

