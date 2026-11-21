from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class CommentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Binh luan khong duoc de trong")
        return value


class PredictRequest(CommentRequest):
    model: str = "visobert_context_final"


class CompareRequest(CommentRequest):
    pass

