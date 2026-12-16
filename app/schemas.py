from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


def _validate_non_blank_comment(value: str) -> str:
    if not value.strip():
        raise ValueError("Binh luan khong duoc de trong")
    return value


class CommentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        return _validate_non_blank_comment(value)


class PredictRequest(CommentRequest):
    model: str = "visobert_context_final"


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)
    model: str = "visobert_context_final"

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        for item in values:
            if len(item) == 0 or len(item) > 2000:
                raise ValueError("Moi binh luan phai dai tu 1 den 2000 ky tu")
            _validate_non_blank_comment(item)
        return values


class CompareRequest(CommentRequest):
    pass

