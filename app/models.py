"""The /analyze and /ws/analyze response contracts."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GenderPrediction = Literal["male", "female", "unknown"]
AgeBracketPrediction = Literal["18-30", "31-45", "46-60", "60+", "unknown"]
AudioQuality = Literal["good", "degraded", "insufficient"]

GENDER_LABELS: tuple[str, ...] = ("male", "female")
AGE_BRACKET_LABELS: tuple[str, ...] = ("18-30", "31-45", "46-60", "60+")


class Attribute(BaseModel):
    prediction: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: Attribute = Field(default_factory=Attribute)
    age_bracket: Attribute = Field(default_factory=Attribute)
    language: Attribute = Field(default_factory=Attribute)
    processing_ms: int = Field(default=0, ge=0)
    audio_quality: AudioQuality = "insufficient"


class StreamAnalyzeResponse(AnalyzeResponse):
    is_final: bool = False
    buffered_ms: int = Field(default=0, ge=0)
