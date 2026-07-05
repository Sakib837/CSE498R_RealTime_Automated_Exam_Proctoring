"""Pydantic schemas for API validation."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, field_validator


class AlertIn(BaseModel):
    t: str = Field(..., max_length=32)
    p: int = Field(..., ge=0, le=9999)
    c: float = Field(..., ge=0.0, le=1.0)
    ts: float = Field(..., ge=0.0)
    cam: str = Field(default="default", max_length=64)
    w: float = Field(default=3.0, ge=0.1, le=60.0)
    d: dict = Field(default_factory=dict)

    @field_validator("t")
    @classmethod
    def validate_alert_type(cls, v: str) -> str:
        allowed = {
            "HEAD_YAW", "HAND_PROXIMITY", "OBJECT_DETECTED", "STGCN_CHEAT",
        }
        if v not in allowed:
            raise ValueError(f"Unknown alert type: {v}")
        return v

    @field_validator("d")
    @classmethod
    def limit_details_size(cls, v: dict) -> dict:
        serialized = json.dumps(v, separators=(",", ":"))
        if len(serialized.encode("utf-8")) > 512:
            return {"truncated": True}
        return v


class AlertOut(BaseModel):
    id: int
    alert_type: str
    person_id: int
    confidence: float
    timestamp_sec: float
    camera_id: str
    window_sec: float
    details_json: Optional[str] = None
    created_at: str

    model_config = {"from_attributes": True}
