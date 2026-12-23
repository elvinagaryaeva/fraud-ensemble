"""Pydantic-схемы для Open Inference Protocol v2 (HTTP)."""

from __future__ import annotations

import math
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InputTensor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str                              # было: name: str = "input"
    shape: List[int] = Field(..., min_length=1, max_length=4)
    datatype: Literal["FP32", "FP64"]      # было: ... = "FP32"
    data: List[Any]

    @model_validator(mode="after")
    def _validate(self) -> "InputTensor":
        total = 1
        for d in self.shape:
            if d <= 0 or d > 10_000_000:
                raise ValueError("shape dimensions must be positive and reasonable")
            total *= d
        if len(self.data) != total:
            raise ValueError(
                f"data length {len(self.data)} does not match shape {self.shape}"
            )
        for x in self.data:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError("all elements in data must be numeric")
            if not math.isfinite(x):
                raise ValueError("data must be finite (no NaN/Inf)")
        return self


class InferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Optional[str] = None
    inputs: List[InputTensor] = Field(..., min_length=1, max_length=1)
    outputs: Optional[List[dict]] = None


class OutputTensor(BaseModel):
    name: str
    shape: List[int]
    datatype: str
    data: List[Any]


class InferenceResponse(BaseModel):
    model_name: str
    model_version: str
    id: Optional[str] = None
    outputs: List[OutputTensor]


class TensorSpec(BaseModel):
    name: str
    datatype: str
    shape: List[int]


class ModelMetadata(BaseModel):
    name: str
    versions: List[str]
    platform: str
    inputs: List[TensorSpec]
    outputs: List[TensorSpec]