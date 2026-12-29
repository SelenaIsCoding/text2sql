"""Pydantic models for trace analysis reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SchemaRecommendation(BaseModel):
    """A single recommendation to improve the database schema for LLM comprehension."""

    type: Literal["rename_column", "add_description", "add_foreign_key", "rename_table"]
    table: str
    column: str | None = None
    current_name: str | None = None
    suggested_name: str | None = None
    suggested_description: str | None = None
    evidence: str = Field(description="Why this recommendation was generated")
    trace_count: int = Field(description="How many traces support this recommendation")
    priority: Literal["high", "medium", "low"] = "medium"


class AnalysisReport(BaseModel):
    """Schema recommendations and aggregate failure information."""

    schema_recommendations: list[SchemaRecommendation] = Field(default_factory=list)
    summary: str = ""
    traces_analyzed: int = 0
    success_rate: float = 0.0
    top_failure_patterns: list[str] = Field(default_factory=list)
