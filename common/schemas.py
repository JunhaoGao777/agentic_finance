"""Pydantic schemas for structured extraction.

These are the "output contracts" each LangGraph node fills in. Using typed
schemas instead of free text is what makes a pipeline reliable enough to
deploy — exactly the NER / classification / extraction work IB NLP roles ask for.
"""
from typing import Literal

from pydantic import BaseModel, Field


class Entities(BaseModel):
    """Named entities pulled from a financial document (NER)."""

    companies: list[str] = Field(default_factory=list, description="Company / organisation names")
    tickers: list[str] = Field(default_factory=list, description="Stock tickers if present")
    people: list[str] = Field(default_factory=list, description="Named people")
    amounts: list[str] = Field(default_factory=list, description="Money amounts, e.g. 'USD 2.4bn'")
    dates: list[str] = Field(default_factory=list, description="Dates or periods mentioned")


class Classification(BaseModel):
    """Document type / topic classification."""

    category: Literal["news", "earnings_report", "regulatory_filing", "research_note", "other"]
    reason: str = Field(description="One short sentence on why this category")


class Summary(BaseModel):
    summary: str = Field(description="2-3 sentence plain summary")
    key_points: list[str] = Field(default_factory=list, description="Bullet-point takeaways")


class Sentiment(BaseModel):
    label: Literal["positive", "neutral", "negative"]
    score: float = Field(ge=-1.0, le=1.0, description="-1 very negative .. +1 very positive")
    rationale: str = Field(description="One short sentence justifying the score")
