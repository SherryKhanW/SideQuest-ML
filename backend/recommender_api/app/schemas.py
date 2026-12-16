"""Validated internal request/response schemas for the room backend."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.features import FEATURE_SCHEMA_VERSION


class RecommendationRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=100)
    round_id: str = Field(min_length=1, max_length=100)
    # These IDs are server supplied normalized guest usernames, never client supplied.
    member_ids: list[str] = Field(min_length=2, max_length=5)
    threshold: float = Field(default=0.75, gt=0.0, le=1.0)
    eligible_activity_ids: list[str] = Field(min_length=1, max_length=20_000)
    exclude_activity_ids: list[str] = Field(default_factory=list, max_length=20_000)
    deck_size: int = Field(default=8, ge=1, le=30)
    feature_schema_version: str = Field(default=FEATURE_SCHEMA_VERSION, min_length=1, max_length=80)
    # Optional: each member's chosen activity categories from the room form, keyed by member ID.
    # When given, the deck first takes each member's best-ranked place in one of their own
    # categories, so nobody's picks are missing from it; the rest of the deck follows the ranking.
    member_categories: dict[str, list[str]] | None = Field(default=None, max_length=5)


class RecommendationItem(BaseModel):
    activity_id: str
    position: int


class RecommendationResponse(BaseModel):
    room_id: str
    round_id: str
    recommendations: list[RecommendationItem]
    eligible_pool_size: int
    required_yes_count: int
    mode: str
    ranker_version: str
    feature_schema_version: str


class FeedbackRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=100)
    round_id: str = Field(min_length=1, max_length=100)
    user_id: str = Field(min_length=1, max_length=100)
    activity_id: str = Field(min_length=1, max_length=100)
    vote: bool


class FeedbackResponse(BaseModel):
    status: str
    user_model_status: str
    labeled_vote_count: int

