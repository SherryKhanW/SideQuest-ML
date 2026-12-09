"""Group ranking orchestration over separate per-member models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.catalog import CatalogSnapshot
from app.features import FEATURE_SCHEMA_VERSION

RANKER_VERSION = "individual_logistic_threshold_v1"
COLD_START_RANKER_VERSION = "catalog_quality_diversity_cold_start_v1"


def _quality(row: dict[str, Any], max_log_reviews: float) -> float:
    rating = row.get("rating")
    count = row.get("rating_count")
    rating_score = min(max(float(rating or 0.0), 0.0), 5.0) / 5.0
    review_score = math.log1p(max(float(count or 0.0), 0.0)) / max(max_log_reviews, 1e-9)
    return 0.65 * rating_score + 0.35 * review_score


def cold_start_order(catalog: CatalogSnapshot, candidate_indices: list[int], deck_size: int) -> list[int]:
    """Transparent quality/diversity fallback; this is not personalized ML."""
    max_log_reviews = max(
        (math.log1p(max(float(catalog.rows[i].get("rating_count") or 0.0), 0.0))
         for i in candidate_indices),
        default=1.0,
    )
    scores = {i: _quality(catalog.rows[i], max_log_reviews) for i in candidate_indices}
    category_counts: dict[str, int] = {}
    chosen: list[int] = []
    remaining = set(candidate_indices)
    while remaining and len(chosen) < deck_size:
        best = max(
            remaining,
            key=lambda i: (
                scores[i] - 0.08 * category_counts.get(str(catalog.rows[i].get("activity_category")), 0),
                str(catalog.rows[i].get("master_id", "")),
            ),
        )
        chosen.append(best)
        category = str(catalog.rows[best].get("activity_category"))
        category_counts[category] = category_counts.get(category, 0) + 1
        remaining.remove(best)
    return chosen


def score_candidates(
    catalog: CatalogSnapshot,
    member_models: dict[str, Any],
    member_ids: list[str],
    candidate_ids: list[str],
    threshold: float,
    deck_size: int,
) -> tuple[list[int], str, int]:
    """Use all members' vectors or fall back for the whole group if any are cold."""
    from models.group_personal_recommender_v1.production.scorer import (
        IndividualPreferenceModel,
        rank_group_candidates,
        required_yes_count,
    )

    needed = required_yes_count(len(member_ids), threshold)
    candidate_indices = list(dict.fromkeys(
        catalog.by_id[activity_id]
        for activity_id in candidate_ids
        if activity_id in catalog.by_id
    ))
    if not candidate_indices:
        return [], COLD_START_RANKER_VERSION, needed

    models: list[IndividualPreferenceModel | None] = []
    for user_id in member_ids:
        raw = member_models.get(user_id)
        if (raw is None
                or raw["feature_schema_version"] != FEATURE_SCHEMA_VERSION
                or raw["model_status"] != "trained"):
            models.append(None)
            continue
        coefficients = np.asarray(raw["coefficients"], dtype=float)
        if coefficients.shape != (catalog.features.shape[1],):
            models.append(None)
            continue
        models.append(IndividualPreferenceModel(
            coefficients=coefficients,
            intercept=float(raw["intercept"]),
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            interaction_count=int(raw["labeled_vote_count"]),
            regularization_c=float(raw.get("regularization_c", 3.0)),
        ))

    if any(model is None for model in models):
        ordered = cold_start_order(catalog, candidate_indices, deck_size)
        return ordered, COLD_START_RANKER_VERSION, needed

    ranked = rank_group_candidates(
        models,
        catalog.features[candidate_indices],
        threshold=threshold,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
    )
    ordered = [candidate_indices[row["candidate_index"]] for row in ranked[:deck_size]]
    return ordered, RANKER_VERSION, needed
