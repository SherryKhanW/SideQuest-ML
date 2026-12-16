"""API ranking adapter for the experiment's individual-user model."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.catalog import CatalogSnapshot
from app.features import FEATURE_SCHEMA_VERSION
from models.group_personal_recommender_v1.production.scorer import (
    IndividualPreferenceModel,
    rank_group_candidates,
    required_yes_count,
)

RANKER_VERSION = "experiment_individual_logistic_product_v1"
MEMBER_COVER_SUFFIX = "+member_cover_v1"


def cover_members(
    ranked: list[int],
    category_of: dict[int, str | None],
    member_ids: list[str],
    member_categories: dict[str, list[str]] | None,
    deck_size: int,
) -> list[int]:
    """Choose a deck that holds at least one place from each member's chosen categories.

    ``ranked`` is the full group ranking, best first. Each member who chose categories gets the
    best-ranked place in one of them (members with the fewest such places go first, so a scarce
    pick isn't crowded out). The remaining slots follow the ranking, and the deck keeps rank order.
    A member is skipped if the pool has nothing in their categories or the deck is already full.
    """
    if not member_categories:
        return ranked[:deck_size]
    rank_of = {index: position for position, index in enumerate(ranked)}
    wanted = []
    for order, member_id in enumerate(member_ids):
        categories = set(member_categories.get(member_id) or [])
        if not categories:
            continue
        matches = [index for index in ranked if category_of.get(index) in categories]
        if matches:
            wanted.append((len(matches), order, categories, matches))
    wanted.sort(key=lambda item: (item[0], item[1]))

    picked: list[int] = []
    for _, _, categories, matches in wanted:
        if len(picked) >= deck_size:
            break
        if any(category_of.get(index) in categories for index in picked):
            continue   # an earlier pick already covers this member
        picked.append(matches[0])
    chosen = set(picked)
    for index in ranked:
        if len(chosen) >= deck_size:
            break
        chosen.add(index)
    return sorted(chosen, key=rank_of.__getitem__)


def score_candidates(
    catalog: CatalogSnapshot,
    member_models: dict[str, Any],
    member_ids: list[str],
    candidate_ids: list[str],
    threshold: float,
    deck_size: int,
    tie_break_seed: int,
    member_categories: dict[str, list[str]] | None = None,
) -> tuple[list[int], str, int]:
    """Rank exact-schema items using one separate embedding per member.

    A newly seen member's neutral zero vector contributes P(Yes)=0.5. The
    ranker does not fall back to catalog quality or share preferences across
    group members; a deterministic seeded tie order supplies the first
    cold-start deck.
    """
    needed = required_yes_count(len(member_ids), threshold)
    candidate_indices = list(dict.fromkeys(
        catalog.by_id[activity_id]
        for activity_id in candidate_ids
        if activity_id in catalog.by_id
    ))
    if not candidate_indices:
        return [], RANKER_VERSION, needed

    models: list[IndividualPreferenceModel] = []
    any_feedback = False
    for user_id in member_ids:
        raw = member_models.get(user_id)
        if (raw is None
                or raw["feature_schema_version"] != FEATURE_SCHEMA_VERSION
                or raw["model_status"] not in {"cold_start", "trained"}):
            raw = {
                "coefficients": np.zeros(catalog.features.shape[1]),
                "intercept": 0.0,
                "labeled_vote_count": 0,
            }
        coefficients = np.asarray(raw["coefficients"], dtype=np.float64)
        if coefficients.shape != (catalog.features.shape[1],):
            coefficients = np.zeros(catalog.features.shape[1], dtype=np.float64)
            raw = {**raw, "intercept": 0.0, "labeled_vote_count": 0}
        any_feedback |= int(raw.get("labeled_vote_count", 0)) > 0
        models.append(IndividualPreferenceModel(
            coefficients=coefficients,
            intercept=float(raw.get("intercept", 0.0)),
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            interaction_count=int(raw.get("labeled_vote_count", 0)),
        ))

    ranked = rank_group_candidates(
        models,
        catalog.features[candidate_indices],
        threshold=threshold,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        tie_break_seed=tie_break_seed,
    )
    ranked_indices = [candidate_indices[row["candidate_index"]] for row in ranked]
    if member_categories:
        category_of = {index: catalog.rows[index].get("activity_category") for index in ranked_indices}
        ordered = cover_members(ranked_indices, category_of, member_ids, member_categories, deck_size)
    else:
        ordered = ranked_indices[:deck_size]
    mode = "personalized" if any_feedback else "cold_start"
    return ordered, mode, needed
