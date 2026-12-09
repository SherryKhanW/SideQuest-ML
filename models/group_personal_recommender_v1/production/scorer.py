"""Production-preparation utilities for a separate per-person group scorer.

This module contains no pretrained user vectors. Fit an individual model only
from that user's real Yes/No feedback and the app's versioned activity feature
matrix. Until every member has sufficient usable history, return ``None`` from
``rank_group_candidates`` and let the application use its approved cold-start
ranker.

The activity feature matrix must be versioned by the caller. The current
SideQuest v1 app schema is 21D: 12 category values, price, and 8 vibe values.
It is not interchangeable with the 13+8 PCA feature schema used by the
synthetic experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class IndividualPreferenceModel:
    """One participant's independently fit logistic coefficients."""

    coefficients: np.ndarray
    intercept: float
    feature_schema_version: str
    interaction_count: int
    regularization_c: float

    def predict_yes(self, item_features: np.ndarray) -> np.ndarray:
        """Estimate this person's P(Yes) for rows in the same feature schema."""
        features = _feature_matrix(item_features)
        if features.shape[1] != self.coefficients.shape[0]:
            raise ValueError("Activity feature width does not match this person's model.")
        logits = features @ self.coefficients + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def _feature_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Activity features must be a two-dimensional matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Activity features must be finite; impute unknowns in the versioned feature adapter.")
    return matrix


def fit_individual_model(
    activity_features: np.ndarray,
    votes: np.ndarray,
    *,
    regularization_c: float,
    minimum_interactions: int,
    feature_schema_version: str,
) -> IndividualPreferenceModel | None:
    """Fit one person's model from real observed interactions only.

    Return ``None`` when the user has too few observations or has only one vote
    class. The caller should then use the approved cold-start ranker. The
    required regularization and history threshold are deliberately explicit;
    neither has been selected using real user data yet.

    ``activity_features`` contains one row for each exposed activity in this
    user's history. ``votes`` contains binary values (Yes=1, No=0) for those
    same rows. Unseen activities must not be included as No labels.
    """
    features = _feature_matrix(activity_features)
    labels = np.asarray(votes, dtype=int).reshape(-1)
    if len(features) != len(labels):
        raise ValueError("There must be exactly one vote for each activity feature row.")
    if not feature_schema_version:
        raise ValueError("A feature schema version is required.")
    if regularization_c <= 0:
        raise ValueError("regularization_c must be positive.")
    if minimum_interactions < 2:
        raise ValueError("minimum_interactions must be at least two.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Votes must be binary: Yes=1 and No=0.")
    if len(labels) < minimum_interactions or len(np.unique(labels)) < 2:
        return None

    estimator = LogisticRegression(
        C=regularization_c,
        max_iter=1_000,
        solver="lbfgs",
    )
    estimator.fit(features, labels)
    return IndividualPreferenceModel(
        coefficients=estimator.coef_[0].astype(float),
        intercept=float(estimator.intercept_[0]),
        feature_schema_version=feature_schema_version,
        interaction_count=len(labels),
        regularization_c=float(regularization_c),
    )


def required_yes_count(group_size: int, threshold: float = 0.75) -> int:
    """Convert a fractional agreement rule to the integer Yes-vote threshold."""
    if group_size < 1:
        raise ValueError("group_size must be positive.")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1].")
    return min(group_size, ceil(threshold * group_size - 1e-12))


def probability_of_threshold(member_probabilities: np.ndarray, yes_count: int) -> float:
    """Poisson-binomial probability that at least ``yes_count`` say Yes.

    Assumes independent member responses conditional on the activity. Returns
    the tail probability of the supplied member probabilities. It is a
    calibrated group probability only if those individual probabilities are
    calibrated and the conditional-independence assumption is adequate.
    """
    probabilities = np.asarray(member_probabilities, dtype=float).reshape(-1)
    if len(probabilities) == 0:
        raise ValueError("At least one member probability is required.")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Member probabilities must be finite and between zero and one.")
    if not 1 <= yes_count <= len(probabilities):
        raise ValueError("yes_count must be between one and the group size.")

    # Distribution of the number of Yes votes, updated for one person at a time.
    distribution = np.zeros(len(probabilities) + 1, dtype=float)
    distribution[0] = 1.0
    processed = 0
    for probability in probabilities:
        updated = np.zeros_like(distribution)
        updated[:processed + 1] += distribution[:processed + 1] * (1.0 - probability)
        updated[1:processed + 2] += distribution[:processed + 1] * probability
        distribution = updated
        processed += 1
    return float(np.clip(distribution[yes_count:].sum(), 0.0, 1.0))


def rank_group_candidates(
    member_models: list[IndividualPreferenceModel | None],
    candidate_features: np.ndarray,
    *,
    threshold: float = 0.75,
    feature_schema_version: str,
) -> list[dict] | None:
    """Rank candidates by the probability of meeting the room's Yes threshold.

    Return ``None`` when any member lacks a fit model, signaling that the
    application must use its cold-start ranker. Results include candidate row
    indices and scores only; the API should not expose other members'
    individual probabilities.
    """
    if not member_models:
        raise ValueError("A group must contain at least one member.")
    if any(model is None for model in member_models):
        return None
    if not feature_schema_version:
        raise ValueError("A feature schema version is required.")
    features = _feature_matrix(candidate_features)
    models = [model for model in member_models if model is not None]
    if any(model.feature_schema_version != feature_schema_version for model in models):
        raise ValueError("All member models must match the candidate feature schema version.")

    needed = required_yes_count(len(models), threshold)
    member_scores = np.vstack([model.predict_yes(features) for model in models])
    group_scores = np.asarray([
        probability_of_threshold(member_scores[:, candidate_index], needed)
        for candidate_index in range(features.shape[0])
    ])
    order = np.argsort(-group_scores, kind="stable")
    return [
        {
            "candidate_index": int(candidate_index),
            "estimated_threshold_probability": float(group_scores[candidate_index]),
            "required_yes_count": needed,
        }
        for candidate_index in order
    ]
