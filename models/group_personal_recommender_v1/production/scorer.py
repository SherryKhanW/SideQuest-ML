"""Cold-start individual logistic embeddings and experiment-matched ranking."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np


DEFAULT_LEARNING_RATE = 0.08
DEFAULT_UPDATE_STEPS = 8
L2_DECAY = 0.01


@dataclass(frozen=True)
class IndividualPreferenceModel:
    """One person's learned coefficients over the fixed experiment item space."""

    coefficients: np.ndarray
    intercept: float
    feature_schema_version: str
    interaction_count: int

    def predict_yes(self, item_features: np.ndarray) -> np.ndarray:
        features = _feature_matrix(item_features)
        if features.shape[1] != self.coefficients.shape[0]:
            raise ValueError("Activity feature width does not match the user's model.")
        logits = features @ self.coefficients + self.intercept
        return sigmoid(logits)


def sigmoid(values: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -25.0, 25.0)))


def _feature_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Activity features must be a two-dimensional matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Activity features must be finite.")
    return matrix


def update_individual_embedding(
    coefficients: np.ndarray,
    intercept: float,
    activity_features: np.ndarray,
    votes: np.ndarray,
    *,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    steps: int = DEFAULT_UPDATE_STEPS,
) -> tuple[np.ndarray, float]:
    """Apply the experiment's eight-step logistic-SGD update to one user.

    ``activity_features`` and ``votes`` must contain only that person's
    explicitly answered items from one recommendation deck. The weight decay,
    learning rate, and step count match the selected simulation. No group's
    votes are pooled into a shared preference vector.
    """
    features = _feature_matrix(activity_features)
    labels = np.asarray(votes, dtype=np.float64).reshape(-1)
    if len(features) != len(labels):
        raise ValueError("There must be one explicit vote per activity vector.")
    if len(labels) == 0:
        return np.asarray(coefficients, dtype=np.float64).copy(), float(intercept)
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("Votes must be binary: Yes=1 and No=0.")
    if learning_rate <= 0 or steps < 1:
        raise ValueError("Learning rate and update steps must be positive.")

    theta = np.asarray(coefficients, dtype=np.float64).copy()
    if theta.shape != (features.shape[1],):
        raise ValueError("User embedding width does not match activity features.")
    bias = float(intercept)
    for _ in range(steps):
        predicted = sigmoid(features @ theta + bias)
        error = labels - predicted
        theta += learning_rate * (error @ features - L2_DECAY * theta)
        bias += learning_rate * (float(error.sum()) - L2_DECAY * bias)
    return theta, bias


def required_yes_count(group_size: int, threshold: float = 0.75) -> int:
    if group_size < 1:
        raise ValueError("group_size must be positive.")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1].")
    return min(group_size, ceil(threshold * group_size - 1e-12))


def rank_group_candidates(
    member_models: list[IndividualPreferenceModel],
    candidate_features: np.ndarray,
    *,
    threshold: float = 0.75,
    feature_schema_version: str,
    tie_break_seed: int = 0,
) -> list[dict]:
    """Rank with the experiment's product of separate member Yes scores.

    This is the simulation's unanimous-agreement objective: sum of log
    individual probabilities is equivalent to their product. A threshold
    counter is returned for the app's separate 75%-Yes stopping rule. Cold
    users contribute their neutral zero-vector probabilities until their own
    votes update their own parameters.
    """
    if not member_models:
        raise ValueError("A group must contain at least one member.")
    features = _feature_matrix(candidate_features)
    if not feature_schema_version:
        raise ValueError("A feature schema version is required.")
    if any(m.feature_schema_version != feature_schema_version for m in member_models):
        raise ValueError("All user models must match the activity feature schema.")

    needed = required_yes_count(len(member_models), threshold)
    member_probabilities = np.vstack([m.predict_yes(features) for m in member_models])
    log_scores = np.log(np.clip(member_probabilities, 1e-8, 1.0)).sum(axis=0)

    # With all users at the zero-vector prior, every item has the same score.
    # Randomize ties from the request fingerprint so retries remain identical.
    tie_order = np.random.default_rng(tie_break_seed).permutation(len(features))
    order = tie_order[np.argsort(-log_scores[tie_order], kind="stable")]
    return [
        {
            "candidate_index": int(index),
            "group_log_score": float(log_scores[index]),
            "required_yes_count": needed,
        }
        for index in order
    ]
