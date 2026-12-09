"""One-file pipeline for the real-catalog group recommender benchmark.

This file contains the benchmark's complete flow:

    real activity feature cache -> simulated individual histories -> per-user
    logistic embeddings -> hard feasibility pools -> group ranking -> online
    personal updates -> paired random/oracle evaluation -> JSON metrics.

Run with the existing experiment utilities and feature cache configured::

    SQ_FORM_EMBED_PATH=/path/to/sq_form_embed \
    SQ_FORM_EMBED_OUTPUT=/path/to/sq_form_embed/output \
    python run_synthetic_benchmark.py

The catalog itself is read through the project's canonical ``catalog.py``
builder and feasibility predicate. Those modules are the data boundary: this
pipeline does not copy or redefine the underlying NYC source records or their
canonical constraint logic. Activity feature vectors come from the real
catalog cache in ``output/features_cache.npz``.

Important limitation: the catalog and activity features are real, but people,
their preference vectors, histories, and votes are simulated. This benchmark
checks behavior under an explicit synthetic preference model; it is not a
production-quality estimate of real-user recommendation performance.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

# The historical simulation reads the real activity cache and canonical
# feasibility rules from sq_form_embed. Keep those dependencies explicit and
# configurable rather than copying or silently changing their data pipeline.
DEFAULT_SQ_FORM_EMBED = Path(__file__).resolve().parents[6] / "sq_form_embed"
SQ_FORM_EMBED_ROOT = Path(os.environ.get("SQ_FORM_EMBED_PATH", DEFAULT_SQ_FORM_EMBED)).expanduser()
if not (SQ_FORM_EMBED_ROOT / "catalog.py").is_file():
    raise RuntimeError(
        "Set SQ_FORM_EMBED_PATH to the sq_form_embed directory containing catalog.py."
    )
sys.path.insert(0, str(SQ_FORM_EMBED_ROOT))

from catalog import feasible, load_candidates
from features import BOROUGHS


# ---------------------------------------------------------------------------
# Experiment configuration. These are benchmark choices, not product limits.
# The history-size and population sensitivity should be measured separately.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
FEATURE_CACHE_ROOT = Path(
    os.environ.get("SQ_FORM_EMBED_OUTPUT", SQ_FORM_EMBED_ROOT / "output")
).expanduser()
RESULTS_ROOT = ROOT / "results"
GROUP_SIZE = 4
DECK_SIZE = 8
MAX_ROUNDS = 5
EMBED_DIM = 21  # 13 category/attribute features + 8 PCA aspects
TRAIN_INTERACTIONS_PER_USER = 80
HELDOUT_INTERACTIONS_PER_USER = 16
PERSONAL_LOGISTIC_C = 3.0
ONLINE_SGD_RATE = 0.08
BOOTSTRAP_REPEATS = 2_000
UNANIMOUS_TARGET = 0.80


def sigmoid(value: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic function for model scores."""
    return 1.0 / (1.0 + np.exp(-np.clip(value, -25, 25)))


def unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalize a vector, leaving a zero vector finite."""
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


# ---------------------------------------------------------------------------
# Stage 1: load real activity features and build feasibility-filtered pools.
# ---------------------------------------------------------------------------

def load_real_activities() -> tuple[list[str], np.ndarray]:
    """Return real activity IDs and 21D catalog feature vectors.

    The cache contains category, structured, and text-derived features. This
    benchmark uses the first 13 category/attribute columns and the final eight
    PCA aspects. The PCA aspects were computed upstream from structured plus
    text features. Features are standardized over the full catalog, then each
    activity row is normalized.
    """
    id_path = FEATURE_CACHE_ROOT / "features_cache_ids.json"
    cache_path = FEATURE_CACHE_ROOT / "features_cache.npz"
    activity_ids = json.loads(id_path.read_text())
    cache = np.load(cache_path)
    cached_rows = np.stack([cache[activity_id] for activity_id in activity_ids])
    raw = np.concatenate([cached_rows[:, :13], cached_rows[:, -8:]], axis=1)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-6] = 1.0
    standardized = (raw - mean) / std
    vectors = standardized / np.maximum(np.linalg.norm(standardized, axis=1, keepdims=True), 1e-9)
    return activity_ids, vectors


def build_feasible_pools(candidates, activity_ids: list[str], contexts: list[dict]) -> list[np.ndarray]:
    """Apply hard borough, schedule, and requested-accessibility constraints.

    Price is intentionally not a hard filter. Unknown place hours are allowed
    in the candidate pool, because the catalog does not have hours for every
    place. ``feasible`` is the canonical project-side constraint predicate.
    """
    activity_index = {activity_id: index for index, activity_id in enumerate(activity_ids)}
    by_borough = {
        borough: [candidate for candidate in candidates if candidate.borough == borough]
        for borough in BOROUGHS
    }
    pools: list[np.ndarray] = []
    for context in contexts:
        ids = []
        for candidate in by_borough[context["borough"]]:
            if feasible(
                candidate,
                boroughs=[context["borough"]],
                when=context["when"],
                max_price=999,  # effectively disables price exclusion
                allow_unknown_price=True,
                allow_unknown_hours=True,
                needs_wheelchair=context["needs_wheelchair"],
            ):
                if candidate.candidate_id in activity_index:
                    ids.append(activity_index[candidate.candidate_id])
        pools.append(np.asarray(ids, dtype=int))
    return pools


# ---------------------------------------------------------------------------
# Stage 2: generate synthetic people and preference labels for this benchmark.
# ---------------------------------------------------------------------------

def make_users(seed: int, n_users: int) -> tuple[list[dict], list[list[int]]]:
    """Create persistent simulated individuals with eight broad interests.

    The latent ``theta`` is known only to the simulator and oracle reference;
    the learned recommender receives labels and activity features only.
    """
    if n_users < 16:
        raise ValueError("Use at least 16 users so every interest category has two members.")
    rng = np.random.default_rng(seed)
    users: list[dict] = []
    by_category: list[list[int]] = [[] for _ in range(8)]
    categories = np.arange(n_users) % 8
    rng.shuffle(categories)
    for user_id, category in enumerate(categories):
        center = np.zeros(EMBED_DIM)
        center[int(category)] = 2.4
        center[8:13] = rng.normal(0.0, 0.35, size=5)
        center[13:] = 1.4 * unit(rng.normal(size=8))
        personal = rng.normal(size=EMBED_DIM)
        personal[:8] *= 0.30
        personal[13:] *= 0.80
        users.append({"user_id": user_id, "category": int(category), "theta": unit(center + personal)})
        by_category[int(category)].append(user_id)
    return users, by_category


def make_sessions(seed: int, n_sessions: int, by_category: list[list[int]]) -> list[dict]:
    """Create dated group sessions; the same people recur in different groups."""
    rng = np.random.default_rng(seed + 1)
    base = datetime(2025, 6, 1, 18, tzinfo=timezone.utc)
    sessions = []
    for session_id in range(n_sessions):
        theme = int(rng.integers(8))
        adjacent = (theme + 1) % 8
        other = int(rng.choice([category for category in range(8) if category not in {theme, adjacent}]))
        members = list(rng.choice(by_category[theme], size=2, replace=False))
        members += [int(rng.choice(by_category[adjacent])), int(rng.choice(by_category[other]))]
        sessions.append({
            "session_id": session_id,
            "members": members,
            "borough": BOROUGHS[int(rng.integers(len(BOROUGHS)))],
            "when": base + timedelta(days=int(rng.integers(90)), hours=int(rng.integers(9))),
            "needs_wheelchair": bool(rng.random() < 0.24),
        })
    return sorted(sessions, key=lambda session: session["when"])


def response_probabilities(users, activity_vectors, user_ids, activity_indices) -> np.ndarray:
    """Simulator-only probability of each member voting Yes on each activity."""
    theta = np.stack([users[user_id]["theta"] for user_id in user_ids])
    affinity = theta @ activity_vectors[activity_indices].T
    return sigmoid(10.0 * (affinity - 0.25))


def sample_histories(seed: int, users, activity_vectors, item_count: int):
    """Draw 80 train and 16 held-out synthetic votes for every simulated user."""
    rng = np.random.default_rng(seed + 2)
    user_rows, item_rows, labels, per_user_rows = [], [], [], []
    total = TRAIN_INTERACTIONS_PER_USER + HELDOUT_INTERACTIONS_PER_USER
    for user in users:
        item_ids = rng.choice(item_count, size=total, replace=False)
        probabilities = sigmoid(10.0 * (activity_vectors[item_ids] @ user["theta"] - 0.25))
        votes = (rng.random(total) < probabilities).astype(float)
        rows = list(zip(item_ids.astype(int).tolist(), votes.tolist()))
        per_user_rows.append(rows)
        user_rows.extend([user["user_id"]] * total)
        item_rows.extend(item_ids.astype(int).tolist())
        labels.extend(votes.tolist())
    return (
        np.asarray(user_rows, dtype=int),
        np.asarray(item_rows, dtype=int),
        np.asarray(labels, dtype=float),
        per_user_rows,
    )


# ---------------------------------------------------------------------------
# Stage 3: fit one independent logistic embedding per person.
# ---------------------------------------------------------------------------

def fit_individual_embeddings(seed, activity_vectors, n_users, user_rows, item_rows, labels):
    """Fit a personal logistic model from each person's own training history.

    Each coefficient vector is the person's 21D embedding; the intercept is
    their personal bias. The content/activity representation stays fixed.
    If a person's synthetic history contains only one class, that user's
    initialized vector and zero bias are retained.
    """
    rng = np.random.default_rng(seed + 3)
    embeddings = rng.normal(0.0, 0.05, size=(n_users, EMBED_DIM))
    biases = np.zeros(n_users)
    for user_id in range(n_users):
        mask = user_rows == user_id
        user_labels = labels[mask]
        if len(np.unique(user_labels)) < 2:
            continue
        estimator = LogisticRegression(C=PERSONAL_LOGISTIC_C, max_iter=300, solver="lbfgs")
        estimator.fit(activity_vectors[item_rows[mask]], user_labels)
        embeddings[user_id] = estimator.coef_[0]
        biases[user_id] = float(estimator.intercept_[0])
    return {
        "user_embeddings": embeddings,
        "user_bias": biases,
        "activity_projection": np.eye(activity_vectors.shape[1]),
    }


def predict_probabilities(model, activity_vectors, user_ids, activity_indices) -> np.ndarray:
    """Return P(Yes) for every requested user/activity pair in matrix form."""
    q = activity_vectors[activity_indices] @ model["activity_projection"]
    logits = model["user_embeddings"][user_ids] @ q.T
    logits += model["user_bias"][user_ids, None]
    return sigmoid(logits)


def predict_paired(model, activity_vectors, user_ids, activity_indices) -> np.ndarray:
    """Return probabilities for aligned (user, activity) pairs."""
    q = activity_vectors[activity_indices] @ model["activity_projection"]
    logits = np.sum(model["user_embeddings"][user_ids] * q, axis=1)
    logits += model["user_bias"][user_ids]
    return sigmoid(logits)


def update_person_from_votes(model, user_id: int, activity_vectors, activity_indices, votes) -> None:
    """Apply eight small logistic-SGD steps to one person's latest deck votes.

    For each step, the coefficient update is proportional to
    ``sum_j (y_uj - p_uj) x_j - 0.01 theta_u``. A surprising Yes moves the
    vector toward that activity; a surprising No moves it away. Only this
    person's vector and bias change; activity vectors and other people stay
    fixed. The updated person state persists into later sessions.
    """
    learning_rate = ONLINE_SGD_RATE
    steps = 8
    p = model["user_embeddings"][user_id]
    bias = model["user_bias"][user_id]
    q = activity_vectors[activity_indices] @ model["activity_projection"]
    votes = np.asarray(votes, dtype=float)
    for _ in range(steps):
        predicted = sigmoid(q @ p + bias)
        error = votes - predicted
        p += learning_rate * (error @ q - 0.01 * p)
        bias += learning_rate * (float(error.sum()) - 0.01 * bias)
    model["user_embeddings"][user_id] = p
    model["user_bias"][user_id] = bias


# ---------------------------------------------------------------------------
# Stage 4: rank feasible activities, collect simulated votes, and update users.
# ---------------------------------------------------------------------------

def run_policy(seed, model, users, sessions, pools, activity_vectors, *, policy: str):
    """Run random, learned, or simulator-oracle ranking on paired sessions.

    A learned deck ranks by the sum of log individual probabilities, equivalent
    to maximizing the product (predicted probability) that all four members
    say Yes. The simulator oracle uses hidden ``theta`` only as a reference.
    Random and learned runs share a deterministic vote for each user/activity
    pair, so their comparison is paired.
    """
    if policy not in {"random", "learned", "oracle"}:
        raise ValueError(f"Unknown policy: {policy}")
    results = []
    for session, pool in zip(sessions, pools):
        member_ids = session["members"]
        available = np.ones(len(pool), dtype=bool)
        random_order = np.random.default_rng(seed + 101_003 + session["session_id"]).permutation(len(pool))
        random_cursor = 0
        shown_count = 0
        vote_count = 0
        all_votes = []
        winner_votes = None
        majority_round = None
        rounds_used = 0

        for round_index in range(MAX_ROUNDS):
            if int(available.sum()) < DECK_SIZE:
                break
            remaining_positions = np.flatnonzero(available)
            remaining_items = pool[remaining_positions]

            if policy == "random":
                positions = random_order[random_cursor:random_cursor + DECK_SIZE]
                random_cursor += len(positions)
            else:
                if policy == "oracle":
                    probabilities = response_probabilities(users, activity_vectors, member_ids, remaining_items)
                else:
                    probabilities = predict_probabilities(model, activity_vectors, member_ids, remaining_items)
                log_scores = np.log(np.clip(probabilities, 1e-8, 1.0)).sum(axis=0)
                chosen_local = np.argpartition(log_scores, -DECK_SIZE)[-DECK_SIZE:]
                chosen_local = chosen_local[np.argsort(log_scores[chosen_local])[::-1]]
                positions = remaining_positions[chosen_local]

            deck = pool[positions]
            available[positions] = False
            shown_count += len(deck)
            rounds_used = round_index + 1

            probabilities = response_probabilities(users, activity_vectors, member_ids, deck)
            votes = np.zeros_like(probabilities, dtype=int)
            for member_row, user_id in enumerate(member_ids):
                for item_column, activity_id in enumerate(deck):
                    response_seed = (seed + int(activity_id) * 10_007 + user_id * 97) % (2**32)
                    vote_rng = np.random.default_rng(response_seed)
                    votes[member_row, item_column] = int(vote_rng.random() < probabilities[member_row, item_column])
            flattened = votes.ravel().tolist()
            vote_count += len(flattened)
            all_votes.extend(flattened)

            if majority_round is None and np.any(votes.sum(axis=0) >= 3):
                majority_round = round_index + 1

            if policy == "learned":
                for member_row, user_id in enumerate(member_ids):
                    update_person_from_votes(model, user_id, activity_vectors, deck, votes[member_row])

            unanimous_columns = np.flatnonzero(votes.sum(axis=0) == GROUP_SIZE)
            if len(unanimous_columns):
                winner_votes = votes[:, int(unanimous_columns[0])].tolist()
                break

        results.append({
            "agreed": winner_votes is not None,
            "majority_round": majority_round,
            "rounds": rounds_used,
            "shown": shown_count,
            "votes": vote_count,
            "acceptance": float(np.mean(all_votes)) if all_votes else 0.0,
            "satisfaction": float(np.mean(winner_votes)) if winner_votes is not None else None,
            "minimum_satisfaction": float(min(winner_votes)) if winner_votes is not None else None,
        })
    return results


# ---------------------------------------------------------------------------
# Stage 5: report consensus, efficiency, paired uncertainty, and 80% target.
# ---------------------------------------------------------------------------

def summarize(results, name: str) -> dict:
    """Calculate the primary group metrics and the round-by-round curves."""
    n = len(results)
    rounds_curve = {
        str(round_number): float(np.mean([
            row["agreed"] and row["rounds"] <= round_number for row in results
        ]))
        for round_number in range(1, MAX_ROUNDS + 1)
    }
    majority_curve = {
        str(round_number): float(np.mean([
            row["majority_round"] is not None and row["majority_round"] <= round_number
            for row in results
        ]))
        for round_number in range(1, MAX_ROUNDS + 1)
    }
    agreement = float(np.mean([row["agreed"] for row in results]))
    rounds = float(np.mean([row["rounds"] for row in results]))
    shown = float(np.mean([row["shown"] for row in results]))
    # First round with any 3/4-Yes activity. Sessions without one are assigned
    # the five-round cap, just as unsuccessful unanimous sessions are.
    rounds_to_majority = float(np.mean([
        row["majority_round"] if row["majority_round"] is not None else MAX_ROUNDS
        for row in results
    ]))
    unanimous_round = next((int(key) for key, value in rounds_curve.items() if value >= UNANIMOUS_TARGET), None)
    agreed = [row for row in results if row["agreed"]]
    return {
        "recommender": name,
        "groups": n,
        "agreement_rate": agreement,
        "majority_agreement_rate": float(np.mean([row["majority_round"] is not None for row in results])),
        "round1_agreement": rounds_curve["1"],
        "unanimous_agreement_by_round": rounds_curve,
        "majority_agreement_by_round": majority_curve,
        "unanimous_80pct_target": {
            "target_unanimous_rate": UNANIMOUS_TARGET,
            "achieved_within_limit": unanimous_round is not None,
            "rounds_needed": unanimous_round,
            "activities_needed": unanimous_round * DECK_SIZE if unanimous_round is not None else None,
            "shortfall_percentage_points": max(0.0, UNANIMOUS_TARGET - agreement),
            "additional_unanimous_groups_needed_in_sample": max(
                0, int(np.ceil(UNANIMOUS_TARGET * n)) - sum(row["agreed"] for row in results)
            ),
        },
        "average_rounds": rounds,
        "activities_presented": shown,
        # Explicitly named time-to-outcome fields make the stopping rule clear.
        # Unanimity values are the actual session length; majority values are
        # measured at the first 3/4-Yes round, with misses capped at 5 rounds.
        "average_rounds_to_first_unanimous_activity": rounds,
        "average_activities_to_first_unanimous_activity": shown,
        "average_rounds_to_first_3_of_4_yes_activity": rounds_to_majority,
        "average_activities_to_first_3_of_4_yes_activity": rounds_to_majority * DECK_SIZE,
        "average_activities_per_round": shown / rounds if rounds else None,
        "votes_collected": float(np.mean([row["votes"] for row in results])),
        "acceptance_rate": float(np.mean([row["acceptance"] for row in results])),
        "average_member_yes_rate_on_shown_activities": float(np.mean([row["acceptance"] for row in results])),
        "final_satisfaction": float(np.mean([row["satisfaction"] for row in agreed])) if agreed else None,
        "minimum_satisfaction": float(np.mean([row["minimum_satisfaction"] for row in agreed])) if agreed else None,
    }


def paired_bootstrap(random_rows, learned_rows, seed: int) -> dict:
    """Paired group bootstrap CIs; sessions use matching user/activity votes."""
    rng = np.random.default_rng(seed + 9_001)
    n = len(random_rows)
    indices = rng.integers(0, n, size=(BOOTSTRAP_REPEATS, n))
    deltas = {
        "agreement_rate": np.asarray([
            float(learned["agreed"]) - float(random["agreed"])
            for random, learned in zip(random_rows, learned_rows)
        ]),
        "average_rounds_reduced": np.asarray([
            random["rounds"] - learned["rounds"]
            for random, learned in zip(random_rows, learned_rows)
        ]),
        "activities_reduced": np.asarray([
            random["shown"] - learned["shown"]
            for random, learned in zip(random_rows, learned_rows)
        ]),
    }
    return {
        name: np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist()
        for name, values in deltas.items()
    }


# ---------------------------------------------------------------------------
# Stage 6: execute the complete benchmark and write a reproducible JSON report.
# ---------------------------------------------------------------------------

def run_pipeline(seed: int, n_users: int, n_groups: int) -> dict:
    """Run the full catalog-to-metrics pipeline with fixed selected settings."""
    activity_ids, activity_vectors = load_real_activities()
    candidates = load_candidates()
    users, by_category = make_users(seed, n_users)
    user_rows, item_rows, labels, histories = sample_histories(
        seed, users, activity_vectors, len(activity_ids)
    )

    # Split each user's ordered sample into 80 model-fit rows and 16 held-out
    # rows. The latter are never used by fitting or group online updates.
    train_mask = np.zeros(len(labels), dtype=bool)
    heldout_users, heldout_items, heldout_labels = [], [], []
    cursor = 0
    for user_id, rows in enumerate(histories):
        train_mask[cursor:cursor + TRAIN_INTERACTIONS_PER_USER] = True
        heldout = rows[TRAIN_INTERACTIONS_PER_USER:]
        heldout_users.extend([user_id] * len(heldout))
        heldout_items.extend(item for item, _ in heldout)
        heldout_labels.extend(label for _, label in heldout)
        cursor += len(rows)

    model = fit_individual_embeddings(
        seed,
        activity_vectors,
        n_users,
        user_rows[train_mask],
        item_rows[train_mask],
        labels[train_mask],
    )
    heldout_users = np.asarray(heldout_users, dtype=int)
    heldout_items = np.asarray(heldout_items, dtype=int)
    heldout_labels = np.asarray(heldout_labels, dtype=float)
    heldout_probabilities = predict_paired(model, activity_vectors, heldout_users, heldout_items)
    random_score_rng = np.random.default_rng(seed + 90_001)
    random_score_auc = float(roc_auc_score(heldout_labels, random_score_rng.random(len(heldout_labels))))

    sessions = make_sessions(seed, n_groups, by_category)
    contexts = [{
        "borough": session["borough"],
        "when": session["when"],
        "needs_wheelchair": session["needs_wheelchair"],
    } for session in sessions]
    pools = build_feasible_pools(candidates, activity_ids, contexts)
    eligible = [(session, pool) for session, pool in zip(sessions, pools) if len(pool) >= DECK_SIZE]
    eval_sessions = [row[0] for row in eligible]
    eval_pools = [row[1] for row in eligible]

    # Each policy gets its own mutable user state. The random baseline uses
    # exactly the same feasible pools and the same user/activity response draw.
    policy_seed = seed + 1
    random_rows = run_policy(policy_seed, copy.deepcopy(model), users, eval_sessions, eval_pools,
                             activity_vectors, policy="random")
    learned_rows = run_policy(policy_seed, copy.deepcopy(model), users, eval_sessions, eval_pools,
                              activity_vectors, policy="learned")
    oracle_rows = run_policy(policy_seed, copy.deepcopy(model), users, eval_sessions, eval_pools,
                             activity_vectors, policy="oracle")
    random_metrics = summarize(random_rows, "random_same_feasible_pools")
    learned_metrics = summarize(learned_rows, "individual_logistic_embeddings_product_score")
    oracle_metrics = summarize(oracle_rows, "simulator_hidden_preference_reference")

    result = {
        "benchmark": "real_nyc_activity_catalog_synthetic_preference_group_recommender",
        "seed": seed,
        "activities": len(activity_ids),
        "activity_feature_dimensions": int(activity_vectors.shape[1]),
        "users": n_users,
        "groups_requested": n_groups,
        "groups_evaluated": len(eval_sessions),
        "group_size": GROUP_SIZE,
        "group_composition": "persistent users; two same-category, one adjacent-category, one other-category member",
        "mean_feasible_candidate_pool": float(np.mean([len(pool) for pool in eval_pools])) if eval_pools else None,
        "hard_filters": {
            "borough": True,
            "known_hours_and_event_schedule": True,
            "wheelchair_when_requested": True,
            "invalid_catalog_items": True,
            "price": "soft preference only; never excluded by price",
            "unknown_place_hours": "allowed",
        },
        "simulated_training": {
            "train_interactions_per_user": TRAIN_INTERACTIONS_PER_USER,
            "heldout_interactions_per_user": HELDOUT_INTERACTIONS_PER_USER,
            "total_training_interactions": int(train_mask.sum()),
            "personal_embedding_dimension": EMBED_DIM,
            "personal_logistic_C": PERSONAL_LOGISTIC_C,
            "heldout_log_loss": float(log_loss(heldout_labels, np.clip(heldout_probabilities, 1e-6, 1 - 1e-6))),
            "heldout_auc": float(roc_auc_score(heldout_labels, heldout_probabilities)),
            "seeded_random_score_auc": random_score_auc,
            "random_score_seed": seed + 90_001,
            "no_information_reference_auc": 0.5,
            "constant_half_probability_log_loss": float(
                log_loss(heldout_labels, np.full_like(heldout_labels, 0.5))
            ),
            "heldout_metric_aggregation": "pooled user/activity pairs; 16 held-out responses per person",
            "note": "These are synthetic preference labels generated from the same feature family used by the model.",
        },
        "recommendation_policy": {
            "member_probability": "sigmoid(person_embedding dot activity_embedding + person_bias)",
            "group_score": "product of each member's Yes probability; computed as sum of log probabilities",
            "deck_size": DECK_SIZE,
            "maximum_rounds": MAX_ROUNDS,
            "online_update": "eight logistic-SGD steps per member after each displayed deck",
            "online_learning_rate": ONLINE_SGD_RATE,
            "group_embedding": None,
        },
        "metrics": {
            "random": random_metrics,
            "learned": learned_metrics,
            "oracle_reference_not_a_bound": oracle_metrics,
        },
        "lift_over_random": {
            "unanimous_agreement_percentage_points": 100.0 * (learned_metrics["agreement_rate"] - random_metrics["agreement_rate"]),
            "rounds_saved": random_metrics["average_rounds"] - learned_metrics["average_rounds"],
            "activities_saved": random_metrics["activities_presented"] - learned_metrics["activities_presented"],
        },
        "paired_group_bootstrap_95pct_ci": paired_bootstrap(random_rows, learned_rows, seed),
        "limitations": [
            "People and votes are simulated; group results are not real-user outcomes.",
            "The simulator and logistic model share a linear feature-based preference structure, which favors the model.",
            "The group bootstrap resamples sessions; repeated users mean it is not a user-clustered population interval.",
            "The 80 train / 16 held-out interaction counts are benchmark settings, not validated product requirements.",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full real-catalog, simulated-preference group recommender benchmark.")
    parser.add_argument("--seed", type=int, default=20261209, help="Synthetic user/session seed (default: independent report seed).")
    parser.add_argument("--users", type=int, default=320, help="Number of persistent simulated users (default: 320).")
    parser.add_argument("--groups", type=int, default=1_000, help="Number of group sessions (default: 1000).")
    args = parser.parse_args()

    result = run_pipeline(args.seed, args.users, args.groups)
    output_name = "group_recommender_results.json" if args.seed == 20261209 else f"group_recommender_results_seed{args.seed}.json"
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_ROOT / output_name
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
