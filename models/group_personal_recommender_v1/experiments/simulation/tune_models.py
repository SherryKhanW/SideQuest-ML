"""Learned person/activity embedding recommender over real activity features.

This historical ablation runner uses the original ``sq_form_embed`` catalog
and feasibility helpers. Set ``SQ_FORM_EMBED_PATH`` and
``SQ_FORM_EMBED_OUTPUT`` as shown in this folder's README before running.

People and votes are simulated because the project has no real preference
labels. Activity IDs, feature vectors, and feasibility checks are real.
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

# Reuse the original experiment's catalog/data pipeline rather than silently
# substituting SideQuest v1's different 21-feature schema.
SQ_FORM_EMBED_ROOT = Path(os.environ.get(
    "SQ_FORM_EMBED_PATH", Path(__file__).resolve().parents[6] / "sq_form_embed"
)).expanduser()
if not (SQ_FORM_EMBED_ROOT / "catalog.py").is_file():
    raise RuntimeError("Set SQ_FORM_EMBED_PATH to the sq_form_embed directory containing catalog.py.")
sys.path.insert(0, str(SQ_FORM_EMBED_ROOT))

from catalog import load_candidates
from decision_simulation import build_feasible_pools, load_real_activities, sigmoid
from features import BOROUGHS


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"
GROUP_SIZE = 4
DECK_SIZE = 8
MAX_ROUNDS = 5
EMBED_DIM = 21
TRAIN_INTERACTIONS_PER_USER = 80
HELDOUT_INTERACTIONS_PER_USER = 16


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-9)


def make_users(seed: int, n_users: int):
    rng = np.random.default_rng(seed)
    users = []
    by_category = [[] for _ in range(8)]
    categories = np.arange(n_users) % 8
    rng.shuffle(categories)
    for uid, category in enumerate(categories):
        center = np.zeros(21)
        center[int(category)] = 2.4
        center[8:13] = rng.normal(0, 0.35, size=5)
        rich = unit(rng.normal(size=8))
        center[13:] = 1.4 * rich
        personal = rng.normal(size=21)
        personal[:8] *= 0.30
        personal[13:] *= 0.80
        theta = unit(center + personal)
        users.append({"user_id": uid, "category": int(category), "theta": theta})
        by_category[int(category)].append(uid)
    return users, by_category


def make_sessions(seed: int, n_sessions: int, by_category):
    rng = np.random.default_rng(seed + 1)
    base = datetime(2025, 6, 1, 18, tzinfo=timezone.utc)
    sessions = []
    for session_id in range(n_sessions):
        theme = int(rng.integers(8))
        adjacent = (theme + 1) % 8
        other = int(rng.choice([c for c in range(8) if c not in {theme, adjacent}]))
        members = list(rng.choice(by_category[theme], size=2, replace=False))
        members += [int(rng.choice(by_category[adjacent])), int(rng.choice(by_category[other]))]
        context = {
            "borough": BOROUGHS[int(rng.integers(len(BOROUGHS)))],
            "when": base + timedelta(days=int(rng.integers(90)), hours=int(rng.integers(9))),
            "needs_wheelchair": bool(rng.random() < 0.24),
        }
        sessions.append({"session_id": session_id, "members": members, **context})
    return sorted(sessions, key=lambda s: s["when"])


def response_probabilities(users, item_vectors, user_ids, item_ids):
    logits = np.stack([users[uid]["theta"] for uid in user_ids]) @ item_vectors[item_ids].T
    return sigmoid(10.0 * (logits - 0.25))


def sample_history(seed, users, item_vectors, interactions_per_user, item_count):
    rng = np.random.default_rng(seed + 2)
    user_rows, item_rows, labels = [], [], []
    per_user_rows = []
    for user in users:
        ids = rng.choice(item_count, size=interactions_per_user, replace=False)
        probs = sigmoid(10.0 * (item_vectors[ids] @ user["theta"] - 0.25))
        ys = (rng.random(interactions_per_user) < probs).astype(float)
        rows = list(zip(ids.astype(int).tolist(), ys.tolist()))
        per_user_rows.append(rows)
        user_rows.extend([user["user_id"]] * interactions_per_user)
        item_rows.extend(ids.astype(int).tolist())
        labels.extend(ys.tolist())
    return (
        np.asarray(user_rows, dtype=int),
        np.asarray(item_rows, dtype=int),
        np.asarray(labels, dtype=float),
        per_user_rows,
    )


def train_two_tower(
    seed, x, n_users, user_rows, item_rows, labels, *, epochs=24,
    batch_size=512, personal_C=1.0,
):
    """Train user vectors and a shared content-to-activity embedding map with BCE."""
    rng = np.random.default_rng(seed + 3)
    p = rng.normal(0, 0.05, size=(n_users, EMBED_DIM))
    # Identity start keeps the activity tower aligned with observed feature
    # dimensions; training learns rotations/scales that improve response fit.
    w = np.eye(x.shape[1], EMBED_DIM)
    bias = np.zeros(n_users)
    # Warm-start each person's embedding from their own interaction history.
    # This is a separate fit per user, not a group profile.
    for uid in range(n_users):
        mask = user_rows == uid
        y_user = labels[mask]
        if len(np.unique(y_user)) < 2:
            continue
        personal = LogisticRegression(C=personal_C, max_iter=300, solver="lbfgs")
        personal.fit(x[item_rows[mask]], y_user)
        p[uid] = personal.coef_[0]
        bias[uid] = float(personal.intercept_[0])
    params = [p, w, bias]
    first = [np.zeros_like(v) for v in params]
    second = [np.zeros_like(v) for v in params]
    step, regularization, learning_rate = 0, 0.001, 0.003
    identity = np.eye(x.shape[1], EMBED_DIM)
    n = len(labels)

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            u, j, y = user_rows[batch], item_rows[batch], labels[batch]
            x_batch = x[j]
            q = x_batch @ w
            pu = p[u]
            pred = sigmoid(np.sum(pu * q, axis=1) + bias[u])
            err = (pred - y) / max(len(batch), 1)

            gp = np.zeros_like(p)
            np.add.at(gp, u, err[:, None] * q)
            gp += regularization * p
            gw = x_batch.T @ (err[:, None] * pu) + regularization * (w - identity)
            gb = np.zeros_like(bias)
            np.add.at(gb, u, err)
            gb += regularization * bias
            grads = [gp, gw, gb]

            step += 1
            for k, (param, grad) in enumerate(zip(params, grads)):
                first[k] = 0.9 * first[k] + 0.1 * grad
                second[k] = 0.999 * second[k] + 0.001 * (grad * grad)
                mhat = first[k] / (1.0 - 0.9**step)
                vhat = second[k] / (1.0 - 0.999**step)
                param -= learning_rate * mhat / (np.sqrt(vhat) + 1e-8)
    return {"user_embeddings": p, "activity_projection": w, "user_bias": bias}


def model_probabilities(model, x, user_ids, item_ids):
    q = x[item_ids] @ model["activity_projection"]
    logits = model["user_embeddings"][user_ids] @ q.T
    logits += model["user_bias"][user_ids, None]
    return sigmoid(logits), q


def paired_model_probabilities(model, x, user_ids, item_ids):
    q = x[item_ids] @ model["activity_projection"]
    logits = np.sum(model["user_embeddings"][user_ids] * q, axis=1)
    logits += model["user_bias"][user_ids]
    return sigmoid(logits)


def fit_probability_calibrator(seed, x, n_users):
    """Fit a global Platt map on a separate simulator seed's held-out votes."""
    users, _ = make_users(seed, n_users)
    user_rows, item_rows, labels, rows = sample_history(
        seed, users, x, TRAIN_INTERACTIONS_PER_USER + HELDOUT_INTERACTIONS_PER_USER, len(x)
    )
    train_mask = np.zeros(len(labels), dtype=bool)
    cursor, heldout = 0, []
    for uid, per_user in enumerate(rows):
        train_mask[cursor:cursor + TRAIN_INTERACTIONS_PER_USER] = True
        heldout.extend((uid, item_id, label) for item_id, label in per_user[TRAIN_INTERACTIONS_PER_USER:])
        cursor += len(per_user)
    personal = train_two_tower(
        seed, x, n_users, user_rows[train_mask], item_rows[train_mask], labels[train_mask],
        epochs=0, personal_C=3.0,
    )
    held_u = np.asarray([row[0] for row in heldout], dtype=int)
    held_j = np.asarray([row[1] for row in heldout], dtype=int)
    held_y = np.asarray([row[2] for row in heldout], dtype=float)
    raw = paired_model_probabilities(personal, x, held_u, held_j)
    raw_logits = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / np.clip(1 - raw, 1e-6, 1))
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(raw_logits[:, None], held_y)
    slope = float(calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])
    calibrated = sigmoid(slope * raw_logits + intercept)
    return (slope, intercept), {
        "validation_seed": seed,
        "validation_auc": float(roc_auc_score(held_y, calibrated)),
        "raw_log_loss": float(log_loss(held_y, np.clip(raw, 1e-6, 1 - 1e-6))),
        "calibrated_log_loss": float(log_loss(held_y, np.clip(calibrated, 1e-6, 1 - 1e-6))),
    }


def online_update(model, user_id, q, labels, *, steps=8, learning_rate=0.035):
    """Update one person's embedding from their feedback, with shared item map fixed."""
    p = model["user_embeddings"][user_id]
    b = model["user_bias"][user_id]
    for _ in range(steps):
        pred = sigmoid(q @ p + b)
        err = labels - pred
        p += learning_rate * (err @ q - 0.01 * p)
        b += learning_rate * (float(err.sum()) - 0.01 * b)
    model["user_embeddings"][user_id] = p
    model["user_bias"][user_id] = b


def online_map_update(model, user_id, q, labels, *, prior_precision=1.0, steps=8):
    """Refit one person's vector with a Gaussian prior centered on its old value.

    This is a regularized logistic MAP step over the newly observed deck. The
    prior prevents eight noisy votes from moving a persistent user embedding
    too far in one round.
    """
    old = np.r_[model["user_embeddings"][user_id].copy(), model["user_bias"][user_id]]
    design = np.column_stack([q, np.ones(len(q))])
    current = old.copy()
    penalty = prior_precision * np.eye(len(old))
    penalty[-1, -1] = prior_precision * 0.25
    for _ in range(steps):
        p = sigmoid(design @ current)
        grad = design.T @ (labels - p) - penalty @ (current - old)
        weights = p * (1.0 - p)
        hessian = design.T @ (weights[:, None] * design) + penalty
        try:
            delta = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.pinv(hessian) @ grad
        current += delta
        if np.linalg.norm(delta) < 1e-6:
            break
    model["user_embeddings"][user_id] = current[:-1]
    model["user_bias"][user_id] = current[-1]


def run_policy(
    seed, model, users, sessions, pools, x, *, recommend, oracle=False,
    group_rule="fair_min", online_learning_rate=0.035, probability_calibrator=None,
    online_update_method="sgd", online_prior_precision=1.0,
):
    results = []
    for session, pool in zip(sessions, pools):
        member_ids = session["members"]
        available = np.ones(len(pool), dtype=bool)
        random_order = np.random.default_rng(seed + 101_003 + session["session_id"]).permutation(len(pool))
        random_cursor = 0
        shown, all_votes = [], []
        winner = None
        majority_winner = False
        majority_round = None
        for round_no in range(MAX_ROUNDS):
            if int(available.sum()) < DECK_SIZE:
                break
            remaining_positions = np.flatnonzero(available)
            remaining_ids = pool[remaining_positions]
            if recommend:
                if oracle:
                    probs = response_probabilities(users, x, member_ids, remaining_ids)
                else:
                    probs, _ = model_probabilities(model, x, member_ids, remaining_ids)
                    if probability_calibrator is not None:
                        slope, intercept = probability_calibrator
                        logits = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / np.clip(1 - probs, 1e-6, 1))
                        probs = sigmoid(slope * logits + intercept)
                if group_rule == "unanimity_probability":
                    scores = np.log(np.clip(probs, 1e-8, 1.0)).sum(axis=0)
                elif group_rule == "fair_min":
                    scores = 0.75 * probs.min(axis=0) + 0.25 * probs.mean(axis=0)
                else:
                    raise ValueError(f"unknown group rule: {group_rule}")
                local = np.argpartition(scores, -DECK_SIZE)[-DECK_SIZE:]
                local = local[np.argsort(scores[local])[::-1]]
                positions = remaining_positions[local]
                deck = pool[positions]
            else:
                positions = random_order[random_cursor:random_cursor + DECK_SIZE]
                random_cursor += len(positions)
                deck = pool[positions]
            available[positions] = False
            shown.extend(deck.astype(int).tolist())

            true_probs = response_probabilities(users, x, member_ids, deck)
            votes = np.zeros_like(true_probs, dtype=int)
            for row, uid in enumerate(member_ids):
                for col, item_id in enumerate(deck):
                    response_seed = (seed + int(item_id) * 10_007 + uid * 97) % (2**32)
                    votes[row, col] = int(np.random.default_rng(response_seed).random() < true_probs[row, col])
            all_votes.extend(votes.ravel().tolist())
            if majority_round is None and np.any(votes.sum(axis=0) >= 3):
                majority_winner = True
                majority_round = round_no + 1

            if recommend and not oracle and (
                online_learning_rate is not None or online_update_method == "newton_map"
            ):
                q = x[deck] @ model["activity_projection"]
                for row, uid in enumerate(member_ids):
                    if online_update_method == "newton_map":
                        online_map_update(
                            model, uid, q, votes[row].astype(float),
                            prior_precision=online_prior_precision,
                        )
                    else:
                        online_update(
                            model, uid, q, votes[row].astype(float),
                            learning_rate=online_learning_rate,
                        )

            unanimous = np.flatnonzero(votes.sum(axis=0) == len(member_ids))
            if len(unanimous):
                winner = int(deck[int(unanimous[0])])
                break
        chosen_votes = None
        if winner is not None:
            col = list(deck).index(winner)
            chosen_votes = votes[:, col].tolist()
        results.append({
            "agreed": winner is not None,
            "majority_agreed": majority_winner,
            "majority_round": majority_round,
            "rounds": round_no + 1,
            "shown": len(shown),
            "votes": len(all_votes),
            "acceptance": float(np.mean(all_votes)) if all_votes else 0.0,
            "satisfaction": float(np.mean(chosen_votes)) if chosen_votes is not None else None,
            "minimum_satisfaction": float(min(chosen_votes)) if chosen_votes is not None else None,
        })
    return results


def summarize(results, name):
    agreed = [r for r in results if r["agreed"]]
    n = len(results)
    avg_rounds = float(np.mean([r["rounds"] for r in results]))
    avg_activities = float(np.mean([r["shown"] for r in results]))
    agreement_curve = {
        str(r): float(np.mean([row["agreed"] and row["rounds"] <= r for row in results]))
        for r in range(1, MAX_ROUNDS + 1)
    }
    majority_curve = {
        str(r): float(np.mean([row["majority_round"] is not None and row["majority_round"] <= r for row in results]))
        for r in range(1, MAX_ROUNDS + 1)
    }
    target = 0.80
    reached = next((int(r) for r, rate in agreement_curve.items() if rate >= target), None)
    target_report = {
        "target_unanimous_rate": target,
        "achieved_within_limit": reached is not None,
        "rounds_needed": reached,
        "activities_needed": (reached * DECK_SIZE) if reached is not None else None,
        "shortfall_percentage_points": max(0.0, target - float(np.mean([r["agreed"] for r in results]))),
        "additional_unanimous_groups_needed_in_sample": max(
            0, int(np.ceil(target * n)) - sum(r["agreed"] for r in results)
        ),
    }
    return {
        "recommender": name,
        "groups": n,
        "agreement_rate": float(np.mean([r["agreed"] for r in results])),
        "majority_agreement_rate": float(np.mean([r["majority_agreed"] for r in results])),
        "round1_agreement": float(np.mean([r["agreed"] and r["rounds"] == 1 for r in results])),
        "unanimous_agreement_by_round": agreement_curve,
        "majority_agreement_by_round": majority_curve,
        "unanimous_80pct_target": target_report,
        "average_rounds": avg_rounds,
        "activities_presented": avg_activities,
        "average_activities_per_round": avg_activities / avg_rounds,
        "votes_collected": float(np.mean([r["votes"] for r in results])),
        "acceptance_rate": float(np.mean([r["acceptance"] for r in results])),
        "final_satisfaction": float(np.mean([r["satisfaction"] for r in agreed])) if agreed else None,
        "minimum_satisfaction": float(np.mean([r["minimum_satisfaction"] for r in agreed])) if agreed else None,
    }


def paired_ci(base, model, seed, reps=2000):
    rng = np.random.default_rng(seed + 9001)
    n = len(base)
    sample = rng.integers(0, n, size=(reps, n))
    pairs = {
        "agreement_rate": np.asarray([b["agreed"] for b in base], float),
        "average_rounds_reduced": np.asarray([b["rounds"] - m["rounds"] for b, m in zip(base, model)]),
        "activities_reduced": np.asarray([b["shown"] - m["shown"] for b, m in zip(base, model)]),
    }
    pairs["agreement_rate"] = np.asarray([m["agreed"] - b["agreed"] for b, m in zip(base, model)], float)
    return {key: np.quantile(values[sample].mean(axis=1), [0.025, 0.975]).tolist() for key, values in pairs.items()}


def run(seed=20261208, n_users=320, n_groups=1000):
    activity_ids, x = load_real_activities()
    candidates = load_candidates()
    calibrator, calibration_report = fit_probability_calibrator(20261208, x, n_users)
    users, by_category = make_users(seed, n_users)

    train_u, train_j, train_y, history_rows = sample_history(
        seed, users, x, TRAIN_INTERACTIONS_PER_USER + HELDOUT_INTERACTIONS_PER_USER, len(x)
    )
    train_mask = np.zeros(len(train_y), dtype=bool)
    cursor = 0
    heldout_rows = []
    for uid, rows in enumerate(history_rows):
        train_mask[cursor:cursor + TRAIN_INTERACTIONS_PER_USER] = True
        heldout_rows.extend((uid, item_id, label) for item_id, label in rows[TRAIN_INTERACTIONS_PER_USER:])
        cursor += len(rows)
    model = train_two_tower(
        seed, x, n_users, train_u[train_mask], train_j[train_mask], train_y[train_mask]
    )
    personal_model = train_two_tower(
        seed, x, n_users, train_u[train_mask], train_j[train_mask], train_y[train_mask],
        epochs=0, personal_C=3.0,
    )
    early_projection_model = train_two_tower(
        seed, x, n_users, train_u[train_mask], train_j[train_mask], train_y[train_mask],
        epochs=1, personal_C=3.0,
    )
    held_u = np.asarray([row[0] for row in heldout_rows], dtype=int)
    held_j = np.asarray([row[1] for row in heldout_rows], dtype=int)
    held_y = np.asarray([row[2] for row in heldout_rows], dtype=float)
    held_probs = paired_model_probabilities(model, x, held_u, held_j)
    personal_held_probs = paired_model_probabilities(personal_model, x, held_u, held_j)
    early_held_probs = paired_model_probabilities(early_projection_model, x, held_u, held_j)

    sessions = make_sessions(seed, n_groups, by_category)
    contexts = [{"borough": s["borough"], "when": s["when"], "needs_wheelchair": s["needs_wheelchair"]} for s in sessions]
    pools = build_feasible_pools(candidates, activity_ids, contexts)
    eligible = [(session, pool) for session, pool in zip(sessions, pools) if len(pool) >= DECK_SIZE]
    eval_sessions = [row[0] for row in eligible]
    eval_pools = [row[1] for row in eligible]

    random_results = run_policy(seed + 1, model, users, eval_sessions, eval_pools, x, recommend=False)
    joint_results = run_policy(seed + 1, copy.deepcopy(model), users, eval_sessions, eval_pools, x, recommend=True)
    personal_fair_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="fair_min",
    )
    personal_product_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability",
    )
    conservative_update_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=0.005,
    )
    faster_update_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=0.05,
    )
    aggressive_update_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=0.08,
    )
    early_projection_results = run_policy(
        seed + 1, copy.deepcopy(early_projection_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=0.08,
    )
    calibrated_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=0.08,
        probability_calibrator=calibrator,
    )
    map_update_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=None,
        online_update_method="newton_map", online_prior_precision=0.05,
    )
    map_strong_prior_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=None,
        online_update_method="newton_map", online_prior_precision=0.1,
    )
    no_update_results = run_policy(
        seed + 1, copy.deepcopy(personal_model), users, eval_sessions, eval_pools, x,
        recommend=True, group_rule="unanimity_probability", online_learning_rate=None,
    )
    oracle_results = run_policy(
        seed + 1, model, users, eval_sessions, eval_pools, x,
        recommend=True, oracle=True, group_rule="unanimity_probability",
    )
    base_summary = summarize(random_results, "random")
    joint_summary = summarize(joint_results, "jointly_trained_two_tower_fair_min")
    personal_fair_summary = summarize(personal_fair_results, "individual_logistic_embeddings_fair_min")
    personal_product_summary = summarize(personal_product_results, "individual_logistic_embeddings_unanimity_probability")
    conservative_summary = summarize(conservative_update_results, "individual_embeddings_unanimity_probability_lr_0.005")
    faster_summary = summarize(faster_update_results, "individual_embeddings_unanimity_probability_lr_0.05")
    aggressive_summary = summarize(aggressive_update_results, "individual_embeddings_unanimity_probability_lr_0.08")
    early_projection_summary = summarize(early_projection_results, "early_stopped_activity_projection_unanimity_probability")
    calibrated_summary = summarize(calibrated_results, "calibrated_individual_embeddings_unanimity_probability")
    map_update_summary = summarize(map_update_results, "individual_embeddings_newton_map_update_precision_0.05")
    map_strong_prior_summary = summarize(map_strong_prior_results, "individual_embeddings_newton_map_update_precision_0.1")
    no_update_summary = summarize(no_update_results, "individual_embeddings_unanimity_probability_no_online_update")
    oracle_summary = summarize(oracle_results, "oracle_hidden_preferences_unanimity_probability")
    learned_summary = aggressive_summary
    return {
        "benchmark": "learned_two_tower_real_catalog_v1",
        "seed": seed,
        "activity_data": "recommend/data_stage through output/features_cache.npz",
        "activities": len(activity_ids),
        "activity_feature_dimensions": int(x.shape[1]),
        "users": n_users,
        "groups_requested": n_groups,
        "groups_evaluated": len(eval_sessions),
        "group_size": GROUP_SIZE,
        "group_composition": "persistent users; 2 themed-category members, one adjacent-category member, one other-category member",
        "avg_feasible_candidates": float(np.mean([len(pool) for pool in eval_pools])) if eval_pools else 0.0,
        "constraints": {
            "borough": "hard",
            "availability": "hard for known place hours/events; unknown place hours allowed",
            "wheelchair": "hard when group request requires it",
            "price": "soft preference feature; no price exclusion",
        },
        "training": {
            "interactions_per_user": TRAIN_INTERACTIONS_PER_USER,
            "heldout_interactions_per_user": HELDOUT_INTERACTIONS_PER_USER,
            "total_train_interactions": int(train_mask.sum()),
            "heldout_log_loss": float(log_loss(held_y, np.clip(held_probs, 1e-6, 1 - 1e-6))),
            "heldout_auc": float(roc_auc_score(held_y, held_probs)),
            "personal_only_heldout_log_loss": float(log_loss(held_y, np.clip(personal_held_probs, 1e-6, 1 - 1e-6))),
            "personal_only_heldout_auc": float(roc_auc_score(held_y, personal_held_probs)),
            "early_projection_heldout_log_loss": float(log_loss(held_y, np.clip(early_held_probs, 1e-6, 1 - 1e-6))),
            "early_projection_heldout_auc": float(roc_auc_score(held_y, early_held_probs)),
            "embedding_dimension": EMBED_DIM,
            "personal_logistic_C": 3.0,
            "selected_projection_epochs": 0,
            "joint_projection_ablation_epochs": 24,
        },
        "probability_calibration": {
            "method": "global Platt scaling fit on held-out individual votes from seed 20261208",
            "slope": calibrator[0],
            "intercept": calibrator[1],
            **calibration_report,
        },
        "deck_size": DECK_SIZE,
        "max_rounds": MAX_ROUNDS,
        "metrics": {
            "random": base_summary,
            "joint_two_tower_fair_min": joint_summary,
            "individual_fair_min": personal_fair_summary,
            "individual_unanimity_probability": personal_product_summary,
            "unanimity_probability_conservative_update": conservative_summary,
            "unanimity_probability_faster_update": faster_summary,
            "unanimity_probability_aggressive_update": aggressive_summary,
            "early_projection_unanimity_probability": early_projection_summary,
            "calibrated_unanimity_probability": calibrated_summary,
            "newton_map_update_precision_0.05": map_update_summary,
            "newton_map_update_precision_0.1": map_strong_prior_summary,
            "unanimity_probability_no_update": no_update_summary,
        },
        "oracle_reference": oracle_summary,
        "lift": {
            "agreement_rate": learned_summary["agreement_rate"] - base_summary["agreement_rate"],
            "average_rounds_reduced": base_summary["average_rounds"] - learned_summary["average_rounds"],
            "activities_reduced": base_summary["activities_presented"] - learned_summary["activities_presented"],
        },
        "paired_bootstrap_95pct_ci": paired_ci(random_results, aggressive_update_results, seed),
        "selected_variant": {
            "user_model": "per-person logistic embedding, C=3",
            "activity_model": "pretrained real-catalog content embedding; supervised joint projection disabled after worse held-out AUC",
            "group_rule": "product of member acceptance probabilities (maximize predicted unanimous probability)",
            "online_update_learning_rate": 0.08,
            "tuned_on_seed": 20261208,
            "tuning_sessions": 300,
        },
        "model": "individual logistic user embeddings p_u; real-catalog content activity embeddings x_j; no group embedding",
        "note": "A jointly trained projection ablation is reported for comparison but not selected because it lowered held-out individual AUC. Group metrics use simulated people and responses.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--users", type=int, default=320)
    parser.add_argument("--groups", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.seed, args.users, args.groups)
    output_name = "learned_group_results.json" if args.seed == 20261209 else f"learned_group_results_seed{args.seed}.json"
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    output = RESULTS_ROOT / output_name
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
