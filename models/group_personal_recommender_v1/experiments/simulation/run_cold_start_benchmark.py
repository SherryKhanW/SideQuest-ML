"""Evaluate experiment-matched ranking when every simulated person starts cold.

Uses the real activity vectors and hard-feasibility pipeline from
``run_synthetic_benchmark.py``. It removes the benchmark's 80-vote per-user
warm start, starts all user vectors at zero, sends a seeded random first deck,
then applies the same per-deck online updates from explicit simulated votes.
The app's 75% Yes rule is the success condition; the random policy uses the
same candidate pools and response draws but never learns.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
import run_synthetic_benchmark as experiment  # noqa: E402


def run_policy(seed, users, sessions, pools, activity_vectors, *, learn):
    n_users = len(users)
    model = {
        "user_embeddings": np.zeros((n_users, experiment.EMBED_DIM), dtype=np.float64),
        "user_bias": np.zeros(n_users, dtype=np.float64),
        "activity_projection": np.eye(experiment.EMBED_DIM, dtype=np.float64),
    }
    results = []
    users_seen_before = set()
    for session, pool in zip(sessions, pools):
        member_ids = session["members"]
        all_members_new = all(user_id not in users_seen_before for user_id in member_ids)
        users_seen_before.update(member_ids)
        available = np.ones(len(pool), dtype=bool)
        random_order = np.random.default_rng(
            seed + 101_003 + session["session_id"]
        ).permutation(len(pool))
        random_cursor = 0
        first_majority_round = None
        first_unanimous_round = None
        votes_seen = 0
        all_votes = []
        shown_rounds = 0

        for round_index in range(experiment.MAX_ROUNDS):
            if int(available.sum()) < experiment.DECK_SIZE:
                break
            remaining_positions = np.flatnonzero(available)
            remaining_items = pool[remaining_positions]

            if not learn:
                positions = random_order[
                    random_cursor:random_cursor + experiment.DECK_SIZE
                ]
                random_cursor += len(positions)
            else:
                probabilities = experiment.predict_probabilities(
                    model, activity_vectors, member_ids, remaining_items
                )
                log_scores = np.log(np.clip(probabilities, 1e-8, 1.0)).sum(axis=0)
                # Stable seeded ties make the all-zero first round exploratory
                # and reproducible, matching the API's request-fingerprint tie.
                if round_index == 0 and all_members_new:
                    # Paired cold-start baseline: all-new members have no
                    # learned scores, so select the same random first deck.
                    tie_order = random_order.copy()
                else:
                    tie_order = np.random.default_rng(
                        seed + 2_000_003 * (session["session_id"] + 1) + round_index
                    ).permutation(len(remaining_items))
                order = tie_order[np.argsort(-log_scores[tie_order], kind="stable")]
                positions = remaining_positions[order[:experiment.DECK_SIZE]]

            deck = pool[positions]
            available[positions] = False
            shown_rounds = round_index + 1
            probabilities = experiment.response_probabilities(
                users, activity_vectors, member_ids, deck
            )
            votes = np.zeros_like(probabilities, dtype=np.int8)
            for member_row, user_id in enumerate(member_ids):
                for item_column, item_id in enumerate(deck):
                    response_seed = (
                        seed + int(item_id) * 10_007 + user_id * 97
                    ) % (2**32)
                    response_rng = np.random.default_rng(response_seed)
                    votes[member_row, item_column] = int(
                        response_rng.random() < probabilities[member_row, item_column]
                    )

            votes_seen += int(votes.size)
            all_votes.extend(votes.ravel().tolist())
            yes_needed = experiment.GROUP_SIZE * 3 // 4 + int(
                (experiment.GROUP_SIZE * 3) % 4 != 0
            )
            if first_majority_round is None and np.any(votes.sum(axis=0) >= yes_needed):
                first_majority_round = round_index + 1
            if first_unanimous_round is None and np.any(
                votes.sum(axis=0) == experiment.GROUP_SIZE
            ):
                first_unanimous_round = round_index + 1

            if learn:
                for member_row, user_id in enumerate(member_ids):
                    experiment.update_person_from_votes(
                        model, user_id, activity_vectors, deck, votes[member_row]
                    )

            # This is the app's stopping condition. The model still learns
            # from every explicit vote in the displayed deck before stopping.
            if first_majority_round is not None:
                break

        metric_rounds = (
            first_majority_round
            if first_majority_round is not None
            else experiment.MAX_ROUNDS
        )
        metric_activities = metric_rounds * experiment.DECK_SIZE
        results.append({
            "all_members_new_at_session_start": all_members_new,
            "reached_75pct": first_majority_round is not None,
            "majority_round": first_majority_round,
            "unanimous_round": first_unanimous_round,
            "rounds_to_75pct_capped": metric_rounds,
            "activities_to_75pct_capped": metric_activities,
            "activities_actually_shown": shown_rounds * experiment.DECK_SIZE,
            "votes": votes_seen,
            "acceptance_rate": float(np.mean(all_votes)) if all_votes else 0.0,
        })
    return results


def summarize(rows, name):
    total = len(rows)
    by_round = {
        str(r): float(np.mean([
            row["majority_round"] is not None and row["majority_round"] <= r
            for row in rows
        ]))
        for r in range(1, experiment.MAX_ROUNDS + 1)
    }
    unanimous_by_round = {
        str(r): float(np.mean([
            row["unanimous_round"] is not None and row["unanimous_round"] <= r
            for row in rows
        ]))
        for r in range(1, experiment.MAX_ROUNDS + 1)
    }
    def cohort_summary(cohort_rows):
        if not cohort_rows:
            return {"groups": 0}
        cohort_curve = {
            str(r): float(np.mean([
                row["majority_round"] is not None and row["majority_round"] <= r
                for row in cohort_rows
            ]))
            for r in range(1, experiment.MAX_ROUNDS + 1)
        }
        return {
            "groups": len(cohort_rows),
            "agreement_3_of_4_by_round": cohort_curve,
            "reached_3_of_4_by_round_5": float(np.mean([
                row["reached_75pct"] for row in cohort_rows
            ])),
            "average_rounds_to_first_3_of_4_no_hit_equals_5": float(np.mean([
                row["rounds_to_75pct_capped"] for row in cohort_rows
            ])),
            "average_activities_to_first_3_of_4_no_hit_equals_40": float(np.mean([
                row["activities_to_75pct_capped"] for row in cohort_rows
            ])),
        }

    first_time = [r for r in rows if r["all_members_new_at_session_start"]]
    returning = [r for r in rows if not r["all_members_new_at_session_start"]]
    return {
        "policy": name,
        "groups": total,
        "agreement_3_of_4_by_round": by_round,
        "unanimous_by_round": unanimous_by_round,
        "reached_3_of_4_by_round_5": float(np.mean([r["reached_75pct"] for r in rows])),
        "average_rounds_to_first_3_of_4_no_hit_equals_5": float(np.mean([
            r["rounds_to_75pct_capped"] for r in rows
        ])),
        "average_activities_to_first_3_of_4_no_hit_equals_40": float(np.mean([
            r["activities_to_75pct_capped"] for r in rows
        ])),
        "average_activities_actually_shown": float(np.mean([
            r["activities_actually_shown"] for r in rows
        ])),
        "average_explicit_votes": float(np.mean([r["votes"] for r in rows])),
        "acceptance_rate": float(np.mean([r["acceptance_rate"] for r in rows])),
        "all_members_first_time_group_sessions": cohort_summary(first_time),
        "returning_member_group_sessions": cohort_summary(returning),
    }


def run(seed: int, n_users: int, n_groups: int) -> dict:
    activity_ids, vectors = experiment.load_real_activities()
    candidates = experiment.load_candidates()
    users, by_category = experiment.make_users(seed, n_users)
    sessions = experiment.make_sessions(seed, n_groups, by_category)
    contexts = [{
        "borough": session["borough"],
        "when": session["when"],
        "needs_wheelchair": session["needs_wheelchair"],
    } for session in sessions]
    pools = experiment.build_feasible_pools(candidates, activity_ids, contexts)
    eligible = [(s, p) for s, p in zip(sessions, pools) if len(p) >= experiment.DECK_SIZE]
    sessions = [row[0] for row in eligible]
    pools = [row[1] for row in eligible]

    policy_seed = seed + 1
    random_rows = run_policy(policy_seed, users, sessions, pools, vectors, learn=False)
    learned_rows = run_policy(policy_seed, users, sessions, pools, vectors, learn=True)
    random_summary = summarize(random_rows, "random_same_feasible_pools")
    learned_summary = summarize(learned_rows, "cold_start_individual_online_sgd_product")
    return {
        "benchmark": "real_activity_catalog_cold_start_synthetic_votes",
        "seed": seed,
        "activity_count": len(activity_ids),
        "activity_feature_dimension": int(vectors.shape[1]),
        "simulated_users": n_users,
        "groups_evaluated": len(sessions),
        "group_size": experiment.GROUP_SIZE,
        "agreement_threshold": 0.75,
        "deck_size": experiment.DECK_SIZE,
        "maximum_rounds": experiment.MAX_ROUNDS,
        "warmup_interactions_per_user": 0,
        "item_vectors_and_hard_filters": "reused from the selected real-catalog experiment",
        "cold_start": "zero user vector and zero bias; first deck seeded random tie; update after each displayed deck",
        "online_update": {
            "steps": 8,
            "learning_rate": experiment.ONLINE_SGD_RATE,
            "l2_decay": 0.01,
        },
        "random": random_summary,
        "learned": learned_summary,
        "lift_over_random": {
            "agreement_percentage_points": 100 * (
                learned_summary["reached_3_of_4_by_round_5"]
                - random_summary["reached_3_of_4_by_round_5"]
            ),
            "rounds_saved": (
                random_summary["average_rounds_to_first_3_of_4_no_hit_equals_5"]
                - learned_summary["average_rounds_to_first_3_of_4_no_hit_equals_5"]
            ),
            "activities_saved": (
                random_summary["average_activities_to_first_3_of_4_no_hit_equals_40"]
                - learned_summary["average_activities_to_first_3_of_4_no_hit_equals_40"]
            ),
        },
        "limitations": [
            "Votes are synthetic and generated from the simulator's feature-based hidden preferences.",
            "This cold-start run has zero warm-up votes and is not comparable to the warm-start headline results.",
            "The selected group score still optimizes the experiment's product objective; 75% is the app stop rule.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--users", type=int, default=320)
    parser.add_argument("--groups", type=int, default=1_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.seed, args.users, args.groups)
    output = args.output or SIM_DIR / "results" / f"cold_start_seed_{args.seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
