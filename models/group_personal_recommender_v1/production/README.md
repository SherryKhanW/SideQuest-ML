# Production preparation

`scorer.py` is a small, framework-independent starting point for integrating per-person preference models with the app backend. It contains no pretrained weights, database code, HTTP handlers, user authentication, persistence, or validated real-user hyperparameters. It must be connected to the app's versioned activity feature adapter and real vote history before it can rank MVP activities.

## Contract

For each member, the backend supplies one feature row per activity that member actually saw and the corresponding explicit vote (`Yes=1`, `No=0`). Unseen activities must never be converted to No. `fit_individual_model` fits a regularized logistic regression for that individual. It returns `None` if the user's history is below the caller-provided minimum or has only one vote class; the caller must route that member to a cold-start policy.

Every model records a `feature_schema_version`. Candidate activity vectors must use that exact version and column order. The current SideQuest v1 schema is 21D: 12 category values, price, and 8 vibe values. The synthetic experiment's 21D schema is 13 category/attribute values plus 8 PCA aspects. These are incompatible; this code intentionally does not load experiment weights.

If every member has a fitted model, `rank_group_candidates` estimates each member's Yes probability and ranks by the probability that the required number of members say Yes. With threshold 0.75, the required integer count is `ceil(0.75 * group_size)`: for groups of 2, 3, 4, and 5, this means 2, 3, 3, and 4 Yes votes. Individual probabilities are not returned in the candidate ranking payload, to avoid exposing one member's private preference scores to other group members.

## Integration outline

1. Store the exact activity ID, feature schema version, and exposure timestamp for every card shown to every participant.
2. Store the participant's explicit vote, linked to that exposure. A skipped or unseen item is not a negative label.
3. Rebuild that participant's model from their own labeled history after a vote or in a controlled background job. Keep model coefficients, schema version, history count, and update timestamp under the user's ID.
4. Apply borough, hours/availability, wheelchair, and invalid-item feasibility filters before scoring. Keep price as a ranking signal, not a hard filter.
5. If any member is cold-start, use the separately chosen fallback. Do not silently substitute a group preference vector.
6. Otherwise call the 75% threshold ranker. Persist only the group ranking/session state needed to present cards and collect votes; do not share individual scores with the room.
7. Log model version, schema version, eligible candidate count, shown item IDs, votes, and agreement outcome so offline evaluation can reproduce what happened.

The trip preference form remains logging/analytics data under the current MVP decision. Do not include its fields in the feature adapter or model fit unless a later experiment explicitly evaluates that signal.

## Ranking math and caveats

For each candidate, member models provide probabilities \(p_1,\ldots,p_n\). The scorer computes the probability of at least \(k=\lceil qn\rceil\) Yes votes with a Poisson-binomial dynamic program, assuming conditionally independent member responses. Correlated tastes or shared trip context can violate that assumption. The ranking remains useful as a transparent score, but real calibration and offline/online evaluation are required before displaying it as a probability.

The logistic probabilities also require validation and likely calibration. `regularization_c` and `minimum_interactions` are mandatory inputs by design; this repo does not select them from synthetic results. The scorer currently refits from the supplied history; it does not implement the benchmark's online SGD update. Persistence, concurrency, caching, privacy/retention policy, and cold-start ranking are backend integration responsibilities.
