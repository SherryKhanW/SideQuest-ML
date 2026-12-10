# Production preparation

`scorer.py` contains the experiment-matched individual logistic embedding,
online SGD update, and group ranking math used by the FastAPI service. It
contains no pretrained or synthetic user vectors: each real user starts at a
zero vector and changes only from their own explicit votes.

## Contract

For each member, the backend supplies the exact experiment vector for each
activity that member saw and the corresponding explicit vote (`Yes=1`,
`No=0`). Unseen activities must never be converted to No. The first model is
`theta=0`, `bias=0`, with no warm-up training. After feedback, replay that
person's votes by deck using eight logistic-SGD steps, learning rate 0.08,
and weight decay 0.01. Other members' votes do not update this model.

Every model records a `feature_schema_version`. Candidate vectors use the
experiment's first 13 category/attribute columns plus its final 8 PCA aspects,
standardized over the full experiment catalog and L2-normalized. The API
bundles the exact 46,195 place vectors present in the live app catalog; the
experiment's 882 events are not present in `places_catalog`.

`rank_group_candidates` includes every member, including neutral cold-start
vectors, and ranks by the experiment's product of individual Yes
probabilities. The app separately ends a quest when `ceil(0.75 * group_size)`
members vote Yes: for groups of 2, 3, 4, and 5 this is 2, 3, 3, and 4 Yes
votes. Individual probabilities are not returned to the group.

## Integration outline

1. Store the exact activity ID, feature schema version, and exposure timestamp for every card shown to every participant.
2. Store the participant's explicit vote, linked to that exposure. A skipped or unseen item is not a negative label.
3. Rebuild that participant's model from their own labeled history after a vote or in a controlled background job. Keep model coefficients, schema version, history count, and update timestamp under the user's ID.
4. Apply borough, hours/availability, wheelchair, and invalid-item feasibility filters before scoring. Keep price as a ranking signal, not a hard filter.
5. At cold start, the zero vectors give tied preference scores; break the first-deck tie with a deterministic request-seeded random order. Then update each member's own vector from their votes.
6. Rank with the experiment's product score. Persist only the group ranking/session state needed to present cards and collect votes; do not share individual scores with the room.
7. Log model version, schema version, eligible candidate count, shown item IDs, votes, and agreement outcome so offline evaluation can reproduce what happened.

The trip preference form remains logging/analytics data under the current MVP decision. Do not include its fields in the feature adapter or model fit unless a later experiment explicitly evaluates that signal.

## Ranking math and caveats

For each candidate, member models provide probabilities \(p_1,\ldots,p_n\).
The experiment-matched ranking score is \(\prod_i p_i\), computed as
\(\sum_i \log p_i\). This product optimizes unanimity; the MVP's 75% Yes
threshold is a separate room stopping rule. The score is not necessarily a
calibrated group probability on real users.

The logistic probabilities require validation and likely calibration. The
simulation's warm-up labels are omitted for real users, so its results do not
predict the performance of the first production rounds. Persistence,
concurrency, caching, privacy/retention policy, and real-user evaluation
remain backend responsibilities.
