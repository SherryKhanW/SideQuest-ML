# Group Personal Recommender v1

This folder is the curated handoff for the current per-person group recommender work: the real-catalog simulation, its saved result files, and a production-preparation scorer. It is on branch `feature/group-personal-recommender-mvp` in `SideQuest-ML`.

## What the model is

The recommender keeps a separate preference model for every participant. It does not construct or learn a shared group preference vector. Each person has a parameter vector over activity features; the group ranker combines the individual Yes probabilities for each candidate. The selected experiment ranks by the product of member Yes probabilities to favor unanimity. The app's 75% Yes requirement remains the quest stopping rule.

Precisely, the activity representation \(x_i\) is a fixed, content-based vector built from the catalog; it is not a trainable activity-ID embedding. It is the experiment's 13 category/attribute values plus 8 PCA aspects projected from structured and text-derived inputs, standardized over the full experiment catalog and L2-normalized. The per-person coefficient vector \(\theta_u\) is learned from that person's votes. This is a personalized linear/logistic content recommender, not collaborative filtering or a jointly trained two-tower model. The production API uses the same vectors and scoring/update math, but real users start from zero instead of receiving the simulation's warm-up training history.

For person \(u\), activity feature vector \(x_i\), coefficients \(\theta_u\), and bias \(b_u\), the individual probability is

\[
p_{ui} = P(y_{ui}=1\mid x_i,u) = \sigma(\theta_u^\top x_i+b_u),
\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
\]

The benchmark's unanimous score is

\[
S_{\mathrm{all}}(i\mid G)=\prod_{u\in G}p_{ui},
\]

computed in log space for numerical stability. The production replica keeps
this same product score; the app's 75% Yes threshold is a separate stopping
rule. A zero-warm-up synthetic simulation now evaluates that production
learning path, but it does not establish real-user performance or make the
warm-start headline results applicable to the app.

## Experiment and data boundary

The simulation uses **47,077 real NYC activity records and their real 21-dimensional feature vectors**, loaded through the existing `sq_form_embed` catalog and feature-cache pipeline. Candidate pools apply the existing hard feasibility checks:

- borough;
- known opening hours and event schedule;
- wheelchair access when requested;
- invalid catalog records.

Price is represented as a soft preference signal, not a hard exclusion. If a venue's hours are unknown, the historical feasibility logic allows it.

The *people and preference labels are simulated*, not collected from app users. The benchmark generates 320 synthetic people, each with 80 simulated training votes and 16 held-out votes. It evaluates 1,000 four-person groups, with persistent people across group sessions. Group membership is composed to create some shared interests and some preference diversity. The 21D experiment feature vector uses 13 category/attribute values plus 8 PCA aspects derived upstream from structured and text features.

The benchmark's labels are generated from the same feature family used by its recommender. This is a controlled simulation and a useful implementation comparison; it is not evidence that the same performance will transfer to real people. No real user preference embeddings or production-ready weights are included.

The live app catalog contains 46,195 places, all of which match experiment vectors in the shared activity-feature cache. The experiment cache also has 882 events, but they are absent from the current app catalog. Do not load synthetic user coefficients into real accounts; production users start with their own zero vector and learn from their own explicit votes.

## Headline results

Main evaluation: `experiments/simulation/results/independent_seed_20261209.json` (seed 20261209; 1,000 groups; deck size 8; at most 5 rounds). A round exposes 8 activities; average activities equals average rounds times 8.

| Metric (per group unless stated) | Random from same feasible pool | Learned person models |
|---|---:|---:|
| Unanimous agreement by round 5 | 4.9% | 52.4% |
| Unanimous agreement in round 1 | 1.1% | 27.3% |
| Average rounds to first unanimous activity (no hit = 5) | 4.896 | 3.425 |
| Average activities to first unanimous activity (no hit = 40) | 39.168 | 27.400 |
| At least 3 of 4 Yes by round 5 | 52.8% | 98.6% |
| Average rounds to first 3-of-4 Yes activity (no hit = 5) | 3.686 | 1.266 |
| Average activities to first 3-of-4 Yes activity (no hit = 40) | 29.488 | 10.128 |
| Held-out individual AUC | 0.495 empirical random-score baseline | 0.806 learned |

**How to read the averages:** every evaluated group contributes one value. A group that does not hit the specified agreement condition in five rounds is assigned 5 rounds (40 activities). So these are restricted-horizon search costs across all groups, not averages over successful groups only. For example, the learned unanimous rate is 52.4%; the 3.425 average includes the 47.6% that did not find unanimity and were assigned the full five rounds.

The individual random-score AUC is theoretically 0.5 when scores carry no information; the recorded seeded random scores happened to produce 0.495 on this finite held-out sample. AUC here pools the 16 held-out responses per synthetic person (5,120 person/activity pairs). Learned AUC is 0.806. It is not a group success metric and is still measured on synthetic labels.

The benchmark's older headline criterion is unanimity, whereas the MVP plans to end a quest at 75% Yes. In a four-person group that is 3 of 4, and the simulation reports 98.6% learned success by round five on that criterion. The separate “80% unanimous groups” diagnostic was **not reached** by either policy within five rounds (52.4% learned vs 4.9% random). These are distinct thresholds; do not interpret the unanimous result as a measured 75%-threshold production outcome.

### Seed sensitivity

`experiments/simulation/results/four_seed_robustness.json` and `four_seed_summary.json` preserve the four-seed, 500-groups-per-seed robustness run. Across those seeds:

- learned unanimous agreement averaged 44.35% (range 43.2–45.6%);
- random agreement averaged 4.8–5.2% per seed;
- the learned policy saved an average 1.3335 rounds, or 10.668 activities, per group;
- held-out individual AUC ranged approximately 0.809–0.819.

The four-seed agreement is lower than the 1,000-group headline run. Treat the values as seed-dependent simulation evidence, not as a single stable real-world forecast. The stored paired group bootstrap intervals are in the detailed JSON.

### Earlier tuning snapshot

`tuning_seed_20261208.json` contains a distinct 300-group tuning run with multiple policy variants and feature/projection ablations. It is retained for methodological context, not combined with the main headline table: it has a different seed, sample size, candidate policies, and training setup. Prefer the independent-seed result for the headline comparison.

## Files

- [`experiments/simulation/README.md`](experiments/simulation/README.md): setup, data provenance, commands, and result file guide.
- [`experiments/simulation/run_synthetic_benchmark.py`](experiments/simulation/run_synthetic_benchmark.py): selected historical full benchmark runner.
- [`experiments/simulation/tune_models.py`](experiments/simulation/tune_models.py): older tuning and ablation runner.
- [`experiments/simulation/run_seed_sweep.py`](experiments/simulation/run_seed_sweep.py): script to reproduce a multi-seed sweep.
- [`experiments/simulation/results/`](experiments/simulation/results/): immutable JSON snapshots of reported runs.
- [`production/README.md`](production/README.md): integration contract and current limitations.
- [`production/scorer.py`](production/scorer.py): experiment-matched individual online SGD update and product scorer.
- [`experiments/simulation/run_cold_start_benchmark.py`](experiments/simulation/run_cold_start_benchmark.py) and [`experiments/simulation/results/cold_start_seed_20261209.json`](experiments/simulation/results/cold_start_seed_20261209.json): zero-warm-up production-path simulation and full metrics.

The large catalog, raw source records, and generated feature cache are intentionally not duplicated here. The experiment runner reuses the existing `sq_form_embed` implementation and cache; see the experiment README for environment variables and prerequisites.

## Production decision and cold-start simulation

For the MVP, retain each user's votes against the exact activities they were shown. Fit or update that user's preference model only from their own observed Yes/No votes; an activity a user has not voted on is not a No. Store model schema version and update timestamp. Keep the trip-preference form as analytics/logging only, consistent with the current product decision. Enforce feasibility filters before ranking.

Production begins at cold start: each user's vector and bias start at zero, so
the first deck is a seeded randomized tie over the feasible pool. After each
deck's explicit votes, the API applies the experiment's eight-step logistic
SGD update separately to each member. No member's votes update another
member's vector; there is no group embedding and no synthetic warm-start.

The experiment's headline results include 80 synthetic warm-up votes per user;
they are not expected production performance for cold-start users. A separate
zero-warm-up simulation now evaluates the production learning path. In this
run, all 320 synthetic people start with zero vectors, votes update only the
individual who cast them, and people retain their learned vectors across group
sessions. The experiment's real 47,077-item catalog features and feasibility
filters are reused. There are 1,000 four-person sessions, eight activities per
round, five rounds maximum, and the app's 3-of-4 stop condition.

| Cold-start metric | Random | Learned online |
| --- | ---: | ---: |
| 3-of-4 agreement by round 5 | 52.8% | 93.5% |
| Average rounds to first 3-of-4 Yes (no hit = 5) | 3.686 | 1.790 |
| Average activities to first 3-of-4 Yes (no hit = 40) | 29.488 | 14.320 |
| Unanimous agreement by round 5 | 3.3% | 19.1% |

The learned policy saves 1.896 rounds and 15.168 shown activities on average
in this simulator. The first-time cohort, defined as sessions where all four
people have never appeared in an earlier simulated group, contains only 26
groups: 3-of-4 by round 5 is 42.3% random versus 84.6% learned, with 3.846
versus 3.000 average rounds (miss = 5). That small cohort is noisy. Round-one
results are paired: both policies use the same random first deck because all
new user scores are tied.

These are synthetic votes generated from feature-based hidden preferences,
not real-user results. Returning groups benefit from each person's votes in
earlier sessions. The simulator is favorable to this content model, so these
numbers establish an implementation/evaluation baseline, not expected app
performance. Collect consented real votes and evaluate by person and time;
measure individual discrimination/calibration and agreement/time-to-agreement
against random and non-personalized baselines across group sizes and hard
constraint combinations.
