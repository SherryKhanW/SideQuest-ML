# SideQuest Recommender API

FastAPI service for per-person activity recommendations. Flask owns rooms,
membership, session authorization, hard-feasibility filtering, votes, and the
75%-Yes quest stopping rule. This service ranks the already-feasible activity
IDs, stores the exact item vectors shown, and learns a separate model for each
real username from that user's explicit votes. The browser must never call the
model service directly.

## Model parity with the experiment

The production source now uses the same item representation, individual model,
initial ranking rule, group score, and online update rule as
[`models/group_personal_recommender_v1/experiments/simulation/run_synthetic_benchmark.py`](../../models/group_personal_recommender_v1/experiments/simulation/run_synthetic_benchmark.py).
The key production change is that a real user begins with a neutral zero vector
and learns only from their own votes; no simulated or pretrained user vectors
are shipped.

### Activity vectors

The shared `sq_form_embed` feature cache contains 47,077 real activities with
92 rich features. The experiment selects columns 0–12 (13 category/attribute
features) plus the final 8 PCA aspects. Those PCA aspects were projected from
structured and text-derived features. It standardizes the 21 selected values
over the full 47,077-item catalog and then L2-normalizes each activity row.
That exact transform is used to create
`app/assets/experiment_activity_vectors_v1.npz` (8.2 MB): all 46,195 places
present in the app's Postgres table are matched by ID; the other 882 cached
items are events, which are not in the current `places_catalog` table.

The API loads these precomputed 21D vectors into process memory on startup and
aligns them with Postgres rows by `master_id`. It does not fit PCA or generate
text features in Railway. Text contributes upstream through the PCA aspects;
the scoring model consumes the selected 13+8 vector. Exposures save the exact
vector snapshot used for each recommendation, so later asset changes do not
rewrite old training examples.

To rebuild the artifact from the canonical shared experiment cache:

```sh
cd backend/recommender_api
python scripts/export_experiment_activity_vectors.py \
  --cache-dir /absolute/path/to/sq_form_embed/output \
  --output app/assets/experiment_activity_vectors_v1.npz
```

Do not change feature ordering, full-catalog standardization, normalization,
or the schema version without rebuilding the asset and evaluating a new model
version. The current schema identifier is
`sq_exp_personal_13cat_pca8_v1`.

### Real-user cold start and online learning

For each person (u), store that person's 21D coefficient vector
\(\theta_u\) and bias \(b_u\). For item vector \(x_i\):

\[
P_u(\mathrm{Yes}\mid i)=\sigma(\theta_u^\top x_i+b_u).
\]

A first-time user starts with \(\theta_u=0\), \(b_u=0\), and no training
history. The first feasible deck therefore has tied preference scores; a
request-fingerprint-seeded permutation breaks those ties reproducibly. Once
votes arrive, the service rebuilds only that person's vector by replaying that
person's explicit votes, grouped by recommendation deck, with the experiment's
8 logistic-SGD steps, learning rate 0.08, and L2 decay 0.01. A duplicate vote
replays to the same model state. A missing or unseen vote is never a No. Other
group members' votes never enter this user's update, and the service never
creates a shared group-preference vector.

The experiment's selected group ranker scores an item with the product of all
members' Yes probabilities (implemented as a sum of log probabilities),
exactly as in the simulation. The app's 75% Yes rule remains its separate
stopping rule; `required_yes_count` tells Flask how many Yes votes that group
size needs. The service does not return individual probabilities or user
vectors.

This cold-start production path has not received the simulation's 80 warm-up
labels per person. Its real-user performance is therefore unknown, and the
experiment's headline results must not be presented as the expected app
performance. A separate zero-warm-up simulation is documented in the model
README and `experiments/simulation/results/cold_start_seed_20261209.json`; its
votes are synthetic and do not validate real-user quality. The first round is
necessarily exploratory.

## Data and storage

Use the existing Railway Postgres; a vector database is unnecessary for
21-value user vectors and catalog-wide scoring. `places_catalog` remains the
catalog source, while the vectors are bundled as a compact, versioned artifact
and cached in FastAPI RAM. There is one in-memory cache per Uvicorn worker, so
start with one worker.

The initial migration was applied transactionally to the SideQuest Railway
production database on 2026-12-09. It added these three model-owned tables and
did not modify `places_catalog`:

- `recommendation_decks`: immutable room/round response snapshots; retries
  with the same request return the same deck.
- `user_activity_exposures`: one row for each member/item shown, with the exact
  vector snapshot and a nullable explicit vote.
- `user_preference_models`: separate feature-versioned coefficient vector,
  bias, interaction count, and update time per real user.

The migration's `regularization_c` column is a legacy required field from the
original batch-fit design. The cold-start model does not read it; updates use
the experiment's fixed L2 decay of 0.01.

The live catalog has 46,195 rows and 49 source columns. Its `master_id` values
are unique in the data but not enforced by an index or constraint. The existing
catalog loader uses `if_exists="replace"`; repair that loader before adding a
foreign key or catalog constraint. Do not let the API runtime role replace or
drop the catalog.

## API contract

Flask must resolve member IDs from the authorized room session and call the API
server-to-server with `X-Service-Token`. The token authenticates the backend;
it does not replace Flask's room authorization.

`POST /internal/v1/recommendations` accepts the member IDs and exact hard-
filtered pool. Price remains a soft signal in the feature vector, not a hard
filter. Borough, hours, wheelchair access, and other feasibility decisions
belong to Flask.

```json
{
  "room_id": "opaque-room-id",
  "round_id": "opaque-round-id",
  "member_ids": ["member-a", "member-b", "member-c", "member-d"],
  "threshold": 0.75,
  "feature_schema_version": "sq_exp_personal_13cat_pca8_v1",
  "eligible_activity_ids": ["catalog-id-1", "catalog-id-2"],
  "exclude_activity_ids": [],
  "deck_size": 8
}
```

The response returns ordered activity IDs, `mode` (`cold_start` or
`personalized`), `required_yes_count`, ranker version, and feature schema. Flask
hydrates IDs into card data and owns the vote/round/quest lifecycle.

`PUT /internal/v1/feedback` accepts `{room_id, round_id, user_id,
activity_id, vote}` after Flask has accepted the vote. The API requires a
matching exposure. It stores Yes/No and rebuilds only that user's vector from
their own vote history.

Operational endpoints are `GET /health`, `GET /ready`, and
`GET /v1/catalog/status`. Readiness requires the catalog and model tables.
Catalog status exposes counts and schema metadata only.

## Local run

```sh
cd backend/recommender_api
cp .env.example .env  # fill in this environment's secrets locally
.venv/bin/uvicorn app.main:app --reload --env-file .env
```

The local ignored `.env` in the original workspace must never be committed.
On another clone, use that environment's `DATABASE_URL` and generate a private
`RECOMMENDER_SERVICE_TOKEN`. Put the same token in Flask's ignored `.env`.
Railway should use its `Postgres.DATABASE_URL` reference variable and secret
variables; never copy secrets into source control.

## Deployment status and validation

The Railway service `recommender-api` is at
`https://recommender-api-production-03dc7e98.up.railway.app`. That live
revision was deployed before this experiment-parity correction and still uses
the superseded app-specific 12-category/price/8-vibe feature adapter and
20-vote batch fit. **Do not connect Flask traffic to that revision.** The
corrected branch has been validated locally against the live catalog and
model tables; deploy this source from GitHub after it is merged to `main`, then
verify the new schema in `/v1/catalog/status` and run the API smoke flow again.

The corrected local smoke flow verified exact feature-schema response,
service-token rejection, deterministic retry, cold-start ranking, individual
updates after one deck, distinct vectors for two users, idempotent duplicate
votes, and transition to personalized mode. Temporary test rows were deleted.
The selected feature vectors were also compared against the canonical full
experiment transform. These are implementation checks, not real-user quality
evidence.
