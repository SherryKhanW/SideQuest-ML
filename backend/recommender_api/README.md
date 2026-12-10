# SideQuest recommender API

FastAPI service for serving the per-person recommendation model. This service is a new backend boundary; the existing SideQuest web app remains the room and voting client. The service receives the locked group, hard-filtered candidate IDs, and member IDs, then returns an ordered deck. It looks up item vectors in its own warm cache. It must not receive or use the logging-only preference form.

## Data-store decision: use the existing Railway Postgres

**We do not need a vector database for the MVP.** Each person has one small learned preference vector (currently about 21 coefficients plus a bias). We look that vector up by user ID, score an eligible set of activities, and update it from that user's votes. This is a normal relational lookup and a small matrix multiply, not a nearest-neighbor search across millions of vectors. A `user_preference_models` row keyed by `user_id` is the right first storage shape.

I connected to the supplied Railway database in a read-only transaction and inspected its schema. It is PostgreSQL 18.7 and currently has one application table, `public.places_catalog`, with exactly 46,195 rows and the expected 49 source columns. There are no application user, room, vote, exposure, or model tables yet. `master_id` is present and unique across all 46,195 current rows, but the database does not enforce it: **the catalog table has no primary key, unique constraint, or indexes, and every column is nullable**. It has only the standard `plpgsql` extension; `pgvector` is not installed. No personal records were selected or printed.

The catalog already contains all five boroughs and 12 activity categories. `wheelchair_entrance` is explicitly true on 26,096 rows, false on 1,268, and unknown on 18,831. `opening_hours` or `open_intervals` is present on 39,755. The app's existing feasibility code treats unknown hours as allowed and unknown wheelchair accessibility as failing when access is required; keep that distinction visible in cards and metrics. `SideQuest/scripts/load_catalog.py` loads the local parquet with `if_exists="replace"`, so it would erase added indexes/constraints on reload. We must change that loader before adding catalog constraints, or keep catalog integrity guarantees in a separate migration strategy.

Recommended MVP ownership:

- **Postgres is the durable source of truth** for `places_catalog`, exposure/vote events, room membership references, and per-user model state.
- Keep the existing activity metadata in `places_catalog`. The pinned 21D features are deterministic and inexpensive to rebuild at startup, so they are cached in FastAPI memory instead of duplicated into another durable table for MVP. Every exposure stores its exact feature snapshot for learning and historical reproducibility.
- Store every displayed activity and explicit Yes/No vote as an interaction/event row. Votes are authoritative; the current user vector is a rebuildable derived value.
- Store each fitted preference vector in one row keyed by user ID, with model version, feature-schema version, coefficients, bias, labeled interaction count, and update timestamp. PostgreSQL `DOUBLE PRECISION[]` is adequate for a fixed small vector; `JSONB` is also viable if human-readable named features are more valuable. Do not install pgvector solely to store these rows.
- At FastAPI startup, read the 46k-ish activity IDs and the raw card/filter/feature input columns into a process-local cache, then precompute the pinned feature matrix there. A 46k × 21 float32 matrix is about 4 MB before metadata, so reloading it is inexpensive. Use Postgres for durable updates and refresh the cache when the catalog or feature version changes. Do not make a second durable copy of catalog data in each service or add Redis for this catalog size.

The current live catalog has no ID index. The in-memory service can load it with a sequential scan and use an in-process ID map, which is acceptable at this size. Before supporting frequent database-side lookups or foreign keys, fix the catalog loader and add a unique key for `master_id` in a controlled migration. The current loader's `to_sql(..., if_exists="replace")` must not be used for ongoing model/event tables because it can replace table definitions and indexes. Add managed migrations for backend-owned tables. Do not give the API's runtime database role permission to replace/drop the catalog.

### When a vector extension could make sense

Consider `pgvector` only if a later item-to-item or semantic retrieval feature needs approximate nearest-neighbor search over a substantially larger embedding collection. Even then, Railway Postgres plus pgvector may be enough; evaluate query latency and index limits before introducing a separate vector service. For today's per-user 21D scores over tens of thousands of catalog activities, loading the item matrix and scoring it is simpler and likely faster.

## Model/data contract and important schema warning

The experiment and current app catalogs must not be conflated. The experiment used 47,077 activities and a 13-category/attribute + 8-PCA representation. The existing app catalog is 46,195 rows with 49 source columns and a different v1 model/feature contract. A same-width vector is not a compatible vector. This API now pins its own production feature schema, `sidequest_personal_content_21_v1`, to the app catalog: 12 category one-hot values, normalized price, and 8 category-imputed vibe values, using the checked-in `feature_spec_v1.json`. It deliberately does not reuse the old K-means centroids. Never copy synthetic user embeddings from the benchmark into app users.

For each user \(u\), store/derive a separate coefficient vector \(\theta_u\) and bias \(b_u\). Given version-matched activity features \(x_i\):

\[
p_{ui}=\sigma(\theta_u^\top x_i+b_u).
\]

For a room threshold \(q\), compute \(k=\lceil q|G|\rceil\) and rank an activity by the Poisson-binomial tail probability that at least \(k\) separate members say Yes. Do not average user vectors into a shared group embedding. Because this relies on member probabilities and conditional independence, treat it as a ranking score until calibration and real-vote validation are complete.

Cold-start users have no reliable individual vector. The current implementation uses a transparent rating/review-quality score with a small category-diversity penalty for the whole group if any member lacks a compatible model. Once every member has at least `MODEL_MIN_VOTES` labeled exposures (default 20, not yet validated on pilot data) and both Yes and No labels, the service fits an individual L2-regularized logistic model (default `C=3`, also not validated on pilot data). The saved benchmark's `C=3` does not validate this setting for real people. Unseen activities are not negative feedback. A missing vote is not a No.

## Service boundary

The intended deployment is one FastAPI Railway service alongside the existing web app, connected to the same Railway Postgres. The web backend calls the recommendation service server-to-server with a service credential; clients should not be able to submit another user's ID or inspect private per-user scores. The app's normalized guest username is the temporary `user_id`; the room backend must resolve it from the active session and never trust a user ID sent directly by a browser. Keep room/vote authorization in the app's trusted backend contract. The model service is stateless between requests apart from its process-local activity cache; durable user history and model state live in Postgres. Each Uvicorn worker owns a separate cache copy, so start with one worker and scale only after measuring memory and throughput.

Internal recommendation and feedback routes implemented in the scaffold (the model tables still require migration before these routes can run):

`POST /internal/v1/recommendations` — the room backend sends members and the exact activity IDs that passed hard feasibility. FastAPI looks those IDs up in its cache, loads each member's own model, ranks by the chance of reaching the configured Yes threshold, and records what was exposed for later learning.

```json
{
  "room_id": "opaque-room-id",
  "round_id": "opaque-round-id",
  "member_ids": ["member-a", "member-b", "member-c", "member-d"],
  "threshold": 0.75,
  "feature_schema_version": "sidequest_personal_content_21_v1",
  "eligible_activity_ids": ["catalog-id-1", "catalog-id-2"],
  "exclude_activity_ids": [],
  "deck_size": 8
}
```

The response contains ordered activity IDs, an opaque ranker/model version, and a `mode` of `personalized` or `cold_start`. It does not include member-level probabilities or vectors. The room backend remains responsible for card display, voting threshold completion, and room state. If even one group member lacks a compatible fitted model, the service uses the explicit quality-plus-category-diversity cold-start policy for the whole group rather than dropping that member from the group score.

`PUT /internal/v1/feedback` — after the room backend accepts a participant's explicit vote, it forwards `{room_id, round_id, user_id, activity_id, vote}`. FastAPI verifies that the item was exposed to that user in that round, updates the event idempotently, then refits only that user's logistic model once the configurable minimum number of votes (default 20) and both vote classes are present. Unknown/unshown activities are rejected; unseen items never become negatives. Service-to-service authentication protects both internal routes and authenticates the app backend, not the end user.

Operational routes are `GET /health`, `GET /ready`, and `GET /v1/catalog/status`. The catalog-status route returns only counts and cache metadata. Readiness stays false until both the catalog and model-storage tables are present.

### New Postgres model tables

`migrations/001_preference_storage.sql` defines:

- `recommendation_decks`: idempotent room/round deck snapshots so request retries return the same ordered activities.
- `user_activity_exposures`: one row per participant/activity exposure in a round, with nullable vote. This is the source for reconstructing observed training data; an unvoted row remains unlabeled.
- `user_preference_models`: one coefficient array and bias per user and feature schema, keyed by the same user ID the room backend uses. On a user's first recommendation request, the API creates their own 21-zero vector with `model_status='cold_start'`; that neutral vector is stored but never mistaken for a learned preference. After enough of that user's own Yes/No feedback (default 20 examples and both classes), the API fits and stores their coefficients and changes status to `trained`. The feature-schema part of the key keeps old vectors separate if the representation changes.

The exposure row stores the exact feature vector used for that item at exposure time. This prevents catalog updates from silently changing the features behind older votes.

There is no user-vector nearest-neighbor query, so coefficients are stored as a native Postgres `DOUBLE PRECISION[]`, not as a pgvector column. The first migration intentionally has no foreign key to `places_catalog`: that table currently lacks an enforced activity key and the existing import script replaces it. We should repair the catalog import/identity contract before adding that FK.

The initial migration was applied transactionally to the SideQuest Railway production database on 2026-12-09. It created the three model-owned tables and indexes without changing `places_catalog`. Do not rerun it against that database; future schema changes should use a follow-up migration.

## Folder contents and local run

- `app/main.py`: FastAPI service with liveness, readiness, catalog status, internal ranking, and feedback routes.
- `app/catalog.py`: process-local activity metadata and feature cache loader.
- `app/features.py` and `app/assets/feature_spec_v1.json`: fixed 21D app-catalog representation: 12 category bits, normalized price, and 8 imputed vibe aspects.
- `app/ranking.py`, `app/schemas.py`: group ranking/cold-start logic and validated HTTP payloads.
- `requirements.txt`: service runtime dependencies.
- `.env.example`: variable names only; never put real Railway credentials in this repo.

```sh
cd backend/recommender_api
.venv/bin/uvicorn app.main:app --reload --env-file .env
```

The local ignored `.env` is already created in this workspace. On another
clone, copy `.env.example` to `.env`, fill in that environment's Railway
`DATABASE_URL`, and generate a private `RECOMMENDER_SERVICE_TOKEN`. Put the
same token in the Flask app's ignored `.env` with
`RECOMMENDER_BASE_URL=http://127.0.0.1:8000`. Never commit either `.env`.
For Railway, use service variables instead of uploading a local `.env` file.

`GET /health` reports process liveness. On startup, the service reads the existing `public.places_catalog` into a process-local cache and encodes each modelable activity with the app's checked-in feature specification. The recommendation and feedback routes are deployed and their storage migration is applied. The feature representation is explicit and versioned; its suitability and minimum-history/regularization settings still need evaluation on real pilot votes. Configure a long random `RECOMMENDER_SERVICE_TOKEN` shared only between the web backend and this service.

Set `DATABASE_URL` using Railway's reference variable/secret configuration. Never commit the actual value. The example `.env.example` is deliberately non-secret.

## Railway deployment and smoke-test results

The FastAPI service is deployed in the existing `sidequest` Railway project as `recommender-api`:

- Base URL: `https://recommender-api-production-03dc7e98.up.railway.app`
- `GET /health`: returns `{"status":"ok"}`.
- `GET /ready`: returns `status=ready`; all 46,195 catalog rows are cached under `sidequest_personal_content_21_v1` (21 features).
- `GET /v1/catalog/status`: operational counts and cache metadata only.
- The service uses Railway's `Postgres.DATABASE_URL` variable reference and a private `RECOMMENDER_SERVICE_TOKEN`.
- Railway routes the generated domain to port 8080, matching the injected `$PORT` at runtime.

The 2026-12-09 end-to-end smoke checks used unique temporary room/user IDs and real catalog item IDs. They verified that missing service credentials receive 401, an eligible pool produces an 8-item cold-start deck, retrying a room/round returns the identical deck, and a submitted explicit vote is stored. A separate learning check submitted 20 temporary Yes/No labels for each of two test users, verified that both users reached `trained`, confirmed their coefficient vectors differed, and saw the next deck switch to `personalized`. All temporary deck, exposure, and user-model rows from both checks were deleted afterward. These are integration and plumbing checks using synthetic test votes; they are not evidence that the learned ranker improves real user outcomes or that its probabilities are calibrated.

For the SideQuest room backend, configure Railway `RECOMMENDER_BASE_URL` to the base URL above and set the same private `RECOMMENDER_SERVICE_TOKEN` on the Flask service. The model API expects the Flask backend to send authenticated requests to `/internal/v1/recommendations` and `/internal/v1/feedback`. The browser must continue to call Flask rather than this model service directly. The deployed service has not yet been wired into room voting; that remains the app integration task.
