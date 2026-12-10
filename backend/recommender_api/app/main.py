"""FastAPI service for personalized activity ranking and vote learning."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys
from typing import Annotated, AsyncIterator
from uuid import uuid4

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.catalog import CatalogSnapshot, load_catalog
from app.features import FEATURE_DIMENSION, FEATURE_SCHEMA_VERSION
from app.ranking import (
    MEMBER_COVER_SUFFIX,
    RANKER_VERSION,
    score_candidates,
)
from app.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationItem,
)

from models.group_personal_recommender_v1.production.scorer import update_individual_embedding


def _database_url() -> str | None:
    """Read and normalize Railway's Postgres URL without logging its value."""
    url = os.getenv("DATABASE_URL")
    if not url:
        return None
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def _make_engine() -> Engine | None:
    url = _database_url()
    return create_engine(url, pool_pre_ping=True) if url else None


engine = _make_engine()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Warm the process-local catalog once before serving recommendation calls."""
    application.state.catalog = None
    application.state.catalog_error = None
    if engine is not None:
        try:
            application.state.catalog = load_catalog(engine)
        except (SQLAlchemyError, ValueError) as exc:
            application.state.catalog_error = type(exc).__name__
    yield
    if engine is not None:
        engine.dispose()


app = FastAPI(
    title="SideQuest Recommender API",
    version="0.1.0",
    description="Per-person activity ranking service for SideQuest.",
    lifespan=lifespan,
)


def require_service_token(
    supplied: Annotated[str | None, Header(alias="X-Service-Token")] = None,
) -> None:
    expected = os.getenv("RECOMMENDER_SERVICE_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Internal API credential is not configured")
    if supplied is None or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Unauthorized service")


def _catalog() -> CatalogSnapshot:
    catalog: CatalogSnapshot | None = getattr(app.state, "catalog", None)
    if catalog is None:
        raise HTTPException(status_code=503, detail="Activity catalog cache is not ready")
    return catalog


def _require_db() -> Engine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Database is not configured")
    return engine


def _fingerprint(request: RecommendationRequest, eligible: list[str], excluded: list[str]) -> str:
    canonical = {
        "room_id": request.room_id,
        "round_id": request.round_id,
        "member_ids": sorted(set(request.member_ids)),
        "threshold": request.threshold,
        "eligible_activity_ids": eligible,
        "exclude_activity_ids": excluded,
        "deck_size": request.deck_size,
        "feature_schema_version": request.feature_schema_version,
    }
    if request.member_categories is not None:
        canonical["member_categories"] = {
            member_id: sorted(set(categories))
            for member_id, categories in request.member_categories.items()
        }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    """Liveness only: confirms the ASGI process is responding."""
    return {"status": "ok"}


@app.get("/ready", tags=["operations"])
def ready() -> dict[str, str]:
    """Readiness: confirms Postgres is reachable and catalog cache is warm."""
    db = _require_db()
    catalog = _catalog()
    try:
        with db.connect() as connection:
            catalog_exists, recommendation_storage_ready = connection.execute(
                text("""SELECT to_regclass('public.places_catalog') IS NOT NULL,
                                 to_regclass('public.recommendation_decks') IS NOT NULL
                                 AND to_regclass('public.user_activity_exposures') IS NOT NULL
                                 AND to_regclass('public.user_preference_models') IS NOT NULL""")
            ).one()
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Postgres is not ready") from exc
    if not catalog_exists:
        raise HTTPException(status_code=503, detail="places_catalog table is missing")
    if not recommendation_storage_ready:
        raise HTTPException(status_code=503, detail="Recommender storage migration is not applied")
    return {
        "status": "ready",
        "catalog": "places_catalog",
        "source_rows": str(catalog.source_row_count),
        "feature_rows": str(catalog.size),
        "model_storage": "ready",
    }


@app.get("/v1/catalog/status", tags=["operations"])
def catalog_status() -> dict[str, object]:
    """Operational cache metadata only; never returns activity or user data."""
    catalog = _catalog()
    return {
        "source": "public.places_catalog",
        "cached_activity_count": catalog.size,
        "source_row_count": catalog.source_row_count,
        "loaded_at": catalog.loaded_at.isoformat(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dimension": FEATURE_DIMENSION,
    }


@app.post(
    "/internal/v1/recommendations",
    response_model=RecommendationResponse,
    tags=["internal"],
    dependencies=[Depends(require_service_token)],
)
def recommendations(request: RecommendationRequest) -> RecommendationResponse:
    """Rank the app-supplied hard-feasible pool and persist member exposures.

    This route is internal to the trusted room backend. It never returns user
    vectors or per-member probabilities. The caller must authorize the room,
    resolve the members from its session state, and pass only eligible IDs.
    """
    if request.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise HTTPException(status_code=409, detail="Unsupported activity feature schema")
    if len(set(request.member_ids)) != len(request.member_ids):
        raise HTTPException(status_code=422, detail="Group member IDs must be unique")
    if request.member_categories and not set(request.member_categories) <= set(request.member_ids):
        raise HTTPException(status_code=422, detail="member_categories keys must be group member IDs")
    ranker_version = RANKER_VERSION + (MEMBER_COVER_SUFFIX if request.member_categories else "")

    catalog = _catalog()
    db = _require_db()
    excluded = sorted(set(request.exclude_activity_ids))
    candidate_ids = sorted(set(request.eligible_activity_ids) - set(excluded))
    unknown_ids = [activity_id for activity_id in candidate_ids if activity_id not in catalog.by_id]
    if unknown_ids:
        raise HTTPException(status_code=422, detail="Eligible pool contains unknown activity IDs")
    if not candidate_ids:
        raise HTTPException(status_code=422, detail="No eligible activities remain after exclusions")

    fingerprint = _fingerprint(request, candidate_ids, excluded)
    try:
        with db.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                {"lock_key": f"{request.room_id}/{request.round_id}"},
            )
            existing = connection.execute(
                text("""SELECT request_fingerprint, response_json
                        FROM recommendation_decks
                        WHERE room_id=:room_id AND round_id=:round_id"""),
                {"room_id": request.room_id, "round_id": request.round_id},
            ).mappings().first()
            if existing:
                if existing["request_fingerprint"] != fingerprint:
                    raise HTTPException(status_code=409, detail="Round already has a different recommendation deck")
                return RecommendationResponse.model_validate(existing["response_json"])

            # Create one private neutral vector row for every newly seen user.
            # The neutral vector contributes an uninformative 0.5 probability;
            # it becomes personalized only after this user's votes update it.
            profile_rows = [
                {
                    "user_id": user_id,
                    "schema": FEATURE_SCHEMA_VERSION,
                    "model": "experiment_person_embedding_online_sgd_v1",
                    "status": "cold_start",
                    # Kept for the initial table contract; online updates use
                    # the experiment's 0.08 learning rate, 8 steps, and 0.01 L2.
                    "regularization_c": 3.0,
                    "coefficients": np.zeros(FEATURE_DIMENSION, dtype=float).tolist(),
                }
                for user_id in request.member_ids
            ]
            connection.execute(
                text("""INSERT INTO user_preference_models
                            (user_id, feature_schema_version, model_version, model_status,
                             regularization_c, coefficients, intercept, labeled_vote_count)
                        VALUES (:user_id, :schema, :model, :status, :regularization_c,
                                CAST(:coefficients AS DOUBLE PRECISION[]), 0.0, 0)
                        ON CONFLICT (user_id, feature_schema_version) DO NOTHING"""),
                profile_rows,
            )
            model_query = text("""SELECT user_id, feature_schema_version, model_version,
                                       model_status, regularization_c, coefficients,
                                       intercept, labeled_vote_count
                                FROM user_preference_models
                                WHERE user_id IN :member_ids
                                  AND feature_schema_version=:schema""").bindparams(
                bindparam("member_ids", expanding=True)
            )
            model_rows = connection.execute(
                model_query,
                {"member_ids": request.member_ids, "schema": FEATURE_SCHEMA_VERSION},
            ).mappings()
            member_models = {row["user_id"]: dict(row) for row in model_rows}
            ordered_indices, mode, required_yes_count = score_candidates(
                catalog,
                member_models,
                request.member_ids,
                candidate_ids,
                request.threshold,
                request.deck_size,
                int(fingerprint[:16], 16),
                member_categories=request.member_categories,
            )
            if not ordered_indices:
                raise HTTPException(status_code=422, detail="No rankable activities")

            recommendations_out = [
                RecommendationItem(
                    activity_id=catalog.rows[index]["master_id"],
                    position=position,
                )
                for position, index in enumerate(ordered_indices, start=1)
            ]
            response = RecommendationResponse(
                room_id=request.room_id,
                round_id=request.round_id,
                recommendations=recommendations_out,
                eligible_pool_size=len(candidate_ids),
                required_yes_count=required_yes_count,
                mode=mode,
                ranker_version=ranker_version,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
            )
            connection.execute(
                text("""INSERT INTO recommendation_decks
                            (room_id, round_id, request_fingerprint, response_json, ranker_version)
                        VALUES (:room_id, :round_id, :fingerprint, CAST(:response AS JSONB), :ranker)
                        ON CONFLICT (room_id, round_id) DO NOTHING"""),
                {
                    "room_id": request.room_id,
                    "round_id": request.round_id,
                    "fingerprint": fingerprint,
                    "response": json.dumps(response.model_dump()),
                    "ranker": ranker_version,
                },
            )
            # Snapshot the exact item vector used at recommendation time. This
            # preserves the training representation if the catalog later changes.
            exposure_rows = []
            for item in recommendations_out:
                item_index = catalog.by_id[item.activity_id]
                for user_id in request.member_ids:
                    exposure_rows.append({
                        "exposure_id": str(uuid4()),
                        "room_id": request.room_id,
                        "round_id": request.round_id,
                        "user_id": user_id,
                        "activity_id": item.activity_id,
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "feature_snapshot": catalog.features[item_index].astype(float).tolist(),
                    "ranker_version": ranker_version,
                        "rank_position": item.position,
                    })
            connection.execute(
                text("""INSERT INTO user_activity_exposures
                            (exposure_id, room_id, round_id, user_id, activity_id,
                             feature_schema_version, feature_snapshot, ranker_version,
                             rank_position)
                        VALUES (:exposure_id, :room_id, :round_id, :user_id, :activity_id,
                                :feature_schema_version, :feature_snapshot, :ranker_version,
                                :rank_position)
                        ON CONFLICT (room_id, round_id, user_id, activity_id) DO NOTHING"""),
                exposure_rows,
            )
            return response
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Recommendation storage is unavailable; verify the model migration is applied",
        ) from exc


@app.put(
    "/internal/v1/feedback",
    response_model=FeedbackResponse,
    tags=["internal"],
    dependencies=[Depends(require_service_token)],
)
def feedback(request: FeedbackRequest) -> FeedbackResponse:
    """Persist an explicit vote and replay only that person's online updates."""
    db = _require_db()
    try:
        with db.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                {"lock_key": f"user-model/{FEATURE_SCHEMA_VERSION}/{request.user_id}"},
            )
            exposure = connection.execute(
                text("""SELECT feature_schema_version
                        FROM user_activity_exposures
                        WHERE room_id=:room_id AND round_id=:round_id
                          AND user_id=:user_id AND activity_id=:activity_id
                        FOR UPDATE"""),
                {
                    "room_id": request.room_id,
                    "round_id": request.round_id,
                    "user_id": request.user_id,
                    "activity_id": request.activity_id,
                },
            ).mappings().first()
            if exposure is None:
                raise HTTPException(status_code=404, detail="No matching activity exposure")
            feature_schema_version = exposure["feature_schema_version"]
            if feature_schema_version != FEATURE_SCHEMA_VERSION:
                raise HTTPException(status_code=409, detail="Exposure uses an unsupported feature schema")

            connection.execute(
                text("""UPDATE user_activity_exposures
                        SET vote=:vote, voted_at=:voted_at
                        WHERE room_id=:room_id AND round_id=:round_id
                          AND user_id=:user_id AND activity_id=:activity_id"""),
                {
                    "vote": request.vote,
                    "voted_at": datetime.now(timezone.utc),
                    "room_id": request.room_id,
                    "round_id": request.round_id,
                    "user_id": request.user_id,
                    "activity_id": request.activity_id,
                },
            )

            rows = connection.execute(
                text("""SELECT e.room_id, e.round_id, e.rank_position,
                                   e.feature_snapshot, e.vote
                        FROM user_activity_exposures AS e
                        JOIN recommendation_decks AS d
                          ON d.room_id=e.room_id AND d.round_id=e.round_id
                        WHERE e.user_id=:user_id
                          AND e.feature_schema_version=:schema
                          AND e.vote IS NOT NULL
                        ORDER BY d.created_at, d.room_id, d.round_id,
                                 e.rank_position, e.exposed_at, e.exposure_id"""),
                {"user_id": request.user_id, "schema": FEATURE_SCHEMA_VERSION},
            ).mappings().all()
            labeled_count = len(rows)
            coefficients = np.zeros(FEATURE_DIMENSION, dtype=np.float64)
            intercept = 0.0
            current_deck: tuple[str, str] | None = None
            deck_features: list[list[float]] = []
            deck_votes: list[int] = []
            for row in rows:
                deck_key = (row["room_id"], row["round_id"])
                if current_deck is not None and deck_key != current_deck:
                    coefficients, intercept = update_individual_embedding(
                        coefficients, intercept,
                        np.asarray(deck_features, dtype=np.float64),
                        np.asarray(deck_votes, dtype=np.int64),
                    )
                    deck_features, deck_votes = [], []
                current_deck = deck_key
                deck_features.append(row["feature_snapshot"])
                deck_votes.append(int(row["vote"]))
            if deck_features:
                coefficients, intercept = update_individual_embedding(
                    coefficients, intercept,
                    np.asarray(deck_features, dtype=np.float64),
                    np.asarray(deck_votes, dtype=np.int64),
                )

            model_status = "trained" if labeled_count else "cold_start"
            # The applied v1 migration requires this legacy batch-fit column.
            # The online SGD update uses fixed experiment L2 decay (0.01).
            connection.execute(
                text("""INSERT INTO user_preference_models
                            (user_id, feature_schema_version, model_version, model_status,
                             regularization_c, coefficients, intercept,
                             labeled_vote_count, updated_at)
                        VALUES (:user_id, :schema, :model, :status, 3.0,
                                CAST(:coefficients AS DOUBLE PRECISION[]),
                                :intercept, :vote_count, :updated_at)
                        ON CONFLICT (user_id, feature_schema_version) DO UPDATE SET
                            model_version=EXCLUDED.model_version,
                            model_status=EXCLUDED.model_status,
                            coefficients=EXCLUDED.coefficients,
                            intercept=EXCLUDED.intercept,
                            labeled_vote_count=EXCLUDED.labeled_vote_count,
                            updated_at=EXCLUDED.updated_at"""),
                {
                    "user_id": request.user_id,
                    "schema": FEATURE_SCHEMA_VERSION,
                    "model": "experiment_person_embedding_online_sgd_v1",
                    "status": model_status,
                    "coefficients": coefficients.tolist(),
                    "intercept": intercept,
                    "vote_count": labeled_count,
                    "updated_at": datetime.now(timezone.utc),
                },
            )

            return FeedbackResponse(
                status="recorded",
                user_model_status=model_status,
                labeled_vote_count=labeled_count,
            )
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Feedback storage is unavailable; verify the model migration is applied",
        ) from exc
