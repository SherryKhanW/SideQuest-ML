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

from app.catalog import CatalogSnapshot, load_catalog
from app.features import FEATURE_DIMENSION, FEATURE_SCHEMA_VERSION
from app.ranking import (
    COLD_START_RANKER_VERSION,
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

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.group_personal_recommender_v1.production.scorer import fit_individual_model

MODEL_MIN_VOTES = max(2, int(os.getenv("MODEL_MIN_VOTES", "20")))
MODEL_LOGISTIC_C = float(os.getenv("MODEL_LOGISTIC_C", "3.0"))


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
            # A neutral vector is explicitly cold-start and is never treated as
            # learned preference until the user's own votes fit a model.
            profile_rows = [
                {
                    "user_id": user_id,
                    "schema": FEATURE_SCHEMA_VERSION,
                    "model": "individual_logistic_content_v1",
                    "status": "cold_start",
                    "regularization_c": MODEL_LOGISTIC_C,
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
            ordered_indices, ranker_version, required_yes_count = score_candidates(
                catalog,
                member_models,
                request.member_ids,
                candidate_ids,
                request.threshold,
                request.deck_size,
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
            mode = "personalized" if ranker_version == RANKER_VERSION else "cold_start"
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
    """Persist an explicit vote and rebuild only that person's model."""
    db = _require_db()
    try:
        with db.begin() as connection:
            exposure = connection.execute(
                text("""UPDATE user_activity_exposures
                        SET vote=:vote, voted_at=:voted_at
                        WHERE room_id=:room_id AND round_id=:round_id
                          AND user_id=:user_id AND activity_id=:activity_id
                        RETURNING feature_schema_version"""),
                {
                    "vote": request.vote,
                    "voted_at": datetime.now(timezone.utc),
                    "room_id": request.room_id,
                    "round_id": request.round_id,
                    "user_id": request.user_id,
                    "activity_id": request.activity_id,
                },
            ).first()
            if exposure is None:
                raise HTTPException(status_code=404, detail="No matching activity exposure")
            feature_schema_version = exposure[0]
            if feature_schema_version != FEATURE_SCHEMA_VERSION:
                raise HTTPException(status_code=409, detail="Exposure uses an unsupported feature schema")

            rows = connection.execute(
                text("""SELECT feature_snapshot, vote FROM user_activity_exposures
                        WHERE user_id=:user_id AND feature_schema_version=:schema AND vote IS NOT NULL
                        ORDER BY exposed_at, exposure_id"""),
                {"user_id": request.user_id, "schema": FEATURE_SCHEMA_VERSION},
            ).all()
            labeled_count = len(rows)
            model_status = "cold_start"

            if labeled_count >= MODEL_MIN_VOTES and len({bool(row.vote) for row in rows}) == 2:
                x = np.asarray([row.feature_snapshot for row in rows], dtype=float)
                y = np.asarray([int(row.vote) for row in rows], dtype=int)
                fitted = fit_individual_model(
                    x,
                    y,
                    regularization_c=MODEL_LOGISTIC_C,
                    minimum_interactions=MODEL_MIN_VOTES,
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                )
                if fitted is not None:
                    connection.execute(
                        text("""INSERT INTO user_preference_models
                                    (user_id, feature_schema_version, model_version, model_status,
                                     regularization_c, coefficients, intercept,
                                     labeled_vote_count, updated_at)
                                VALUES (:user_id, :schema, :model, 'trained', :c,
                                        CAST(:coefficients AS DOUBLE PRECISION[]),
                                        :intercept, :vote_count, :updated_at)
                                ON CONFLICT (user_id, feature_schema_version) DO UPDATE SET
                                    feature_schema_version=EXCLUDED.feature_schema_version,
                                    model_version=EXCLUDED.model_version,
                                    model_status=EXCLUDED.model_status,
                                    regularization_c=EXCLUDED.regularization_c,
                                    coefficients=EXCLUDED.coefficients,
                                    intercept=EXCLUDED.intercept,
                                    labeled_vote_count=EXCLUDED.labeled_vote_count,
                                    updated_at=EXCLUDED.updated_at"""),
                        {
                            "user_id": request.user_id,
                            "schema": FEATURE_SCHEMA_VERSION,
                            "model": "individual_logistic_content_v1",
                            "c": MODEL_LOGISTIC_C,
                            "coefficients": fitted.coefficients.tolist(),
                            "intercept": fitted.intercept,
                            "vote_count": labeled_count,
                            "updated_at": datetime.now(timezone.utc),
                        },
                    )
                    model_status = "personalized"
            else:
                # A one-class/undersized history cannot support a current fit.
                # Keep the user's separate row but reset it to a neutral,
                # explicitly cold-start vector instead of using stale weights.
                connection.execute(
                    text("""INSERT INTO user_preference_models
                                (user_id, feature_schema_version, model_version, model_status,
                                 regularization_c, coefficients, intercept, labeled_vote_count)
                            VALUES (:user_id, :schema, :model, 'cold_start', :c,
                                    CAST(:coefficients AS DOUBLE PRECISION[]), 0.0, :vote_count)
                            ON CONFLICT (user_id, feature_schema_version) DO UPDATE SET
                                model_version=EXCLUDED.model_version,
                                model_status='cold_start',
                                regularization_c=EXCLUDED.regularization_c,
                                coefficients=EXCLUDED.coefficients,
                                intercept=0.0,
                                labeled_vote_count=EXCLUDED.labeled_vote_count,
                                updated_at=now()"""),
                    {
                        "user_id": request.user_id,
                        "schema": FEATURE_SCHEMA_VERSION,
                        "model": "individual_logistic_content_v1",
                        "c": MODEL_LOGISTIC_C,
                        "coefficients": np.zeros(FEATURE_DIMENSION, dtype=float).tolist(),
                        "vote_count": labeled_count,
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
