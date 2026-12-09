-- Draft schema for the recommender service.
-- Apply through the team's migration process after agreeing app/backend IDs.
-- This file has NOT been run against Railway.

CREATE TABLE recommendation_decks (
    room_id TEXT NOT NULL,
    round_id TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    response_json JSONB NOT NULL,
    ranker_version TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (room_id, round_id)
);

CREATE TABLE user_activity_exposures (
    exposure_id UUID PRIMARY KEY,
    room_id TEXT NOT NULL,
    round_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    activity_id TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    feature_snapshot DOUBLE PRECISION[] NOT NULL
        CHECK (array_ndims(feature_snapshot) = 1 AND cardinality(feature_snapshot) > 0),
    ranker_version TEXT NOT NULL,
    rank_position SMALLINT NOT NULL CHECK (rank_position > 0),
    exposed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    vote BOOLEAN,
    voted_at TIMESTAMPTZ,
    CONSTRAINT user_activity_exposures_vote_time_check
        CHECK ((vote IS NULL) = (voted_at IS NULL)),
    CONSTRAINT user_activity_exposures_round_member_activity_unique
        UNIQUE (room_id, round_id, user_id, activity_id)
);

CREATE INDEX user_activity_exposures_user_votes_idx
    ON user_activity_exposures (user_id, exposed_at DESC)
    WHERE vote IS NOT NULL;

CREATE INDEX user_activity_exposures_room_round_idx
    ON user_activity_exposures (room_id, round_id);

CREATE TABLE user_preference_models (
    user_id TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_status TEXT NOT NULL DEFAULT 'cold_start'
        CHECK (model_status IN ('cold_start', 'trained')),
    regularization_c DOUBLE PRECISION NOT NULL CHECK (regularization_c > 0),
    coefficients DOUBLE PRECISION[] NOT NULL
        CHECK (array_ndims(coefficients) = 1 AND cardinality(coefficients) > 0),
    intercept DOUBLE PRECISION NOT NULL,
    labeled_vote_count INTEGER NOT NULL DEFAULT 0 CHECK (labeled_vote_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, feature_schema_version)
);

-- Activity IDs intentionally have no foreign key in this first migration:
-- places_catalog currently has no enforced key, and the current catalog loader
-- replaces that table. Add an FK only after both facts have been fixed in a
-- separately reviewed migration.
