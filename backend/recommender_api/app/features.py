"""Versioned 21D content representation for the app's real activity catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_SCHEMA_VERSION = "sidequest_personal_content_21_v1"
FEATURE_SPEC_PATH = Path(__file__).with_name("assets") / "feature_spec_v1.json"
SPEC = json.loads(FEATURE_SPEC_PATH.read_text())
CATEGORIES: tuple[str, ...] = tuple(SPEC["categories"])
VIBES: tuple[str, ...] = tuple(SPEC["vibes"])
FEATURE_NAMES: tuple[str, ...] = tuple(SPEC["feature_names"])
FEATURE_DIMENSION = len(FEATURE_NAMES)
MAX_PRICE_LEVEL = 4.0


def _as_nullable_flag(value: Any) -> float:
    if value is True:
        return 1.0
    if value is False:
        return 0.0
    return float("nan")


def _alcohol_flag(row: dict[str, Any]) -> float:
    values = [_as_nullable_flag(row.get(column)) for column in
              ("serves_cocktails", "serves_beer", "serves_wine")]
    if any(value == 1.0 for value in values):
        return 1.0
    if any(value == 0.0 for value in values):
        return 0.0
    return float("nan")


def encode_activity(row: dict[str, Any]) -> np.ndarray | None:
    """Encode one app-catalog activity; return None if it lacks required fields.

    Category order and missing-vibe means are pinned to the checked-in v1
    feature spec. Category one-hots, normalized price, and imputed vibe features
    are all in [0, 1]. Borough, rating, opening hours, and wheelchair data are
    hard-filter/card fields and are deliberately excluded from this vector.
    """
    category = row.get("activity_category")
    price = row.get("price_final")
    if category not in CATEGORIES or price is None:
        return None

    vector = np.zeros(FEATURE_DIMENSION, dtype=np.float32)
    vector[CATEGORIES.index(category)] = 1.0
    vector[len(CATEGORIES)] = min(max(float(price), 0.0), MAX_PRICE_LEVEL) / MAX_PRICE_LEVEL

    raw_vibes = {
        "kids": _as_nullable_flag(row.get("good_for_children")),
        "groups": _as_nullable_flag(row.get("good_for_groups")),
        "outdoor": _as_nullable_flag(row.get("outdoor_seating")),
        "live_music": _as_nullable_flag(row.get("live_music")),
        "dogs": _as_nullable_flag(row.get("allows_dogs")),
        "alcohol": _alcohol_flag(row),
        "reservable": _as_nullable_flag(row.get("reservable")),
        "open_late": _as_nullable_flag(row.get("open_late")),
    }
    if category == "Parks & Outdoors":
        raw_vibes["outdoor"] = 1.0

    offset = len(CATEGORIES) + 1
    means = SPEC["imputation"]["by_category"][category]
    for index, vibe in enumerate(VIBES):
        value = raw_vibes[vibe]
        vector[offset + index] = means[vibe] if np.isnan(value) else value
    return vector


def encode_catalog(rows: tuple[dict[str, Any], ...]) -> tuple[tuple[dict[str, Any], ...], np.ndarray]:
    """Keep modelable catalog rows and produce the matching dense feature matrix."""
    kept_rows: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        vector = encode_activity(row)
        if vector is not None:
            kept_rows.append(row)
            vectors.append(vector)
    if not vectors:
        raise ValueError("No catalog activities match the versioned feature schema.")
    return tuple(kept_rows), np.vstack(vectors)
