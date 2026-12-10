"""Load the exact experiment activity vectors used by the simulation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_SCHEMA_VERSION = "sq_exp_personal_13cat_pca8_v1"
FEATURE_DIMENSION = 21
FEATURE_ASSET_PATH = (
    Path(__file__).with_name("assets") / "experiment_activity_vectors_v1.npz"
)


@lru_cache(maxsize=1)
def _activity_vectors() -> tuple[dict[str, int], np.ndarray]:
    """Return the committed real-catalog vectors and stable-ID index."""
    if not FEATURE_ASSET_PATH.is_file():
        raise RuntimeError(
            "The experiment activity-vector asset is missing; rebuild it with "
            "scripts/export_experiment_activity_vectors.py."
        )
    with np.load(FEATURE_ASSET_PATH) as asset:
        activity_ids = asset["activity_ids"].astype(str)
        vectors = np.asarray(asset["vectors"], dtype=np.float64)
    if vectors.shape != (len(activity_ids), FEATURE_DIMENSION):
        raise ValueError("Experiment activity-vector asset has an invalid shape.")
    if len(set(activity_ids.tolist())) != len(activity_ids):
        raise ValueError("Experiment activity-vector asset has duplicate IDs.")
    if not np.isfinite(vectors).all():
        raise ValueError("Experiment activity-vector asset contains nonfinite values.")
    return {activity_id: index for index, activity_id in enumerate(activity_ids)}, vectors


def encode_activity(row: dict[str, Any]) -> np.ndarray:
    """Look up one app catalog activity's precomputed experiment vector."""
    by_id, vectors = _activity_vectors()
    activity_id = str(row.get("master_id") or "")
    index = by_id.get(activity_id)
    if index is None:
        raise ValueError(
            f"Activity {activity_id!r} has no vector in feature schema "
            f"{FEATURE_SCHEMA_VERSION}; rebuild the checked-in vector asset."
        )
    return vectors[index]


def encode_catalog(
    rows: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], np.ndarray]:
    """Align all catalog rows to the 13-category/8-PCA experiment vectors.

    The source cache was standardized over all 47,077 experiment items and
    L2-normalized exactly as in the benchmark. The live app table contains all
    46,195 place IDs from that cache; the cache's 882 events are not in the app
    table and are therefore not served.
    """
    by_id, vectors = _activity_vectors()
    ids = [str(row.get("master_id") or "") for row in rows]
    missing = [activity_id for activity_id in ids if activity_id not in by_id]
    if missing:
        raise ValueError(
            f"{len(missing)} live catalog IDs are missing experiment vectors; "
            "refresh the versioned asset before deployment."
        )
    if len(set(ids)) != len(ids):
        raise ValueError("Catalog contains duplicate master_id values.")
    matrix = np.stack([vectors[by_id[activity_id]] for activity_id in ids])
    if matrix.shape != (len(rows), FEATURE_DIMENSION):
        raise ValueError("Encoded activity features do not match the 21D schema.")
    return rows, matrix
