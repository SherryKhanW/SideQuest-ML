"""Load the small, read-mostly SideQuest catalog into a process-local cache."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.features import FEATURE_DIMENSION, FEATURE_SCHEMA_VERSION, encode_catalog


# Keep this list explicit so the API does not transfer every long description
# and source-only field on every process start. Extend it only with a reviewed
# feature or card-contract change.
CATALOG_COLUMNS = (
    "master_id",
    "name",
    "activity_category",
    "subcategory",
    "cuisine",
    "borough",
    "lat",
    "lng",
    "address",
    "price_final",
    "rating",
    "rating_count",
    "good_for_children",
    "good_for_groups",
    "outdoor_seating",
    "live_music",
    "allows_dogs",
    "serves_cocktails",
    "serves_beer",
    "serves_wine",
    "reservable",
    "open_late",
    "open_intervals",
    "opening_hours",
    "serves_vegetarian",
    "serves_brunch",
    "serves_breakfast",
    "menu_for_children",
    "good_for_watching_sports",
    "wheelchair_entrance",
    "maps_uri",
)

LOAD_CATALOG_SQL = text(
    "SELECT " + ", ".join(f'"{column}"' for column in CATALOG_COLUMNS) +
    ' FROM public.places_catalog WHERE "master_id" IS NOT NULL'
)


@dataclass(frozen=True, slots=True)
class CatalogSnapshot:
    """Immutable catalog rows and a stable-ID lookup for one process."""

    rows: tuple[dict[str, Any], ...]
    by_id: dict[str, int]
    features: Any
    source_row_count: int
    loaded_at: datetime

    @property
    def size(self) -> int:
        return len(self.rows)


def load_catalog(engine: Engine) -> CatalogSnapshot:
    """Load the existing catalog once; reject null or duplicate activity IDs."""
    with engine.connect() as connection:
        result = connection.execute(LOAD_CATALOG_SQL)
        source_rows = tuple(dict(row) for row in result.mappings())

    seen_ids: set[str] = set()
    for row in source_rows:
        activity_id = row["master_id"]
        if not activity_id:
            raise ValueError("Catalog has an empty master_id.")
        if activity_id in seen_ids:
            raise ValueError("Catalog contains duplicate master_id values.")
        seen_ids.add(activity_id)

    if not source_rows:
        raise ValueError("Catalog is empty.")

    rows, features = encode_catalog(source_rows)
    by_id = {row["master_id"]: index for index, row in enumerate(rows)}
    if features.shape != (len(rows), FEATURE_DIMENSION):
        raise ValueError("Encoded activity features do not match the declared schema dimension.")
    return CatalogSnapshot(rows, by_id, features, len(source_rows), datetime.now(timezone.utc))
