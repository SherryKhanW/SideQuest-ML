"""v2 feature space: v1's 21 features plus quality and location.

One vector per place:
  - v1 block (21):  category one-hot x w_cat, price / 4, 8 vibe flags (missing -> training mean per category)
  - quality  (1):   Bayesian-smoothed Google rating in [0, 1]                      x w_q
  - location (2):   east-west and north-south km from the NYC south-west corner / 50 km   x w_loc

Location is what lets v2 join different people's picks into one outing: places close in this space are close on
the map, so one person's restaurant and another's park come from neighbouring clusters. v1 left it out on purpose
(clusters described only the kind of outing).

v1's code is reused, not copied: this module puts models/places_kmeans_v1 on the import path.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "places_kmeans_v1"
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

from features import (BOROUGHS, CATEGORIES, MAX_PRICE, VIBES, load_places, query_vector,  # noqa: E402
                      transform)
from recommend import quality  # noqa: E402

REPO = HERE.parents[1]
OUTPUT = Path(os.environ.get("SIDEQUEST_V2_DIR", HERE / "output"))
SPEC_PATH = OUTPUT / "feature_spec_v2.json"
MODEL_PATH = OUTPUT / "model_v2.json"
V1_SPLIT = V1 / "output" / "split.csv"
V1_SPEC = V1 / "output" / "feature_spec.json"
EVENTS_PATH = Path(os.environ.get("SIDEQUEST_EVENTS", REPO / "data" / "events_v1.parquet"))

# fixed geography, not fitted: NYC's south-west corner and km per degree at 40.7 N
LAT0, LNG0 = 40.49, -74.27
KM_PER_LAT, KM_PER_LNG = 111.0, 84.3
LOC_SCALE_KM = 50.0
N_V1 = len(CATEGORIES) + 1 + len(VIBES)          # 21
QUAL_DIM, LOC_DIMS = N_V1, [N_V1 + 1, N_V1 + 2]  # 21, [22, 23]


def feature_names() -> list[str]:
    return [f"cat:{c}" for c in CATEGORIES] + ["price"] + [f"vibe:{v}" for v in VIBES] + ["quality", "loc:x", "loc:y"]


def xy_km(lat, lng) -> np.ndarray:
    """(n, 2) km east and north of the south-west corner."""
    lat, lng = np.asarray(lat, dtype=float), np.asarray(lng, dtype=float)
    return np.stack([(lng - LNG0) * KM_PER_LNG, (lat - LAT0) * KM_PER_LAT], axis=-1)


def load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text())


def transform_v2(df: pd.DataFrame, spec: dict, w_cat: float, w_q: float, w_loc: float) -> np.ndarray:
    """Places -> weighted feature matrix (n x 24). Missing coordinates fall back to the borough centre."""
    v1 = transform(df, spec, w_cat)
    q = quality(df, spec["rating_prior_mean"])[:, None]
    lat = df["lat"].astype(float).fillna(df["borough"].map({b: c[0] for b, c in spec["borough_centres"].items()}))
    lng = df["lng"].astype(float).fillna(df["borough"].map({b: c[1] for b, c in spec["borough_centres"].items()}))
    loc = xy_km(lat, lng) / LOC_SCALE_KM
    return np.hstack([v1, q * w_q, loc * w_loc])


def query_v2(categories: list[str], max_price: int, spec: dict, w_cat: float, w_q: float, w_loc: float,
             vibes: dict | None = None, area: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A member's wish -> (query vector, mask of the dims they expressed).

    Quality is always expressed (everyone wants the best place) and asks for 1.0. Location is expressed only when the
    room gives an area (lat, lng): the centre of the room's borough(s), or a starting point later.
    """
    q1 = query_vector(categories, max_price, spec, w_cat, vibes)
    loc = (xy_km(*area) / LOC_SCALE_KM) * w_loc if area is not None else np.zeros(2)
    q = np.hstack([q1, [1.0 * w_q], loc])
    mask = np.array([True] * len(CATEGORIES) + [True] + [f in (vibes or {}) for f in VIBES] + [True]
                    + [area is not None] * 2)
    return q, mask


def room_area(boroughs: list[str], spec: dict) -> tuple[float, float]:
    """Centre of the room's boroughs (mean of their place centres)."""
    c = np.array([spec["borough_centres"][b] for b in boroughs])
    return float(c[:, 0].mean()), float(c[:, 1].mean())


def load_split() -> pd.Series:
    """v1's train/test split, unchanged: master_id -> 'train' / 'test'."""
    return pd.read_csv(V1_SPLIT).set_index("master_id")["split"]


def load_events() -> pd.DataFrame:
    """Dated NYC events (Ticketmaster, SeatGeek, NYC Parks): only those with coordinates and a known category."""
    e = pd.read_parquet(EVENTS_PATH)
    return e[e["activity_category"].isin(CATEGORIES) & e["lat"].notna()].reset_index(drop=True)


__all__ = ["BOROUGHS", "CATEGORIES", "MAX_PRICE", "VIBES", "load_places", "load_spec", "transform_v2", "query_v2",
           "room_area", "load_split", "load_events", "feature_names", "xy_km"]
