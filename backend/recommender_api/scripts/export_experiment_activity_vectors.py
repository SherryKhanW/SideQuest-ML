"""Export the exact 13-category/8-PCA vectors used by the simulation.

The source feature cache is the shared ``sq_form_embed`` artifact. This script
repeats the benchmark's feature slice, full-catalog standardization, and
per-activity L2 normalization, then writes the place vectors used by the app's
``places_catalog`` table. Event vectors stay in the experiment cache because
the current app catalog does not contain events.

Usage:
  python export_experiment_activity_vectors.py \
    --cache-dir /path/to/sq_form_embed/output \
    --output ../app/assets/experiment_activity_vectors_v1.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def export_vectors(cache_dir: Path, output: Path) -> dict[str, object]:
    ids = json.loads((cache_dir / "features_cache_ids.json").read_text())
    cache = np.load(cache_dir / "features_cache.npz")
    rich = np.stack([cache[activity_id] for activity_id in ids])

    # Keep exactly the slice and transforms used by
    # experiments/simulation/run_synthetic_benchmark.py.
    raw = np.concatenate([rich[:, :13], rich[:, -8:]], axis=1)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-6] = 1.0
    standardized = (raw - mean) / std
    vectors = standardized / np.maximum(
        np.linalg.norm(standardized, axis=1, keepdims=True), 1e-9
    )

    place_rows = [i for i, activity_id in enumerate(ids) if activity_id.startswith("place:")]
    place_ids = [ids[i].removeprefix("place:") for i in place_rows]
    if len(place_ids) != len(set(place_ids)):
        raise ValueError("Experiment cache contains duplicate normalized place IDs.")
    place_vectors = vectors[place_rows]
    if place_vectors.shape != (len(place_ids), 21):
        raise ValueError(f"Unexpected production vector shape: {place_vectors.shape}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        activity_ids=np.asarray(place_ids),
        vectors=place_vectors.astype(np.float64, copy=False),
        full_catalog_mean=mean,
        full_catalog_std=std,
        full_catalog_count=np.asarray([len(ids)], dtype=np.int64),
        selected_column_indices=np.asarray([*range(13), *range(rich.shape[1] - 8, rich.shape[1])]),
    )
    return {
        "experiment_catalog_count": len(ids),
        "place_vector_count": len(place_ids),
        "excluded_event_count": len(ids) - len(place_ids),
        "rich_feature_width": int(rich.shape[1]),
        "production_vector_shape": list(place_vectors.shape),
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_vectors(args.cache_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
