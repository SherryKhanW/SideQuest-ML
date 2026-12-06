#!/usr/bin/env python3
"""Step 1 (v2): reuse v1's held-out split unchanged and write the v2 feature spec.

  - output/split.csv is a byte-for-byte copy of v1's (36,352 train / 9,088 test), so v1 and v2 are judged on the
    same held-out places.
  - feature_spec_v2.json = v1's spec (category list, vibe list, imputation means from training rows) plus the two
    things the new features need, both computed on TRAINING rows only: the mean rating (prior for quality) and
    each borough's centre (the room's area, and a fallback for missing coordinates).
"""
from __future__ import annotations

import json
import shutil

from features_v2 import OUTPUT, SPEC_PATH, V1_SPEC, V1_SPLIT, feature_names, load_places, load_split
from features_v2 import LAT0, LNG0, LOC_SCALE_KM


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    shutil.copyfile(V1_SPLIT, OUTPUT / "split.csv")
    split = load_split()
    df = load_places(fit_only=True)
    train = df[df["master_id"].map(split).eq("train")]

    spec = json.loads(V1_SPEC.read_text())
    spec.update({
        "model_family": "outings_v2",
        "split": {**spec["split"], "source": "copied unchanged from models/places_kmeans_v1/output/split.csv"},
        "feature_names": feature_names(),
        "rating_prior_mean": float(train["rating"].mean()),
        "borough_centres": {b: [float(g["lat"].mean()), float(g["lng"].mean())] for b, g in train.groupby("borough")},
        "location": {"origin": [LAT0, LNG0], "scale_km": LOC_SCALE_KM,
                     "note": "km east/north of the south-west corner of NYC, divided by scale_km"},
    })
    SPEC_PATH.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"split copied from v1: train {int((split == 'train').sum()):,}  test {int((split == 'test').sum()):,}")
    print(f"rating prior {spec['rating_prior_mean']:.3f}; borough centres "
          + ", ".join(f"{b} ({c[0]:.3f}, {c[1]:.3f})" for b, c in spec["borough_centres"].items()))
    print(f"wrote {SPEC_PATH.name}, split.csv")


if __name__ == "__main__":
    main()
