#!/usr/bin/env python3
"""Copy the fitted model output into the SideQuest app repo, and nothing else.

Writes <app repo>/model/:
  model_v1.json       the fitted K-means: 25 centroids and cluster names
  feature_spec.json   feature order and the per-category means used to fill missing values

No fitting, evaluation or data-prep code is exported. The app keeps its own inference-only engine/ (it applies these
centroids and the decision rules) and reads the place catalog from this repo's data/places_v1.parquet locally, or
from Postgres on Railway.

    python export_for_app.py                 # app repo cloned next to this one (../SideQuest)
    python export_for_app.py /path/to/SideQuest
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from features import OUTPUT, SPEC_PATH

REPO = Path(__file__).resolve().parents[2]
FILES = {"model_v1.json": OUTPUT / "model_v1.json", "feature_spec.json": SPEC_PATH}


def main() -> None:
    app = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else REPO.parent / "SideQuest"
    if not (app / "app.py").exists():
        sys.exit(f"{app} doesn't look like the SideQuest app repo (no app.py). Pass its path as an argument.")
    dest = app / "model"
    dest.mkdir(exist_ok=True)
    for name, src in FILES.items():
        shutil.copy2(src, dest / name)
        print(f"copied {src.relative_to(REPO)} -> {dest / name}")


if __name__ == "__main__":
    main()
