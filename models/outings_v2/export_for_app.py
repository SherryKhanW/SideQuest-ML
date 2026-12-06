#!/usr/bin/env python3
"""Copy the fitted v2 model (output only, no fitting code) into the app repo's model/ folder.

    python export_for_app.py                 # app repo cloned next to this one (../SideQuest)
    python export_for_app.py /path/to/SideQuest

Copies model_v2.json (centroids, weights, cluster names) and feature_spec_v2.json (feature order, imputation means,
rating prior, borough centres). The decision logic (outings.py) goes into the app's engine/ when the app is wired
to v2 (Part B).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["model_v2.json", "feature_spec_v2.json"]


def main() -> None:
    app = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else HERE.parents[2] / "SideQuest"
    if not (app / "app.py").exists():
        raise SystemExit(f"{app} doesn't look like the SideQuest app repo (no app.py)")
    (app / "model").mkdir(exist_ok=True)
    for f in FILES:
        shutil.copyfile(HERE / "output" / f, app / "model" / f)
        print(f"copied {f} -> {app / 'model' / f}")


if __name__ == "__main__":
    main()
