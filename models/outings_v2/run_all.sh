#!/usr/bin/env bash
# Reproduce v2 end to end (about 3 minutes). Needs data/places_v1.parquet, data/events_v1.parquet and v1's output/.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-../../.venv/bin/python}"
"$PY" prepare_v2.py                  # v1's split, unchanged + v2 feature spec
"$PY" fit_v2.py                      # sweep k x location weight, select with v1's rule -> output/model_v2.json
"$PY" outings.py                     # example rooms -> output/outings_demo.md / .json
"$PY" compare_v1_v2.py               # v1 vs v2 vs baselines on the same held-out places and rooms
"$PY" -m pytest -q .                 # limits, coverage, determinism, split
