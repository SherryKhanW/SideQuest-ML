import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]      # backend/recommender_api (the `app` package)
REPO_ROOT = Path(__file__).resolve().parents[3]         # repo root (the shared `models` scorer)
for path in (SERVICE_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
