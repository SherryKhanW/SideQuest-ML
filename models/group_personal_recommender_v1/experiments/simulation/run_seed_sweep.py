"""Re-run the fixed selected policy over several independent simulator seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_synthetic_benchmark import run_pipeline


ROOT = Path(__file__).resolve().parent


def mean_metric(rows, policy: str, field: str) -> float:
    return float(np.mean([row["metrics"][policy][field] for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=320)
    parser.add_argument("--groups", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261210, 20261211, 20261212, 20261213])
    args = parser.parse_args()

    results = [run_pipeline(seed, args.users, args.groups) for seed in args.seeds]
    summary = {
        "seed_count": len(results),
        "groups_per_seed": args.groups,
        "mean_random_agreement": mean_metric(results, "random", "agreement_rate"),
        "mean_learned_agreement": mean_metric(results, "learned", "agreement_rate"),
        "mean_agreement_lift": float(np.mean([
            row["metrics"]["learned"]["agreement_rate"] - row["metrics"]["random"]["agreement_rate"]
            for row in results
        ])),
        "mean_rounds_saved": float(np.mean([
            row["metrics"]["random"]["average_rounds"] - row["metrics"]["learned"]["average_rounds"]
            for row in results
        ])),
        "mean_activities_saved": float(np.mean([
            row["metrics"]["random"]["activities_presented"] - row["metrics"]["learned"]["activities_presented"]
            for row in results
        ])),
        "mean_heldout_auc": float(np.mean([row["simulated_training"]["heldout_auc"] for row in results])),
    }
    output = ROOT / "results" / "seed_sweep_reproduced.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "seed_results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
