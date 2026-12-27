"""Generate the persisted leaderboard consumed by the web application."""
from __future__ import annotations

import argparse
from typing import Any

from . import inference
from .benchmark_store import fingerprint, write
from .models import get_models


def generate_benchmarks(n_jobs: int = 1) -> dict[str, dict[str, Any]]:
    """Evaluate every application category and persist its full leaderboard."""
    benchmarks = {}
    model_names = list(get_models())

    for category, spec in inference.CATEGORIES.items():
        X, y = inference._dataset(category)
        leaderboard = inference._model_benchmark(category, n_jobs=n_jobs)
        benchmarks[category] = {
            "fingerprint": fingerprint(
                category, spec["dataset"], X, y, model_names,
                inference.CV_FOLDS, n_jobs,
            ),
            "models": list(leaderboard),
        }
        print(f"Generated {category}: {len(leaderboard)} models")

    write(benchmarks)
    print(f"Saved precomputed rankings to {inference.__package__}/benchmark_results.json")
    return benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel CV jobs (default: 1)")
    args = parser.parse_args()
    if args.n_jobs == 0:
        parser.error("--n-jobs cannot be zero")
    generate_benchmarks(args.n_jobs)


if __name__ == "__main__":
    main()
