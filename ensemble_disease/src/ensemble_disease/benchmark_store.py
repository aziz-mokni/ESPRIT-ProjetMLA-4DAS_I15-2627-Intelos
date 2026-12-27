"""Persistent storage and freshness checks for model benchmark results."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import pandas as pd

ARTIFACT_PATH = Path(__file__).with_name("benchmark_results.json")
SCHEMA_VERSION = 1
_BENCHMARK_SOURCE_FILES = (
    "data.py",
    "eda.py",
    "inference.py",
    "models.py",
    "protocol.py",
)
_DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "catboost", "xgboost", "lightgbm")


class BenchmarkArtifactError(RuntimeError):
    """Raised when persisted benchmark data is missing, invalid, or stale."""


def fingerprint(
    category: str,
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    model_names: list[str],
    cv_folds: int,
    n_jobs: int,
) -> str:
    digest = hashlib.sha256()
    metadata = {
        "category": category,
        "dataset": dataset_name,
        "columns": [(str(name), str(dtype)) for name, dtype in zip(X.columns, X.dtypes)],
        "target_dtype": str(y.dtype),
        "models": model_names,
        "cv_folds": cv_folds,
        "n_repeats": 1,
        "seed": 42,
        "n_jobs": n_jobs,
        "protocol": "clean",
        "dependencies": {
            name: importlib.metadata.version(name) for name in _DEPENDENCIES
        },
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).values.tobytes())

    package_dir = Path(__file__).parent
    for name in _BENCHMARK_SOURCE_FILES:
        digest.update((package_dir / name).read_bytes())
    return digest.hexdigest()


def load(category: str, expected_fingerprint: str, model_names: list[str]) -> list[dict[str, Any]]:
    try:
        with ARTIFACT_PATH.open(encoding="utf-8") as artifact_file:
            artifact = json.load(artifact_file)
    except FileNotFoundError as exc:
        raise BenchmarkArtifactError(
            "Precomputed model benchmarks are missing. Run "
            "'python -m ensemble_disease.precompute_benchmarks' to generate them."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkArtifactError(
            "Precomputed model benchmarks could not be read. Regenerate the benchmark artifact."
        ) from exc

    if (
        not isinstance(artifact, dict)
        or artifact.get("schema_version") != SCHEMA_VERSION
        or not isinstance(artifact.get("benchmarks"), dict)
    ):
        raise BenchmarkArtifactError("The benchmark artifact has an unsupported format.")

    entry = artifact["benchmarks"].get(category)
    if not isinstance(entry, dict) or entry.get("fingerprint") != expected_fingerprint:
        raise BenchmarkArtifactError(
            f"The precomputed benchmark for '{category}' is missing or stale. "
            "Regenerate the benchmark artifact before starting the API."
        )

    models = entry.get("models")
    if (
        not isinstance(models, list)
        or len(models) != len(model_names)
        or any(not isinstance(item, dict) for item in models)
    ):
        raise BenchmarkArtifactError(
            f"The precomputed benchmark for '{category}' does not contain all configured models."
        )
    names = [item.get("model") for item in models]
    if set(names) != set(model_names) or len(set(names)) != len(names):
        raise BenchmarkArtifactError(
            f"The precomputed benchmark for '{category}' does not contain all configured models."
        )
    return [dict(item) for item in models]


def write(benchmarks: dict[str, dict[str, Any]]) -> None:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = ARTIFACT_PATH.with_suffix(".json.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as artifact_file:
            json.dump(
                {"schema_version": SCHEMA_VERSION, "benchmarks": benchmarks},
                artifact_file,
                indent=2,
                sort_keys=True,
            )
            artifact_file.write("\n")
        temporary_path.replace(ARTIFACT_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
