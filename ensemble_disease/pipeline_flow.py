"""
pipeline_flow.py — Prefect flow for the Ensemble Disease Prediction pipeline.

Architecture
------------
  load_data_task
       │
       ▼
  imputation_task  (EnsembleImputer: KNN + ANN + RF + GB consensus)
       │
       ▼
  train_evaluate_task  (CV repeated-stratified, protocol="clean")
       │
       ▼
  log_mlflow_task  (metrics + params → MLflow)

Usage (local, without Docker)
------------------------------
  python pipeline_flow.py                        # D9, all models
  python pipeline_flow.py --dataset D12_ckd      # single dataset
  python pipeline_flow.py --all                  # all 16 datasets

Usage (via Prefect UI)
-----------------------
  prefect server start                           # start UI at :4200
  python pipeline_flow.py --deploy               # register deployment
  prefect worker start --pool default-agent-pool # start worker
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ── make sure src/ is on PYTHONPATH ──────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact

# ---------------------------------------------------------------------------
# DATASETS list (mirrors run_pipeline.py)
# ---------------------------------------------------------------------------
DATASETS = [
    "D2_heart_cleveland", "D5_liver_disorders", "D6_ilpd",
    "D8_early_diabetes",  "D11_debrecen",       "D12_ckd",
    "D16_dermatology",    "D4_heart_failure",   "D10_diabetes_2019",
    "D1_heart_comprehensive", "D3_heart_disease",
    "D9_diabetes_pima",   "D13_ckd_kaggle",     "D14_kidney_stone",
    "D15_ham10000",       "D7_covid_liver_cancer",
]


# ===========================================================================
# TASKS
# ===========================================================================

@task(name="load-dataset", retries=2, retry_delay_seconds=10,
      description="Load a dataset from REGISTRY and return (X, y).")
def load_data_task(dataset_name: str):
    logger = get_run_logger()
    logger.info(f"Loading dataset: {dataset_name}")
    from ensemble_disease.data import load_dataset
    X, y = load_dataset(dataset_name)
    logger.info(f"  → {len(X)} rows × {X.shape[1]} features | "
                f"positive rate={y.mean():.1%}")
    return X, y


@task(name="ensemble-impute",
      description="Apply EnsembleImputer (KNN+ANN+RF+GB consensus) to handle "
                  "missing values and IQR outliers.")
def imputation_task(X_y: tuple, seed: int = 42):
    import pandas as pd
    logger = get_run_logger()
    X, y = X_y

    from ensemble_disease.imputer import EnsembleImputer
    imp = EnsembleImputer(seed=seed, verbose=False)
    imp.fit(X)
    X_imp = imp.transform(X)

    # Build imputation summary
    total_treated = sum(s["n_treated"]   for s in imp.report_.values())
    total_cons    = sum(s["n_consensus"] for s in imp.report_.values())
    total_fall    = sum(s["n_fallback"]  for s in imp.report_.values())

    logger.info(
        f"EnsembleImputer: {total_treated} values treated | "
        f"consensus={total_cons} | fallback={total_fall}"
    )

    if imp.report_:
        rows = "\n".join(
            f"| {c} | {s['n_treated']} | {s['n_consensus']} | {s['n_fallback']} | {s['method']} |"
            for c, s in imp.report_.items()
        )
        create_markdown_artifact(
            key="imputation-report",
            markdown=(
                "## EnsembleImputer Report\n\n"
                "| Colonne | Traités | Consensus | Fallback | Méthode |\n"
                "|---------|---------|-----------|----------|---------|\n"
                + rows
            ),
            description="Per-column imputation statistics",
        )

    return X_imp, y


@task(name="train-evaluate",
      timeout_seconds=7200,
      description="Train and evaluate models using RepeatedStratifiedKFold (protocol=clean).")
def train_evaluate_task(
    X_y_imp: tuple,
    model_filter: str = "all",
    n_folds: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
):
    logger = get_run_logger()
    X_imp, y = X_y_imp

    from ensemble_disease.models import get_models
    from ensemble_disease.protocol import evaluate
    from ensemble_disease.eda import make_preprocessor

    all_models = get_models(seed=seed)
    if model_filter != "all":
        if model_filter not in all_models:
            raise ValueError(f"Model '{model_filter}' not in registry. "
                             f"Available: {list(all_models)}")
        all_models = {model_filter: all_models[model_filter]}

    results = {}
    for name, estimator in all_models.items():
        logger.info(f"  Evaluating {name} …")
        df = evaluate(
            estimator, X_imp, y,
            protocol="clean",
            n_splits=n_folds,
            n_repeats=n_repeats,
            seed=seed,
            n_jobs=-1,
        )
        mean_f1  = round(df["f1"].mean(), 4)
        mean_acc = round(df["accuracy"].mean(), 4)
        logger.info(f"    {name}: F1={mean_f1:.3f}  acc={mean_acc:.3f}")
        results[name] = df

    return results


@task(name="log-mlflow",
      description="Log metrics and parameters to MLflow for each model run.")
def log_mlflow_task(
    results: dict,
    dataset_name: str,
    model_filter: str,
    n_folds: int,
    n_repeats: int,
    experiment: str,
):
    logger = get_run_logger()
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    logged = []
    for model_name, df in results.items():
        with mlflow.start_run(run_name=f"{model_name}__{dataset_name}"):
            mlflow.log_params({
                "dataset":    dataset_name,
                "model":      model_name,
                "n_folds":    n_folds,
                "n_repeats":  n_repeats,
                "protocol":   "clean",
                "imputer":    "EnsembleImputer(KNN+ANN+RF+GB)",
            })
            metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]
            for m in metrics:
                if m in df.columns:
                    mlflow.log_metric(m,     round(float(df[m].mean()), 4))
                    mlflow.log_metric(f"{m}_std", round(float(df[m].std()),  4))
            logged.append(
                f"| {model_name} | {df['f1'].mean():.3f} | {df['accuracy'].mean():.3f} |"
            )
            logger.info(f"  MLflow logged: {model_name} → {experiment}")

    # Markdown artifact with results summary
    create_markdown_artifact(
        key="results-summary",
        markdown=(
            f"## Results — {dataset_name}\n\n"
            "| Model | F1 | Accuracy |\n"
            "|-------|----|----------|\n"
            + "\n".join(logged)
        ),
        description="CV mean metrics per model",
    )
    return {m: df[["f1", "accuracy", "roc_auc"]].mean().to_dict() for m, df in results.items()}


# ===========================================================================
# FLOWS
# ===========================================================================

@flow(
    name="disease-prediction-pipeline",
    description="End-to-end ML pipeline: load → impute (EnsembleImputer) → train → MLflow.",
    log_prints=True,
)
def disease_pipeline(
    dataset_name:  str  = "D9_diabetes_pima",
    model_filter:  str  = "all",
    n_folds:       int  = 5,
    n_repeats:     int  = 3,
    seed:          int  = 42,
    experiment:    str  = "ensemble_disease",
) -> dict:
    """
    Single-dataset pipeline. All parameters are injectable from Prefect UI / CLI.

    Parameters
    ----------
    dataset_name  : key in REGISTRY (e.g. 'D9_diabetes_pima')
    model_filter  : model name or 'all'
    n_folds       : CV folds (default 5)
    n_repeats     : CV repeats (default 3)
    seed          : random seed (default 42)
    experiment    : MLflow experiment name
    """
    logger = get_run_logger()
    logger.info(f"=== disease_pipeline | dataset={dataset_name} | model={model_filter} ===")

    # Task 1 — Load
    X_y = load_data_task(dataset_name)

    # Task 2 — Impute (EnsembleImputer: KNN + ANN + RF + GB)
    X_y_imp = imputation_task(X_y, seed=seed)

    # Task 3 — Train + CV evaluate
    results = train_evaluate_task(
        X_y_imp,
        model_filter=model_filter,
        n_folds=n_folds,
        n_repeats=n_repeats,
        seed=seed,
    )

    # Task 4 — Log to MLflow
    summary = log_mlflow_task(
        results,
        dataset_name=dataset_name,
        model_filter=model_filter,
        n_folds=n_folds,
        n_repeats=n_repeats,
        experiment=experiment,
    )

    logger.info(f"=== Pipeline complete for {dataset_name} ===")
    return summary


@flow(
    name="disease-pipeline-all-datasets",
    description="Run disease_pipeline sequentially on all 16 datasets.",
    log_prints=True,
)
def disease_pipeline_all(
    model_filter: str = "all",
    n_folds:      int = 5,
    n_repeats:    int = 3,
    seed:         int = 42,
    experiment:   str = "ensemble_disease",
    skip_missing: bool = True,
) -> dict:
    """
    Runs the full pipeline on all datasets one by one.
    Failed datasets are logged and skipped (skip_missing=True).
    """
    logger = get_run_logger()
    logger.info(f"Running all {len(DATASETS)} datasets | model={model_filter}")

    all_results = {}
    for ds in DATASETS:
        try:
            summary = disease_pipeline(
                dataset_name=ds,
                model_filter=model_filter,
                n_folds=n_folds,
                n_repeats=n_repeats,
                seed=seed,
                experiment=experiment,
            )
            all_results[ds] = summary
        except Exception as e:
            logger.warning(f"[SKIPPED] {ds}: {type(e).__name__}: {e}")
            if not skip_missing:
                raise

    logger.info(f"Completed {len(all_results)}/{len(DATASETS)} datasets.")
    return all_results


# ===========================================================================
# CLI entry point
# ===========================================================================
def _parse():
    p = argparse.ArgumentParser(description="Prefect Ensemble Disease Pipeline")
    p.add_argument("--dataset",   default="D9_diabetes_pima", choices=DATASETS)
    p.add_argument("--model",     default="all")
    p.add_argument("--folds",     type=int, default=5)
    p.add_argument("--repeats",   type=int, default=3)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--experiment",default="ensemble_disease")
    p.add_argument("--all",       action="store_true",
                   help="Run on all 16 datasets sequentially")
    p.add_argument("--deploy",    action="store_true",
                   help="Register deployments with Prefect server instead of running")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()

    if args.deploy:
        # Register flows as deployments (Prefect server must be running)
        disease_pipeline.serve(
            name="single-dataset",
            tags=["ensemble", "disease-prediction"],
        )
    elif args.all:
        disease_pipeline_all(
            model_filter=args.model,
            n_folds=args.folds,
            n_repeats=args.repeats,
            seed=args.seed,
            experiment=args.experiment,
        )
    else:
        disease_pipeline(
            dataset_name=args.dataset,
            model_filter=args.model,
            n_folds=args.folds,
            n_repeats=args.repeats,
            seed=args.seed,
            experiment=args.experiment,
        )
