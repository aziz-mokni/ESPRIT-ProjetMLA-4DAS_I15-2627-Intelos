"""
run_pipeline.py — Pipeline entry point
=======================================
Consumes 00_complete_pipeline_XAI.ipynb via Papermill.
All results are automatically logged to MLflow.

Usage examples:
    python run_pipeline.py                              # default: D9_Diabetes, all models
    python run_pipeline.py --dataset D1_Heart           # different dataset
    python run_pipeline.py --model Random_Forest        # single model
    python run_pipeline.py --dataset D9_Diabetes --folds 10 --no-smote
    python run_pipeline.py --all-datasets               # run all 5 datasets sequentially
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent
NB_INPUT  = ROOT / "notebooks" / "00_complete_pipeline_XAI.ipynb"
NB_OUTPUT = ROOT / "results" / "executed_notebooks"
NB_OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "D1_Heart", "D2_HeartCleveland", "D3_HeartDisease", "D4_HeartFailure",
    "D5_LiverDisorders", "D6_ILPD", "D7_LiverCancer",
    "D8_EarlyDiabetes", "D9_DiabetesPima", "D10_Diabetes2019", "D11_DiabeticRetinopathy",
    "D12_CKD_Kaggle", "D13_CKD_Disease", "D14_KidneyStone",
    "D15_HAM10000", "D16_Dermatology",
]

# ── CLI arguments ─────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Ensemble Disease Prediction Pipeline")
    p.add_argument("--dataset",      default="D9_DiabetesPima", choices=DATASETS,
                   help="Dataset to run (default: D9_Diabetes)")
    p.add_argument("--model",        default="all",
                   help="Model name or 'all' (default: all)")
    p.add_argument("--folds",        type=int, default=5,
                   help="Number of CV folds (default: 5)")
    p.add_argument("--no-smote",     action="store_true",
                   help="Disable SMOTE balancing")
    p.add_argument("--no-xai",       action="store_true",
                   help="Skip XAI explanations (faster run)")
    p.add_argument("--experiment",   default="ensemble_disease",
                   help="MLflow experiment name")
    p.add_argument("--all-datasets", action="store_true",
                   help="Run pipeline on all 5 datasets sequentially")
    return p.parse_args()


# ── Single run ────────────────────────────────────────────────────────────────
def run_once(dataset, model, folds, smote, xai, experiment):
    try:
        import papermill as pm
    except ImportError:
        print("ERROR: papermill not installed. Run: pip install papermill")
        sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = NB_OUTPUT / f"run_{dataset}_{model}_{timestamp}.ipynb"

    data_path = str(ROOT / "data" / "raw") + "/"

    parameters = {
        "DATASET_NAME":       dataset,
        "MODEL_FILTER":       model,
        "N_FOLDS":            folds,
        "USE_SMOTE":          smote,
        "MLFLOW_EXPERIMENT":  experiment,
        "RUN_XAI":            xai,
        "DATA_PATH":          data_path,
    }

    print("=" * 60)
    print(f"  Pipeline run: {dataset} | model={model}")
    print(f"  Folds={folds} | SMOTE={smote} | XAI={xai}")
    print(f"  MLflow experiment: {experiment}")
    print(f"  Output notebook: {out_path.name}")
    print("=" * 60)

    pm.execute_notebook(
        input_path=str(NB_INPUT),
        output_path=str(out_path),
        parameters=parameters,
        kernel_name="python3",
        progress_bar=True,
    )

    print(f"\nRun complete. Executed notebook saved to:\n  {out_path}")
    print(f"\nView results:\n  mlflow ui\n  then open http://localhost:5000")
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    smote = not args.no_smote
    xai   = not args.no_xai

    if args.all_datasets:
        print(f"Running pipeline on ALL {len(DATASETS)} datasets...\n")
        for ds in DATASETS:
            try:
                run_once(ds, args.model, args.folds, smote, xai, args.experiment)
            except Exception as e:
                print(f"  ERROR on {ds}: {e}")
        print("\nAll datasets complete.")
    else:
        run_once(args.dataset, args.model, args.folds, smote, xai, args.experiment)


if __name__ == "__main__":
    main()
