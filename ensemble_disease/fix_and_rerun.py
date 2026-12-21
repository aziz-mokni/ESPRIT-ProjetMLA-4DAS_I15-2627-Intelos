"""
fix_and_rerun.py
================
1. Re-evalue les datasets avec F1=0 en utilisant src/ensemble_disease (qui marche)
2. Re-logue les vrais resultats dans mlflow.db
3. Exporte results/best_per_dataset.csv mis a jour
"""
import sys, warnings
sys.path.insert(0, 'src')
warnings.filterwarnings('ignore')

import mlflow
import numpy as np
import pandas as pd
import sqlite3

from ensemble_disease.data import load_dataset
from ensemble_disease.protocol import evaluate
from ensemble_disease.models import get_models

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("ensemble_disease")

# Datasets a corriger (F1=0 dans mlflow.db) + leurs noms internes
FIX_DATASETS = {
    # nom_mlflow : nom_loader
    "D8_EarlyDiabetes":  "D8_early_diabetes",
    "D10_Diabetes2019":  "D10_diabetes_2019",
    "D12_CKD_Kaggle":    "D12_ckd",
    # D7 : erreur encoding fichier CSV -> on affiche juste une alerte
    # D15 : multi-classe -> besoin d'un traitement separe
}

SKIP = {
    "D7_LiverCancer": "Erreur encoding UTF-8 dans le fichier CSV source",
    "D15_HAM10000":   "Dataset multi-classe (7 classes) -- F1 binaire non applicable",
}

N_FOLDS   = 5
N_REPEATS = 3
SEED      = 42

all_models = get_models(seed=SEED)
# Modeles rapides uniquement (eviter timeout)
FAST_MODELS = {k: v for k, v in all_models.items()
               if k in ['Random_Forest', 'Extra_Trees', 'AdaBoost', 'CatBoost',
                        'XGBoost', 'LightGBM', 'Classical_Stacking',
                        'Two_Level_Stacking', 'Multi_Level_Stacking',
                        'Classical_Bagging', 'LogitBoost', 'Dagging',
                        'Random_Subspace', 'Classical_Boosting', 'Decision_Tree']}

print("=" * 70)
print("DATASETS SKIPPEES (correction manuelle requise)")
print("=" * 70)
for ds, reason in SKIP.items():
    print(f"  {ds}: {reason}")

print()
print("=" * 70)
print(f"RECALCUL POUR {len(FIX_DATASETS)} DATASETS")
print("=" * 70)

results_summary = []

for mlflow_name, loader_name in FIX_DATASETS.items():
    print(f"\n--- {mlflow_name} ({loader_name}) ---")
    try:
        X, y = load_dataset(loader_name)
        vals, counts = np.unique(y, return_counts=True)
        print(f"  Loaded: n={len(y)}, classes={dict(zip(vals.tolist(), counts.tolist()))}")
    except Exception as e:
        print(f"  ERREUR chargement: {e}")
        continue

    for mname, estimator in FAST_MODELS.items():
        try:
            df_cv = evaluate(
                estimator, X, y,
                protocol="clean",
                n_splits=N_FOLDS,
                n_repeats=N_REPEATS,
                seed=SEED,
                n_jobs=-1,
            )
            f1_mean  = round(float(df_cv["f1"].mean()),       4)
            auc_mean = round(float(df_cv["roc_auc"].mean()),  4)
            rec_mean = round(float(df_cv["recall"].mean()),   4)
            acc_mean = round(float(df_cv["accuracy"].mean()), 4)
            pre_mean = round(float(df_cv["precision"].mean()),4)
            apr_mean = round(float(df_cv["auprc"].mean()),    4)

            # Log to MLflow (new run tagged as "corrected")
            with mlflow.start_run(run_name=f"{mname}__{mlflow_name}__FIXED"):
                mlflow.log_params({
                    "model":    mname,
                    "dataset":  mlflow_name,
                    "cv_folds": N_FOLDS,
                    "smote":    True,
                    "category": (
                        "Bagging"  if mname in ["Classical_Bagging","Decision_Tree",
                                                 "Random_Forest","Extra_Trees",
                                                 "Dagging","Random_Subspace"]
                        else "Boosting" if mname in ["Classical_Boosting","AdaBoost",
                                                      "CatBoost","XGBoost","LightGBM",
                                                      "LogitBoost"]
                        else "Stacking"
                    ),
                    "fix_note": "corrected_y_encoding_bug",
                })
                mlflow.log_metrics({
                    "accuracy":  acc_mean,
                    "precision": pre_mean,
                    "recall":    rec_mean,
                    "f1":        f1_mean,
                    "auc":       auc_mean,
                    "auprc":     apr_mean,
                })
                mlflow.set_tag("fixed", "True")

            print(f"  {mname:25s}  F1={f1_mean:.3f}  AUC={auc_mean:.3f}  "
                  f"Recall={rec_mean:.3f}  logged")
            results_summary.append({
                "dataset": mlflow_name,
                "model":   mname,
                "f1":      f1_mean,
                "auc":     auc_mean,
                "recall":  rec_mean,
                "precision": pre_mean,
                "accuracy": acc_mean,
            })

        except Exception as e:
            print(f"  {mname:25s}  ERROR: {e}")

# Reconstruire best_per_dataset.csv avec tous les runs (corriges + anciens)
print("\n" + "=" * 70)
print("MISE A JOUR best_per_dataset.csv")
print("=" * 70)

conn = sqlite3.connect("mlflow.db")
metrics = pd.read_sql("SELECT run_uuid, key, value FROM latest_metrics", conn)
params  = pd.read_sql(
    "SELECT run_uuid, key, value FROM params WHERE key IN ('model','dataset')", conn
)
conn.close()

m = metrics.pivot(index="run_uuid", columns="key", values="value").reset_index()
p = params.pivot(index="run_uuid",  columns="key", values="value").reset_index()
df_all = p.merge(m, on="run_uuid")

# Meilleur F1 par dataset (en excluant les anciens runs F1=0 si un run corrige existe)
def best_run(grp):
    good = grp[grp["f1"] > 0]
    src  = good if len(good) > 0 else grp
    return src.loc[src["f1"].idxmax()]

best = (
    df_all.groupby("dataset")
          .apply(best_run)
          .reset_index(drop=True)
)[["dataset","model","f1","auc","recall","precision","accuracy"]]
best = best.sort_values("dataset")

best.to_csv("results/best_per_dataset.csv", index=False)
df_all.to_csv("results/all_runs.csv", index=False)

print("\nMeilleur modele par dataset (F1 > 0 prioritaire):")
print(best.to_string(index=False))
print(f"\nFichiers sauvegardes:")
print("  results/best_per_dataset.csv")
print("  results/all_runs.csv")
print("\nNote D7 et D15 : toujours F1=0 (voir raisons ci-dessus)")
