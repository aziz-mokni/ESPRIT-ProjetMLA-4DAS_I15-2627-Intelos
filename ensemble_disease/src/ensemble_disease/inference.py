"""Inference helpers for the role-based clinical decision-support demo."""
from __future__ import annotations

from functools import lru_cache
import math
from threading import Lock
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from .data import load_dataset
from .eda import make_preprocessor, split_columns
from .models import get_models
from .protocol import evaluate

CATEGORIES = {
    "heart": {
        "label": "Maladie cardiaque",
        "description": "Données tabulaires du jeu Cleveland (D2).",
        "dataset": "D2_heart_cleveland",
        "positive_label": "Classe associée à une maladie cardiaque dans le jeu Cleveland",
        "negative_label": "Classe associée à l'absence de maladie cardiaque dans le jeu Cleveland",
    },
    "liver": {
        "label": "Maladie du foie",
        "description": "Données ILPD (D6), selon les libellés de ce jeu.",
        "dataset": "D6_ilpd",
        "positive_label": "Classe associée aux patients hépatiques dans le jeu ILPD",
        "negative_label": "Classe associée aux non-patients hépatiques dans le jeu ILPD",
    },
    "diabetes": {
        "label": "Diabète",
        "description": "Données de dépistage précoce du diabète (D8).",
        "dataset": "D8_early_diabetes",
        "positive_label": "Classe positive de dépistage dans le jeu diabète",
        "negative_label": "Classe négative de dépistage dans le jeu diabète",
    },
    "kidney": {
        "label": "Maladie rénale",
        "description": "Données de maladie rénale chronique (D12).",
        "dataset": "D12_ckd",
        "positive_label": "Classe associée à la maladie rénale chronique (jeu D12)",
        "negative_label": "Classe associée à l'absence de maladie rénale chronique (jeu D12)",
    },
}

MODEL_OPTIONS = {
    "Classical_Bagging": "Bagging classique",
    "Decision_Tree": "Arbre de décision",
    "Random_Forest": "Forêt aléatoire",
    "Extra_Trees": "Extra Trees",
    "Dagging": "Dagging",
    "Random_Subspace": "Random Subspace",
    "Classical_Boosting": "Boosting classique",
    "AdaBoost": "AdaBoost",
    "CatBoost": "CatBoost",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "LogitBoost": "LogitBoost",
    "Classical_Stacking": "Stacking classique",
    "Two_Level_Stacking": "Stacking à deux niveaux",
    "Multi_Level_Stacking": "Stacking multiniveau",
}

FIXED_RECOMMENDATIONS: dict[str, dict[str, Any]] = {
    "heart": {
        "model": "Two_Level_Stacking",
        "model_label": "Stacking à deux niveaux",
        "f1": 0.8081,
        "f1_std": 0.0698,
        "roc_auc": 0.9076,
        "roc_auc_std": 0.0273,
        "cv_folds": 5,
    },
    "liver": {
        "model": "LogitBoost",
        "model_label": "LogitBoost",
        "f1": 0.8255,
        "f1_std": 0.0143,
        "roc_auc": 0.6846,
        "roc_auc_std": 0.0206,
        "cv_folds": 5,
    },
    "diabetes": {
        "model": "Classical_Stacking",
        "model_label": "Stacking classique",
        "f1": 0.9547,
        "f1_std": 0.0102,
        "roc_auc": 0.9771,
        "roc_auc_std": 0.0178,
        "cv_folds": 5,
    },
    "kidney": {
        "model": "Classical_Stacking",
        "model_label": "Stacking classique",
        "f1": 0.994,
        "f1_std": 0.008,
        "roc_auc": 0.9999,
        "roc_auc_std": 0.0003,
        "cv_folds": 5,
    },
}

CV_FOLDS = 5
_benchmark_lock = Lock()


def _category(category: str) -> dict[str, str]:
    try:
        return CATEGORIES[category]
    except KeyError as exc:
        raise ValueError("Catégorie non prise en charge.") from exc


@lru_cache(maxsize=len(CATEGORIES))
def _dataset(category: str) -> tuple[pd.DataFrame, pd.Series]:
    spec = _category(category)
    return load_dataset(spec["dataset"])


def category_list() -> list[dict[str, str]]:
    return [
        {"id": key, "label": value["label"], "description": value["description"]}
        for key, value in CATEGORIES.items()
    ]


def recommended_model(category: str) -> dict[str, Any]:
    """Return the notebook-validated fixed recommendation for an app category."""
    _category(category)
    try:
        return dict(FIXED_RECOMMENDATIONS[category])
    except KeyError as exc:
        raise RuntimeError(
            f"No fixed model recommendation is configured for category {category!r}."
        ) from exc


def feature_schema(category: str) -> dict[str, Any]:
    spec = _category(category)
    X, _ = _dataset(category)
    numeric, _ = split_columns(X)
    fields = []

    for name in X.columns:
        series = X[name]
        if name in numeric:
            median = series.median()
            fields.append({
                "name": name,
                "label": name.replace("_", " ").replace("-", " ").capitalize(),
                "type": "number",
                "default": float(median) if pd.notna(median) else None,
                "minimum": float(series.min()) if series.notna().any() else None,
                "maximum": float(series.max()) if series.notna().any() else None,
            })
        else:
            choices = sorted(series.dropna().astype(str).unique().tolist())
            mode = series.dropna().astype(str).mode()
            fields.append({
                "name": name,
                "label": name.replace("_", " ").replace("-", " ").capitalize(),
                "type": "choice",
                "choices": choices,
                "default": mode.iloc[0] if not mode.empty else None,
            })

    return {"category": category, "label": spec["label"], "fields": fields}


def _validated_row(category: str, values: dict[str, Any]) -> pd.DataFrame:
    X, _ = _dataset(category)
    expected = list(X.columns)
    missing = [name for name in expected if name not in values]
    extra = [name for name in values if name not in expected]
    if missing or extra:
        raise ValueError("Les champs fournis ne correspondent pas au formulaire de cette catégorie.")

    numeric, _ = split_columns(X)
    row: dict[str, Any] = {}
    for name in expected:
        value = values[name]
        if value is None or value == "":
            raise ValueError(f"Le champ « {name} » est obligatoire.")
        if name in numeric:
            if isinstance(value, bool):
                raise ValueError(f"Le champ « {name} » doit être numérique.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Le champ « {name} » doit être numérique.") from exc
            if not math.isfinite(number):
                raise ValueError(f"Le champ « {name} » doit être un nombre fini.")
            row[name] = number
        else:
            choices = set(X[name].dropna().astype(str).unique())
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"Valeur non reconnue pour le champ « {name} ».")
            row[name] = value
    return pd.DataFrame([row], columns=expected)


@lru_cache(maxsize=len(CATEGORIES) * len(MODEL_OPTIONS))
def _trained_pipeline(category: str, model_name: str) -> tuple[Pipeline, int]:
    _category(category)
    if model_name not in MODEL_OPTIONS:
        raise ValueError("Modèle non pris en charge.")
    X, y = _dataset(category)
    estimator = get_models()[model_name]
    pipeline = Pipeline([
        ("prep", make_preprocessor(X, ensemble=False)),
        ("model", estimator),
    ])
    pipeline.fit(X, y)
    return pipeline, len(X)


@lru_cache(maxsize=len(CATEGORIES) * 2)
def _model_benchmark(category: str, n_jobs: int) -> tuple[dict[str, Any], ...]:
    _category(category)
    X, y = _dataset(category)
    leaderboard = []
    for model_name, estimator in get_models().items():
        fold_results = evaluate(
            estimator,
            X,
            y,
            protocol="clean",
            n_splits=CV_FOLDS,
            n_repeats=1,
            seed=42,
            n_jobs=n_jobs,
        )
        metrics = {
            "f1": float(fold_results["f1"].mean()),
            "f1_std": float(fold_results["f1"].std(ddof=0)),
            "roc_auc": float(fold_results["roc_auc"].mean()),
            "roc_auc_std": float(fold_results["roc_auc"].std(ddof=0)),
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError(f"Évaluation incomplète pour le modèle « {model_name} ».")
        leaderboard.append({
            "model": model_name,
            "model_label": MODEL_OPTIONS[model_name],
            **{name: round(value, 4) for name, value in metrics.items()},
            "cv_folds": CV_FOLDS,
        })

    leaderboard.sort(key=lambda item: (item["f1"], item["roc_auc"]), reverse=True)
    return tuple(leaderboard)


def benchmark_models(category: str, n_jobs: int = 1) -> list[dict[str, Any]]:
    """Rank the 15 models by clean 5-fold F1, using ROC-AUC to break ties."""
    with _benchmark_lock:
        return [dict(item) for item in _model_benchmark(category, n_jobs)]


def clear_model_cache() -> None:
    """Clear fitted models, benchmark results, and cached datasets."""
    with _benchmark_lock:
        _trained_pipeline.cache_clear()
        _model_benchmark.cache_clear()
        _dataset.cache_clear()


def predict(category: str, values: dict[str, Any], model_name: str = "Random_Forest") -> dict[str, Any]:
    spec = _category(category)
    row = _validated_row(category, values)
    pipeline, training_rows = _trained_pipeline(category, model_name)
    prediction = int(pipeline.predict(row)[0])
    model = pipeline.named_steps["model"]
    classes = list(model.classes_)
    positive_score = float(pipeline.predict_proba(row)[0][classes.index(1)])

    return {
        "category": category,
        "category_label": spec["label"],
        "prediction": prediction,
        "prediction_label": spec["positive_label"] if prediction == 1 else spec["negative_label"],
        "positive_score": round(positive_score, 4),
        "disclaimer": (
            "Résultat expérimental non diagnostique. Le modèle n'a pas été validé cliniquement; "
            "son score n'est pas une probabilité médicale calibrée et ne remplace pas "
            "l'évaluation d'un professionnel."
        ),
        "technical": {
            "dataset": spec["dataset"],
            "training_rows": training_rows,
            "feature_count": row.shape[1],
            "model": model_name,
            "model_label": MODEL_OPTIONS[model_name],
        },
    }
