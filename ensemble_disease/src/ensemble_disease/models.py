"""The 15 model variants used by the disease-prediction notebook."""
from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def get_models(seed: int = 42, with_soft_vote: bool = False) -> dict:
    """Return the 15 unfitted estimators defined in the notebook (+ Soft_Vote if requested)."""
    models = {
        "Classical_Bagging": BaggingClassifier(n_estimators=100, random_state=seed),
        "Decision_Tree": DecisionTreeClassifier(random_state=seed),
        "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "Extra_Trees": ExtraTreesClassifier(n_estimators=100, random_state=seed),
        "Dagging": BaggingClassifier(
            estimator=LogisticRegression(max_iter=1000),
            n_estimators=10,
            random_state=seed,
        ),
        # v8.2 : le vrai Random Subspace = bagging d'arbres SANS bootstrap, chaque arbre voit 50 % des variables.
        # (l'ancienne définition était un RandomForest max_features="sqrt", identique à Random_Forest)
        "Random_Subspace": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=100,
            bootstrap=False,
            max_features=0.5,
            random_state=seed,
        ),
        "Classical_Boosting": GradientBoostingClassifier(n_estimators=100, random_state=seed),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=seed),
        "CatBoost": CatBoostClassifier(iterations=100, verbose=0, random_state=seed),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=seed,
            eval_metric="logloss",
            n_jobs=1,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(n_estimators=100, random_state=seed, verbosity=-1),
        "LogitBoost": AdaBoostClassifier(
            estimator=LogisticRegression(max_iter=1000),
            n_estimators=50,
            random_state=seed,
        ),
    }

    bases = [
        ("rf", RandomForestClassifier(n_estimators=50, random_state=seed)),
        ("et", ExtraTreesClassifier(n_estimators=50, random_state=seed)),
        ("ada", AdaBoostClassifier(n_estimators=50, random_state=seed)),
        ("gb", GradientBoostingClassifier(n_estimators=50, random_state=seed)),
    ]
    models["Classical_Stacking"] = StackingClassifier(
        estimators=bases[:2],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
    )
    models["Two_Level_Stacking"] = StackingClassifier(
        estimators=bases[:3],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
    )
    models["Multi_Level_Stacking"] = StackingClassifier(
        estimators=bases,
        final_estimator=GradientBoostingClassifier(n_estimators=50, random_state=seed),
        cv=5,
    )
    if with_soft_vote:
        from .improved import soft_vote  # lazy import : évite les imports circulaires
        models["Soft_Vote"] = soft_vote(seed)
    return models
