"""Améliorations par rapport à l'article : zéros cachés, vote souple, seuil appris.

* ZeroFlagger  : 0 -> NaN sur des colonnes où 0 est impossible + colonne indicatrice « était 0 ».
* soft_vote    : RF + XGBoost + LightGBM + régression logistique (probabilités moyennées).
* learn_threshold : seuil qui maximise le F1 sur des prédictions out-of-fold du TRAIN uniquement
                    (aucune fuite vers le fold de test).
* evaluate_improved : CV répétée, SMOTE dans le fold, métriques à seuil 0,5 et à seuil appris.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from .eda import split_columns


class ZeroFlagger(BaseEstimator, TransformerMixin):
    """0 -> NaN pour `cols` ; ajoute `<col>_was0` si `indicator`. Sans effet si cols est vide."""
    def __init__(self, cols=None, indicator=True):
        self.cols = cols; self.indicator = indicator
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        for c in (self.cols or []):
            if c in X.columns:
                m = X[c] == 0
                X[c] = X[c].mask(m)
                if self.indicator:
                    X[c + "_was0"] = m.astype(int)
        return X


def soft_vote(seed: int = 42) -> VotingClassifier:
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed)
    xg = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
                       colsample_bytree=0.8, eval_metric="logloss", n_jobs=1, verbosity=0, random_state=seed)
    lg = LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, verbosity=-1,
                        random_state=seed, n_jobs=1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    return VotingClassifier([("rf", rf), ("xg", xg), ("lg", lg), ("lr", lr)], voting="soft")


def make_pipeline_improved(X: pd.DataFrame, model, zero_cols=None, smote=True, seed=42):
    """ZeroFlagger -> (MICE sur le numérique | mode+one-hot sur le catégoriel) -> SMOTE -> modèle."""
    Xz = ZeroFlagger(zero_cols).transform(X.head(5))
    num, cat = split_columns(Xz)
    ct = ColumnTransformer([
        ("num", IterativeImputer(max_iter=10, random_state=seed), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
    ])
    steps = [("zero", ZeroFlagger(zero_cols)), ("prep", ct)]
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("m", clone(model)))
    return ImbPipeline(steps)


def learn_threshold(pipe, X, y, seed=1, grid=None) -> float:
    grid = np.linspace(0.2, 0.7, 26) if grid is None else grid
    p = cross_val_predict(clone(pipe), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def _metrics(yt, p, t):
    yp = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, zero_division=0),
                recall=recall_score(yt, yp), f1=f1_score(yt, yp), f1_weighted=f1_score(yt, yp, average="weighted"),
                roc_auc=roc_auc_score(yt, p), auprc=average_precision_score(yt, p))


def evaluate_improved(model, X, y, zero_cols=None, n_splits=5, n_repeats=1, seed=42,
                      learn_thr=False, dedup=True, smote=True) -> pd.DataFrame:
    """Une ligne par (fold, seuil). Déduplication exacte (X+y) si dedup (protocole « clean »)."""
    if dedup:
        d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values
        X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        pipe = make_pipeline_improved(X, model, zero_cols, smote, seed)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[te])[:, 1]
        rows.append(dict(fold=k, thr_kind="0.5", thr=0.5, **_metrics(y.iloc[te], p, 0.5)))
        if learn_thr:
            t = learn_threshold(pipe, X.iloc[tr], y.iloc[tr])
            rows.append(dict(fold=k, thr_kind="appris", thr=t, **_metrics(y.iloc[te], p, t)))
    return pd.DataFrame(rows)
