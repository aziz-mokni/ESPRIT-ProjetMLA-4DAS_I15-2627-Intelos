"""Expériences v8.2 : (A) imputation DANS les folds, (B) vote souple amélioré, (C) seuil clinique + calibration,
(D) audit d'équité validé par validation croisée, (E) post-hoc de Nemenyi.
Chaque fonction renvoie des DataFrames / dictionnaires ; aucune ne dépend du notebook."""
from __future__ import annotations
import numpy as np, pandas as pd, warnings
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, recall_score, precision_score, accuracy_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from .imputer import EnsembleImputer
from .improved import ZeroFlagger

warnings.filterwarnings("ignore")


class EnsembleImputerStep(BaseEstimator, TransformerMixin):
    """EnsembleImputer + encodage ordinal + filet de sécurité médiane, ajustés sur le train SEUL."""
    def __init__(self, seed: int = 42, drop_over: float = 0.5):
        self.seed = seed; self.drop_over = drop_over
    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.keep_ = [c for c in X.columns if X[c].isnull().mean() <= self.drop_over]
        X = X[self.keep_]
        self.imp_ = EnsembleImputer(seed=self.seed).fit(X)
        Xi = self.imp_.transform(X)
        self.cat_ = [c for c in Xi.columns if not pd.api.types.is_numeric_dtype(Xi[c])]
        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(Xi[self.cat_].astype(str)) if self.cat_ else None
        self.safe_ = SimpleImputer(strategy="median").fit(self._enc(Xi))
        return self
    def _enc(self, Xi):
        Xi = Xi.copy()
        if self.cat_: Xi[self.cat_] = self.enc_.transform(Xi[self.cat_].astype(str))
        return Xi.astype(float)
    def transform(self, X):
        X = pd.DataFrame(X)[self.keep_]
        return self.safe_.transform(self._enc(self.imp_.transform(X)))


def full_data_prep(X, zero_cols=None, seed=42):
    """Protocole actuel du notebook : on impute sur TOUT le dataset avant la validation croisée."""
    Xz = ZeroFlagger(zero_cols).transform(X)
    return EnsembleImputerStep(seed).fit(Xz).transform(Xz)


def _metrics(yt, p, t=0.5):
    yp = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, zero_division=0), recall=recall_score(yt, yp),
                f1=f1_score(yt, yp), f1_weighted=f1_score(yt, yp, average="weighted"),
                auc=roc_auc_score(yt, p), auprc=average_precision_score(yt, p))


def compare_imputation_protocols(X, y, models: dict, zero_cols=None, n_splits=5, n_repeats=2, seed=42):
    """(A) Même découpage, mêmes modèles, même SMOTE ; seule change la portée de l'imputation :
       'avant_CV' (tout le dataset) vs 'dans_les_folds' (train seul)."""
    d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values
    X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    X_before = pd.DataFrame(full_data_prep(X, zero_cols, seed))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for tr, te in cv.split(X, y):
        # imputation dans le fold : ajustée sur le train, appliquée au test
        step = EnsembleImputerStep(seed).fit(ZeroFlagger(zero_cols).transform(X.iloc[tr]))
        Xtr_in = step.transform(ZeroFlagger(zero_cols).transform(X.iloc[tr])); Xte_in = step.transform(ZeroFlagger(zero_cols).transform(X.iloc[te]))
        for name, m in models.items():
            for proto, (A, B) in {"avant_CV": (X_before.iloc[tr].values, X_before.iloc[te].values), "dans_les_folds": (Xtr_in, Xte_in)}.items():
                pipe = ImbPipeline([("sm", SMOTE(random_state=seed)), ("m", clone(m))]).fit(A, y.iloc[tr])
                rows.append(dict(model=name, protocol=proto, **_metrics(y.iloc[te], pipe.predict_proba(B)[:, 1])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (C) seuil clinique + calibration
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import brier_score_loss
from .improved import make_pipeline_improved


def ece(y, p, bins=10):
    """Expected Calibration Error (bins de même largeur)."""
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def evaluate_clinical_threshold(X, y, model, zero_cols=None, target_recall=0.80, n_splits=5, n_repeats=1, seed=42, dedup=True):
    """(C) Par fold : probabilités brutes (après SMOTE) -> calibration de Platt apprise sur les prédictions
    out-of-fold du TRAIN -> trois seuils appris sur le train : 0,5 / F1 maximal / plus haut seuil avec Recall >= cible."""
    if dedup:
        d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values
        X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2); rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        pipe = make_pipeline_improved(X, model, zero_cols, True, seed)
        oof = cross_val_predict(clone(pipe), X.iloc[tr], y.iloc[tr], cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
        pipe.fit(X.iloc[tr], y.iloc[tr]); p_raw = pipe.predict_proba(X.iloc[te])[:, 1]
        cal = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(np.clip(oof, 1e-4, 1 - 1e-4) / (1 - np.clip(oof, 1e-4, 1 - 1e-4))).reshape(-1, 1), y.iloc[tr])
        f = lambda p: cal.predict_proba(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1))[:, 1]
        oof_c, p_cal = f(oof), f(p_raw); yt = y.iloc[te].values; ytr = y.iloc[tr].values
        t_f1 = grid[int(np.argmax([f1_score(ytr, oof_c >= t, zero_division=0) for t in grid]))]
        ok = [t for t in grid if recall_score(ytr, oof_c >= t) >= target_recall]
        t_rec = max(ok) if ok else grid[0]
        base = dict(fold=k, brier_raw=brier_score_loss(yt, p_raw), brier_cal=brier_score_loss(yt, p_cal), ece_raw=ece(yt, p_raw), ece_cal=ece(yt, p_cal))
        for kind, t, pp in (("0.5 (brut)", 0.5, p_raw), ("F1 maximal", t_f1, p_cal), (f"Recall >= {target_recall:.2f}", t_rec, p_cal)):
            yp = (pp >= t).astype(int)
            rows.append(dict(**base, kind=kind, thr=t, accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, zero_division=0),
                             recall=recall_score(yt, yp), f1=f1_score(yt, yp), auc=roc_auc_score(yt, pp)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (D) audit d'équité par validation croisée
from sklearn.ensemble import RandomForestClassifier


def cv_fairness_audit(X, y, group, model=None, n_splits=5, n_repeats=10, n_boot=2000, seed=42):
    """(D) Chaque patient est prédit hors-échantillon à chaque répétition (folds stratifiés sur classe x groupe).
    Les IC95 % viennent d'un bootstrap SUR LES PATIENTS : ils reflètent le petit nombre de malades du sous-groupe.
    `group` : 1 = groupe de référence (ex. hommes), 0 = autre (ex. femmes)."""
    X = np.asarray(X); y = np.asarray(y).astype(int); g = np.asarray(group).astype(int)
    model = model or RandomForestClassifier(n_estimators=200, random_state=seed)
    n = len(y); preds = np.zeros((n_repeats, n), dtype=int); strata = y * 2 + g
    for r in range(n_repeats):
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed + r).split(X, strata):
            Xs, ys = SMOTE(random_state=seed).fit_resample(X[tr], y[tr])
            preds[r, te] = clone(model).fit(Xs, ys).predict(X[te])
    det = preds.mean(0)                                  # part des répétitions où le patient est classé « malade »
    def stats(idx):
        out = {}
        for lab, v in (("F", 0), ("M", 1)):
            m = g[idx] == v; s = (y[idx] == 1) & m
            out[f"recall_{lab}"] = det[idx][s].mean() if s.any() else np.nan
            out[f"pred_rate_{lab}"] = det[idx][m].mean() if m.any() else np.nan
            out[f"real_rate_{lab}"] = y[idx][m].mean() if m.any() else np.nan
        out["gap_pp"] = (out["recall_F"] - out["recall_M"]) * 100
        out["DI"] = out["pred_rate_F"] / out["pred_rate_M"]; out["ratio_real"] = out["real_rate_F"] / out["real_rate_M"]
        return out
    point = stats(np.arange(n)); rng = np.random.default_rng(seed)
    boots = pd.DataFrame([stats(rng.integers(0, n, n)) for _ in range(n_boot)])
    ci = boots.quantile([0.025, 0.975]).T; ci.columns = ["ci_low", "ci_high"]
    summary = pd.DataFrame({"estimate": pd.Series(point)}).join(ci)
    counts = dict(n=n, n_F=int((g == 0).sum()), n_M=int((g == 1).sum()), sick_F=int(((y == 1) & (g == 0)).sum()), sick_M=int(((y == 1) & (g == 1)).sum()))
    return summary, counts, float((boots["gap_pp"] < -5).mean())


# ------------------------------------------------------------------ (E) Nemenyi + (F) F1 pondéré
from scipy import stats as _st


def evaluate_repeated(model, X, y, n_splits=5, n_repeats=6, seed=42):
    """CV répétée (SMOTE dans le fold) : F1 de la classe positive ET F1 pondéré, par fold."""
    X = np.asarray(X); y = np.asarray(y).astype(int); rows = []
    for tr, te in RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, y):
        Xs, ys = SMOTE(random_state=seed).fit_resample(X[tr], y[tr])
        c = clone(model).fit(Xs, ys); yp = c.predict(X[te])
        rows.append(dict(f1=f1_score(y[te], yp, zero_division=0), f1_weighted=f1_score(y[te], yp, average="weighted", zero_division=0),
                         accuracy=accuracy_score(y[te], yp)))
    return pd.DataFrame(rows)


def nemenyi_posthoc(scores: pd.DataFrame, alpha=0.05):
    """scores : lignes = blocs (folds), colonnes = modèles. Rang 1 = meilleur. Renvoie (rangs moyens, CD, paires significatives)."""
    N, k = scores.shape
    ranks = scores.rank(axis=1, ascending=False).mean().sort_values()
    q = _st.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    pairs = [(a, b, abs(ranks[a] - ranks[b])) for i, a in enumerate(ranks.index) for b in ranks.index[i + 1:] if abs(ranks[a] - ranks[b]) > cd]
    return ranks, float(cd), pairs
