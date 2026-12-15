"""
Ensemble-based imputation with IQR outlier treatment.

For each feature column that contains missing values OR IQR outliers:
  1. Train four predictors on the "clean" rows (observed + within IQR bounds):
       KNN  ·  ANN (MLP)  ·  Random Forest  ·  Gradient Boosting
  2. Consensus rule per sample:
       • Numeric    → CoV(predictions) ≤ cv_tol  → use mean of the four predictions
       • Categorical → all four predict the same class → use that class
  3. No consensus → fall back to column median (numeric) or mode (categorical).

The transformer is fully sklearn-compatible (BaseEstimator / TransformerMixin).
Place it as the FIRST step in a Pipeline, before any ColumnTransformer / OHE.

Usage example
-------------
>>> from ensemble_disease.imputer import EnsembleImputer
>>> pipe = Pipeline([
...     ("impute", EnsembleImputer(treat_zero_as_missing=["Glucose", "BMI"])),
...     ("prep",   make_preprocessor(X, ensemble=False)),   # OHE + fallback imputer
...     ("model",  RandomForestClassifier()),
... ])
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor


# ---------------------------------------------------------------------------

def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


# ---------------------------------------------------------------------------

class EnsembleImputer(BaseEstimator, TransformerMixin):
    """
    Impute missing values and replace IQR outliers with an ensemble of four
    models: KNN, ANN (MLP), Random Forest, Gradient Boosting.

    Consensus rule
    --------------
    Numeric    : predictions agree when CoV < ``cv_tol``  → use mean prediction.
    Categorical: all four models predict the same class   → use that class.
    No consensus (or fewer than 4 models succeeded)       → median / mode fallback.

    Parameters
    ----------
    iqr_factor : float
        IQR multiplier for outlier bounds (default 1.5; use 3.0 for loose detection).
    cv_tol : float
        Maximum coefficient of variation of four numeric predictions that still
        counts as "agreement" (default 0.10 = 10 %).
    n_neighbors : int
        k for KNN estimators (default 5).
    seed : int
        Random seed for reproducible MLP / tree models (default 42).
    treat_zero_as_missing : list[str]
        Column names where 0 encodes a missing measurement (e.g. ["Glucose",
        "BloodPressure"] in the Pima dataset).  These 0 s become NaN before
        any imputation.
    min_train_rows : int
        Minimum number of clean rows required to train the ensemble for a given
        column.  Columns below this threshold fall back to median / mode
        immediately (default 20).
    verbose : bool
        Print per-column training progress (default False).
    """

    def __init__(
        self,
        iqr_factor: float = 1.5,
        cv_tol: float = 0.10,
        n_neighbors: int = 5,
        seed: int = 42,
        treat_zero_as_missing: Optional[List[str]] = None,
        min_train_rows: int = 20,
        verbose: bool = False,
    ):
        self.iqr_factor = iqr_factor
        self.cv_tol = cv_tol
        self.n_neighbors = n_neighbors
        self.seed = seed
        self.treat_zero_as_missing = treat_zero_as_missing or []
        self.min_train_rows = min_train_rows
        self.verbose = verbose

    # ------------------------------------------------------------------ private

    def _apply_zero_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        for c in self.treat_zero_as_missing:
            if c in df.columns:
                df[c] = df[c].replace(0, np.nan)
        return df

    def _to_df(self, X) -> pd.DataFrame:
        """Convert input to DataFrame (uses fitted column names for numpy arrays)."""
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X, columns=self._cols_)

    def _iqr_bounds(self, series: pd.Series) -> Tuple[float, float]:
        clean = series.dropna()
        if len(clean) < 4:
            return -np.inf, np.inf
        q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return -np.inf, np.inf
        return q1 - self.iqr_factor * iqr, q3 + self.iqr_factor * iqr

    def _build_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """
        Encode all columns as float for use as model features.
        Categorical columns → stored int codes (unknown / NaN → 0).
        Remaining NaN (numeric) → 0.
        """
        out = np.zeros((len(df), len(self._cols_)), dtype=float)
        for i, c in enumerate(self._cols_):
            col = df[c]
            if _is_num(col):
                out[:, i] = col.values.astype(float)
            else:
                mapping = self._cat_map_.get(c, {})
                out[:, i] = col.map(mapping).values.astype(float)
        return np.nan_to_num(out, nan=0.0)

    def _regressors(self) -> Dict:
        s = self.seed
        return {
            "knn": KNeighborsRegressor(n_neighbors=self.n_neighbors, n_jobs=1),
            "ann": MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=s,
                verbose=False,
            ),
            "rf": RandomForestRegressor(
                n_estimators=50, random_state=s, n_jobs=1
            ),
            "gb": GradientBoostingRegressor(
                n_estimators=50, random_state=s
            ),
        }

    def _classifiers(self) -> Dict:
        s = self.seed
        return {
            "knn": KNeighborsClassifier(n_neighbors=self.n_neighbors, n_jobs=1),
            "ann": MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=s,
                verbose=False,
            ),
            "rf": RandomForestClassifier(
                n_estimators=50, random_state=s, n_jobs=1
            ),
            "gb": GradientBoostingClassifier(
                n_estimators=50, random_state=s
            ),
        }

    # ------------------------------------------------------------------ sklearn API

    def fit(self, X, y=None):
        """
        Learn fallback statistics, IQR bounds, and per-column ensemble models
        from the training data.  Called on the TRAINING FOLD only inside a CV
        pipeline → no leakage.
        """
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self._cols_: List[str] = list(df.columns)

        df = df.copy()
        self._apply_zero_missing(df)

        # --- categorical integer mappings (used only as *feature* encoding) ---
        self._cat_map_: Dict[str, Dict] = {}
        for c in self._cols_:
            if not _is_num(df[c]):
                uniq = df[c].dropna().unique()
                self._cat_map_[c] = {v: float(i) for i, v in enumerate(uniq)}

        # --- fallback statistics (from training data, NaN ignored) -----------
        self._fallback_: Dict = {}
        for c in self._cols_:
            if _is_num(df[c]):
                self._fallback_[c] = float(df[c].median())
            else:
                mode = df[c].mode()
                self._fallback_[c] = mode.iloc[0] if len(mode) else np.nan

        # --- IQR bounds (numeric only) ----------------------------------------
        self._bounds_: Dict[str, Tuple[float, float]] = {
            c: self._iqr_bounds(df[c]) for c in self._cols_ if _is_num(df[c])
        }

        # --- pre-encode the full training matrix once -------------------------
        mat = self._build_feature_matrix(df)

        # --- label encodings for categorical target columns -------------------
        self._tgt_enc_: Dict[str, Dict] = {}

        # --- trained ensemble models per column --------------------------------
        self._models_: Dict[str, Dict] = {}

        for col_idx, c in enumerate(self._cols_):
            num = _is_num(df[c])

            # rows that are "bad" (missing + outliers for numeric)
            bad = df[c].isna()
            if num:
                lo, hi = self._bounds_[c]
                bad = bad | ((df[c] < lo) | (df[c] > hi)).fillna(False)

            if not bad.any():
                continue  # column fully clean → no model needed

            train_mask = ~bad
            n_clean = int(train_mask.sum())
            if n_clean < self.min_train_rows:
                if self.verbose:
                    print(f"  [EnsembleImputer] '{c}': only {n_clean} clean rows "
                          f"(<{self.min_train_rows}) → using fallback only")
                continue

            other_idxs = [i for i in range(len(self._cols_)) if i != col_idx]
            X_tr = mat[train_mask.values][:, other_idxs]

            if num:
                y_tr = df.loc[train_mask, c].values.astype(float)
                blueprints = self._regressors()
            else:
                raw = df.loc[train_mask, c].astype(str).values
                uniq = sorted(set(raw))
                if len(uniq) < 2:
                    continue  # only one class → classifier not applicable
                l2i = {lab: i for i, lab in enumerate(uniq)}
                i2l = {i: lab for lab, i in l2i.items()}
                self._tgt_enc_[c] = {"l2i": l2i, "i2l": i2l}
                y_tr = np.array([l2i[v] for v in raw])
                blueprints = self._classifiers()

            trained: Dict = {}
            for name, mdl in blueprints.items():
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mdl.fit(X_tr, y_tr)
                    trained[name] = mdl
                except Exception as exc:
                    if self.verbose:
                        print(f"  [EnsembleImputer] '{c}' / {name} failed: {exc}")

            if trained:
                self._models_[c] = {"models": trained, "other_idxs": other_idxs}
                if self.verbose:
                    print(f"  [EnsembleImputer] '{c}': trained {len(trained)}/4 models "
                          f"({'reg' if num else 'clf'}), {int(bad.sum())} bad rows")

        return self

    def transform(self, X, y=None) -> pd.DataFrame:
        """
        Replace missing values and IQR outliers using the fitted ensemble.

        Returns a DataFrame with the same columns as the input.
        Any value that cannot reach consensus among all four models is replaced
        with the median (numeric) or mode (categorical) learned on the training fold.
        """
        df = self._to_df(X)
        df_original = df.copy()          # snapshot before any modification
        self._apply_zero_missing(df)
        mat = self._build_feature_matrix(df)
        self.report_: Dict[str, Dict] = {}   # reset per transform call

        for col_idx, c in enumerate(self._cols_):
            num = _is_num(df[c])

            # Build imputation mask: missing + outliers (numeric)
            bad = df[c].isna()
            if num and c in self._bounds_:
                lo, hi = self._bounds_[c]
                bad = bad | ((df[c] < lo) | (df[c] > hi)).fillna(False)

            if not bad.any():
                continue

            fallback = self._fallback_.get(c, np.nan)

            # ---- no ensemble model available → fallback immediately ----------
            if c not in self._models_:
                df.loc[bad, c] = fallback
                n_bad = int(bad.sum())
                self.report_[c] = {
                    "n_missing":   int(df_original[c].isna().sum()),
                    "n_treated":   n_bad,
                    "n_consensus": 0,
                    "n_fallback":  n_bad,
                    "method":      "fallback_only",
                }
                continue

            info = self._models_[c]
            X_pred = mat[bad.values][:, info["other_idxs"]]

            # Collect predictions from each trained model
            preds: List[np.ndarray] = []
            for mdl in info["models"].values():
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        preds.append(mdl.predict(X_pred))
                except Exception:
                    pass  # model failed on this batch → skip

            if not preds:
                df.loc[bad, c] = fallback
                continue

            arr = np.array(preds)        # shape: (n_valid_models, n_bad_samples)
            n_models = arr.shape[0]
            new_vals = []
            n_consensus = 0
            n_fallback  = 0

            for i in range(arr.shape[1]):
                sp = arr[:, i]           # predictions from all models for sample i

                if num:
                    # ---- numeric consensus rule ----------------------------------
                    # All 4 models must have succeeded AND CoV ≤ cv_tol
                    mean_p = float(np.mean(sp))
                    std_p  = float(np.std(sp))
                    cov    = std_p / (abs(mean_p) + 1e-9)
                    if n_models == 4 and cov <= self.cv_tol:
                        new_vals.append(mean_p)       # consensus → keep prediction
                        n_consensus += 1
                    else:
                        new_vals.append(fallback)     # no consensus → median
                        n_fallback += 1
                else:
                    # ---- categorical consensus rule ------------------------------
                    i2l = self._tgt_enc_.get(c, {}).get("i2l", {})
                    classes = [i2l.get(int(round(v)), fallback) for v in sp]
                    if n_models == 4 and len(set(classes)) == 1:
                        new_vals.append(classes[0])   # unanimous → keep prediction
                        n_consensus += 1
                    else:
                        new_vals.append(fallback)     # disagreement → mode
                        n_fallback += 1

            # Cast predicted values back to the column's original dtype
            orig_dtype = df_original[c].dtype
            if num and np.issubdtype(orig_dtype, np.integer):
                # Round floats to nearest int to match int64/int32 columns
                new_vals = [int(round(v)) if v is not None and not (isinstance(v, float) and np.isnan(v)) else fallback
                            for v in new_vals]
            df.loc[bad, c] = new_vals

            # --- track statistics for reporting ----------------------------------
            self.report_[c] = {
                "n_missing":   int(df_original[c].isna().sum()),
                "n_treated":   int(bad.sum()),
                "n_consensus": n_consensus,
                "n_fallback":  n_fallback,
                "method":      "ensemble+fallback",
            }

        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(self._cols_)
