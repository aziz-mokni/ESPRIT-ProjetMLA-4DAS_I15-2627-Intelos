import numpy as np, pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from ensemble_disease.models import get_models
from ensemble_disease.experiments_v82 import ece, nemenyi_posthoc, cv_fairness_audit


def test_random_subspace_is_a_real_random_subspace_not_a_random_forest():
    m = get_models()
    assert isinstance(m["Random_Subspace"], BaggingClassifier)
    assert m["Random_Subspace"].bootstrap is False and m["Random_Subspace"].max_features == 0.5
    assert not isinstance(m["Random_Subspace"], RandomForestClassifier)


def test_ece_is_zero_for_perfectly_calibrated_probabilities():
    rng = np.random.default_rng(0); p = rng.uniform(0, 1, 20000); y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ece(y, p) < 0.02
    assert ece(np.ones(100, int), np.zeros(100)) == 1.0


def test_nemenyi_flags_only_clearly_different_models():
    rng = np.random.default_rng(1); n = 40
    scores = pd.DataFrame({"A": 0.90 + 0.01 * rng.normal(size=n), "B": 0.80 + 0.01 * rng.normal(size=n), "C": 0.801 + 0.01 * rng.normal(size=n)})
    ranks, cd, pairs = nemenyi_posthoc(scores)
    assert ranks.index[0] == "A" and cd > 0
    flagged = {frozenset((a, b)) for a, b, _ in pairs}
    assert frozenset(("A", "B")) in flagged and frozenset(("B", "C")) not in flagged


def test_cv_fairness_audit_detects_a_planted_gap():
    rng = np.random.default_rng(2); n = 800; g = rng.integers(0, 2, n); z = rng.normal(size=n); y = (z > 0.3).astype(int)
    noise = np.where(g == 0, 2.0, 0.2) * rng.normal(size=n)        # signal beaucoup plus bruité pour le groupe g == 0
    x = np.c_[z + noise, rng.normal(size=n)]
    summary, counts, p_gap = cv_fairness_audit(x, y, g, n_repeats=2, n_boot=100)
    assert counts["n"] == n and summary.loc["gap_pp", "estimate"] < -5 and p_gap > 0.9
