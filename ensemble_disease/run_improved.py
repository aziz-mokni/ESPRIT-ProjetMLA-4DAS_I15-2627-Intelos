"""Relance propre : python run_improved.py d9 [modèles...] | python run_improved.py all
Écrit results/improved_*.csv (moyenne des folds)."""
import sys, warnings, time; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import pandas as pd
from ensemble_disease.data import load_dataset, zero_missing_cols, REGISTRY
from ensemble_disease.models import get_models
from ensemble_disease.improved import evaluate_improved, soft_vote

mode = sys.argv[1]
COLS = ["accuracy", "precision", "recall", "f1", "f1_weighted", "roc_auc", "auprc"]
if mode == "d9":
    ds = "D9_diabetes_pima"; X, y = load_dataset(ds); zc = zero_missing_cols(ds)
    allm = get_models(); allm["Soft_Vote"] = soft_vote()
    names = sys.argv[2:] or list(allm)
    out = []
    for n in names:
        t = time.time()
        r = evaluate_improved(allm[n], X, y, zc, n_repeats=2, learn_thr=(n == "Soft_Vote"), dedup=True)
        g = r.groupby("thr_kind")[COLS].mean().reset_index(); g.insert(0, "model", n); out.append(g)
        print(n, round(time.time() - t), "s", flush=True)
    df = pd.concat(out); df.to_csv(f"results/improved_d9_{'_'.join(names)[:40]}.csv", index=False)
else:
    models = {k: v for k, v in get_models().items() if k in sys.argv[2].split(",")} if len(sys.argv) > 2 else get_models()
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else [n for n in REGISTRY if not n.startswith("D15")]
    out = []
    for ds in names:
        X, y = load_dataset(ds); zc = zero_missing_cols(ds)
        for n, m in models.items():
            r = evaluate_improved(m, X, y, zc, n_repeats=1, learn_thr=False, dedup=True)
            g = r[COLS].mean().to_frame().T; g.insert(0, "model", n); g.insert(0, "dataset", ds); g["n"] = len(X); out.append(g)
        print(ds, flush=True)
    pd.concat(out).to_csv(f"results/improved_all_{names[0][:3]}.csv", index=False)
