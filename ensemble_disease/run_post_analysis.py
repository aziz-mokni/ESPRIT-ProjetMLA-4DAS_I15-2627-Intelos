"""Analyses post-modélisation avec le pipeline amélioré.
   python run_post_analysis.py friedman | categories | xai | fairness
"""
import sys, json, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ensemble_disease.data import load_dataset, zero_missing_cols
from ensemble_disease.models import get_models
from ensemble_disease.improved import evaluate_improved, make_pipeline_improved, learn_threshold, ZeroFlagger
R = "results/"; mode = sys.argv[1]

if mode == "friedman":
    ds = "D9_diabetes_pima"; X, y = load_dataset(ds); zc = zero_missing_cols(ds)
    f1, acc, auc = {}, {}, {}
    for n, m in get_models(with_soft_vote=True).items():
        r = evaluate_improved(m, X, y, zc, n_repeats=2)
        f1[n], acc[n], auc[n] = r.f1.values, r.accuracy.values, r.roc_auc.values
    F = pd.DataFrame(f1); F.to_csv(R + "post_d9_fold_f1.csv", index=False)
    pd.DataFrame(auc).to_csv(R + "post_d9_fold_auc.csv", index=False); pd.DataFrame(acc).to_csv(R + "post_d9_fold_acc.csv", index=False)
    chi, p = stats.friedmanchisquare(*[F[c] for c in F]); ranks = F.rank(axis=1, ascending=False).mean().sort_values()
    out = dict(chi2=chi, p=p, n_models=F.shape[1], n_folds=len(F), ranks=ranks.round(2).to_dict())
    best15 = F.drop(columns="Soft_Vote").mean().idxmax()
    out["best15"] = best15
    for a, b in [("Multi_Level_Stacking", "Classical_Stacking"), ("Soft_Vote", best15)]:
        t, pp = stats.ttest_rel(F[a], F[b]); out[f"t_{a}_vs_{b}"] = [round(t, 2), round(pp, 4)]
    for k, d, ref in [("acc", acc, .80), ("auc", auc, .81), ("auprc_na", None, None)]:
        if d: t, pp = stats.ttest_1samp(d["Soft_Vote"], ref); out[f"t1_{k}_vs_{ref}"] = [round(t, 2), round(pp, 4)]
    json.dump(out, open(R + "post_friedman.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
    fig, ax = plt.subplots(figsize=(6.15, 2.19), dpi=220)
    names = [n.replace("_", " ") for n in ranks.index]; cols = ["#27AE60" if "Soft" in n else "#2E86C1" for n in names]
    ax.barh(names[::-1], ranks.values[::-1], color=cols[::-1], height=0.7); ax.tick_params(labelsize=4.5)
    ax.set_xlabel("Rang moyen F1 (1 = meilleur)", fontsize=5.5); ax.set_title(f"Friedman D9 — χ² = {chi:.2f}, p < 0,001", fontsize=6.5, fontweight="bold")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); plt.savefig("fig/friedman_ranks.png"); plt.close()

if mode == "categories":
    rows = []
    for ds in ["D2_heart_cleveland", "D6_ilpd", "D8_early_diabetes", "D12_ckd"]:
        X, y = load_dataset(ds); zc = zero_missing_cols(ds)
        for n, m in get_models(with_soft_vote=True).items():
            r = evaluate_improved(m, X, y, zc, n_repeats=1)
            rows.append(dict(dataset=ds, model=n, f1=r.f1.mean(), f1_std=r.f1.std(), auc=r.roc_auc.mean(), auc_std=r.roc_auc.std(), n=len(X)))
        print(ds, flush=True)
    d = pd.DataFrame(rows); d.to_csv(R + "post_categories_all.csv", index=False)
    best = d.loc[d.groupby("dataset").f1.idxmax()]; best.to_csv(R + "post_categories_best.csv", index=False); print(best.round(3).to_string())

if mode == "xai":
    import shap
    from sklearn.model_selection import train_test_split
    from sklearn.inspection import permutation_importance, PartialDependenceDisplay
    ds = "D9_diabetes_pima"; X, y = load_dataset(ds); zc = zero_missing_cols(ds)
    d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values; X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    from sklearn.ensemble import RandomForestClassifier
    pipe = make_pipeline_improved(Xtr, RandomForestClassifier(n_estimators=300, random_state=42), zc, smote=True); pipe.fit(Xtr, ytr)
    Z = lambda A: pd.DataFrame(pipe.named_steps["prep"].transform(pipe.named_steps["zero"].transform(A)), columns=list(pipe.named_steps["zero"].transform(A.head(2)).columns))
    Ztr, Zte = Z(Xtr), Z(Xte); rf = pipe.named_steps["m"]
    sv = shap.TreeExplainer(rf).shap_values(Zte); sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    shap_imp = pd.Series(np.abs(sv).mean(0), index=Zte.columns).sort_values(ascending=False)
    pi = permutation_importance(rf, Zte, yte, scoring="f1", n_repeats=20, random_state=0); perm = pd.Series(pi.importances_mean, index=Zte.columns).sort_values(ascending=False)
    gini = pd.Series(rf.feature_importances_, index=Zte.columns).sort_values(ascending=False)
    top = lambda s_: list(s_.index[:3]); res = dict(shap=top(shap_imp), perm=top(perm), gini=top(gini), same_top3=set(top(shap_imp)) == set(top(perm)) == set(top(gini)),
        spearman_shap_gini=float(stats.spearmanr(shap_imp.sort_index(), gini.sort_index())[0]),
        perm_values={k: round(float(v), 3) for k, v in perm.head(5).items()}, acc_test=float((rf.predict(Zte) == yte).mean()), n_test=len(yte))
    json.dump(res, open(R + "post_xai.json", "w"), indent=1); print(json.dumps(res, indent=1))
    plt.figure(figsize=(3.3, 2.0), dpi=220); shap.summary_plot(sv, Zte, show=False, plot_size=None, max_display=8); plt.gcf().set_size_inches(3.3, 2.0)
    plt.gca().tick_params(labelsize=5); plt.xlabel("valeur SHAP", fontsize=5); plt.tight_layout(); plt.savefig("fig/shap_summary.png"); plt.close()
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=220); pp = perm.head(8)[::-1]; ax.barh(pp.index, pp.values, color="#2E86C1"); ax.tick_params(labelsize=5)
    ax.set_xlabel("Baisse de F1", fontsize=5.5); ax.set_title("Importance par permutation", fontsize=6.5, fontweight="bold")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); plt.savefig("fig/perm_importance.png"); plt.close()

if mode == "fairness":
    import shap
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    ds = "D1_heart_comprehensive"; X, y = load_dataset(ds); zc = zero_missing_cols(ds)
    d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values; X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    print(list(X.columns))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = make_pipeline_improved(Xtr, RandomForestClassifier(n_estimators=300, random_state=42), zc); pipe.fit(Xtr, ytr)
    yp = pipe.predict(Xte); acc = float((yp == yte).mean()); out = dict(acc=acc, n_test=len(yte), groups=[])
    sexc = [c for c in X.columns if c.lower() == "sex"][0]; agec = [c for c in X.columns if c.lower() == "age"][0]
    thr_age = float(np.median(Xtr[agec]))
    def grp(mask, name, attr):
        yt, ypp = yte[mask], pd.Series(yp, index=yte.index)[mask]
        return dict(attr=attr, group=name, n=int(mask.sum()), real=float(yt.mean()), pred=float(ypp.mean()), recall=float(((ypp == 1) & (yt == 1)).sum() / max((yt == 1).sum(), 1)))
    G = {"Sexe": [(Xte[sexc] == 1, "Hommes"), (Xte[sexc] == 0, "Femmes")], "Âge": [(Xte[agec] >= thr_age, f"≥ {thr_age:.0f} ans"), (Xte[agec] < thr_age, f"< {thr_age:.0f} ans")]}
    for attr, lst in G.items():
        gs = [grp(m_, n_, attr) for m_, n_ in lst]
        fav, dis = (gs[0], gs[1]) if gs[0]["pred"] >= gs[1]["pred"] else (gs[1], gs[0])
        di = dis["pred"] / fav["pred"]; di_ref = dis["real"] / fav["real"]; gap = abs(gs[0]["recall"] - gs[1]["recall"]) * 100
        for g in gs: g.update(di=di, di_ref=di_ref, gap_pp=gap)
        out["groups"] += gs
    out["thr_age"] = thr_age; json.dump(out, open(R + "post_fairness.json", "w"), indent=1); print(json.dumps(out, indent=1))
    Zf = lambda A: pd.DataFrame(pipe.named_steps["prep"].transform(pipe.named_steps["zero"].transform(A)), columns=list(pipe.named_steps["zero"].transform(A.head(2)).columns))
    Zte = Zf(Xte); sv = shap.TreeExplainer(pipe.named_steps["m"]).shap_values(Zte); sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    imp = pd.Series(np.abs(sv).mean(0), index=Zte.columns).sort_values()[-10:]
    fig, ax = plt.subplots(figsize=(4.6, 2.75), dpi=220); ax.barh(imp.index, imp.values, color=["#C0392B" if c.lower() in (sexc.lower(), agec.lower()) else "#2E86C1" for c in imp.index]); ax.tick_params(labelsize=6)
    ax.set_title("SHAP moyen |valeur| — attributs protégés en rouge (D1)", fontsize=7, fontweight="bold")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); plt.savefig("fig/fairness_shap.png"); plt.close()
    sx = pd.DataFrame({"abs": np.abs(sv).mean(0)}, index=Zte.columns); top5 = sx.sort_values("abs", ascending=False).index[:5]
    fig, ax = plt.subplots(figsize=(3.1, 1.9), dpi=220); w = 0.38; xx = np.arange(5)
    for k_, (m_, c_, l_) in enumerate([(Xte[sexc].values == 1, "#2E86C1", "Hommes"), (Xte[sexc].values == 0, "#E67E22", "Femmes")]):
        ax.bar(xx + (k_ - .5) * w, np.abs(sv[m_]).mean(0)[[list(Zte.columns).index(t) for t in top5]], w, color=c_, label=l_)
    ax.set_xticks(xx); ax.set_xticklabels(top5, fontsize=5, rotation=20); ax.tick_params(axis="y", labelsize=5); ax.legend(fontsize=5, frameon=False)
    ax.set_title("SHAP par sexe (top 5)", fontsize=6.5, fontweight="bold")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); plt.savefig("fig/fairness_by_sex.png"); plt.close()

if mode == "xai2":   # PDP + dépendance SHAP (mêmes modèle/split que « xai »)
    import shap
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import partial_dependence
    ds = "D9_diabetes_pima"; X, y = load_dataset(ds); zc = zero_missing_cols(ds)
    d = pd.concat([X, y.rename("__y__")], axis=1).duplicated().values; X, y = X[~d].reset_index(drop=True), y[~d].reset_index(drop=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = make_pipeline_improved(Xtr, RandomForestClassifier(n_estimators=300, random_state=42), zc); pipe.fit(Xtr, ytr)
    cols = list(pipe.named_steps["zero"].transform(Xte.head(2)).columns)
    Zf = lambda A: pd.DataFrame(pipe.named_steps["prep"].transform(pipe.named_steps["zero"].transform(A)), columns=cols)
    Ztr, Zte = Zf(Xtr), Zf(Xte); rf = pipe.named_steps["m"]
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.5), dpi=220)
    for ax, f in zip(axs, ["Glucose", "BMI"]):
        pdp = partial_dependence(rf, Ztr, [f], grid_resolution=30, kind="average")
        gx, gy = pdp["grid_values"][0], pdp["average"][0]; ax.plot(gx, gy, color="#2E86C1", lw=1.2); ax.set_xlabel(f, fontsize=5.5); ax.tick_params(labelsize=5)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        out[f] = {"lo": [float(np.percentile(gx, 10)), float(np.interp(np.percentile(gx, 10), gx, gy))], "hi": [float(np.percentile(gx, 90)), float(np.interp(np.percentile(gx, 90), gx, gy))]}
    axs[0].set_ylabel("P(diabète)", fontsize=5.5); plt.tight_layout(); plt.savefig("fig/pdp.png"); plt.close()
    sv = shap.TreeExplainer(rf).shap_values(Zte); sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    fig, ax = plt.subplots(figsize=(2.9, 1.98), dpi=220)
    sc = ax.scatter(Zte["Glucose"], sv[:, cols.index("Glucose")], c=Zte["BMI"], cmap="coolwarm", s=6); cb = plt.colorbar(sc, ax=ax); cb.set_label("BMI", fontsize=5); cb.ax.tick_params(labelsize=5)
    ax.set_xlabel("Glucose", fontsize=5.5); ax.set_ylabel("valeur SHAP", fontsize=5.5); ax.tick_params(labelsize=5)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); plt.savefig("fig/shap_dependence.png"); plt.close()
    json.dump(out, open(R + "post_pdp.json", "w"), indent=1); print(json.dumps(out, indent=1))
