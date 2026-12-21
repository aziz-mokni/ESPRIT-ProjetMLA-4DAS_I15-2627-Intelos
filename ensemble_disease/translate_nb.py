"""
translate_nb.py — Translate remaining French strings in notebook to English.
Only touches specific strings; preserves all code logic, variable names, JSON structure.
Input : notebooks/00_complete_pipeline_XAI_rempli (2).ipynb
Output: notebooks/00_complete_pipeline_XAI_EN.ipynb
"""
import json, copy, re

SRC = "notebooks/00_complete_pipeline_XAI_rempli (2).ipynb"
DST = "notebooks/00_complete_pipeline_XAI_EN.ipynb"

# ---------------------------------------------------------------------------
# Exact-string replacements applied to every string in source / outputs
# Order matters: longer strings first to avoid partial replacements.
# ---------------------------------------------------------------------------
REPLACEMENTS = [
    # ── Markdown cell "interp-api-recommandations" ──────────────────────────
    ("**Interprétation des résultats obtenus — recommandations exposées par l'API**",
     "**Interpretation of obtained results — API recommendations**"),
    ("| Catégorie | Modèle recommandé | F1 (± écart-type) | AUC | KPI BO1 (F1 ≥ 0,80 / AUC ≥ 0,85) |",
     "| Category | Recommended Model | F1 (± std) | AUC | KPI BO1 (F1 ≥ 0.80 / AUC ≥ 0.85) |"),
    ("Ces scores viennent du **protocole de l'API** (`benchmark_models`, CV 5-fold **sans SMOTE**) sur les **datasets de l'application**, pas sur D9 : ils ne sont pas directement comparables aux résultats des Sections 3.4–3.5.",
     "These scores come from the **API protocol** (`benchmark_models`, 5-fold CV **without SMOTE**) on the **application datasets**, not on D9: they are not directly comparable to results from Sections 3.4–3.5."),
    ("**3 catégories sur 4 respectent les deux seuils** de BO1 ; le **foie** dépasse le F1 cible mais avec une **AUC de 0,685**, ce qui indique un modèle qui discrimine mal (F1 gonflé par la classe majoritaire). Pour le foie, l'API devrait afficher un avertissement ou utiliser un autre critère de sélection (AUC ou AUPRC).",
     "**3 out of 4 categories meet both BO1 thresholds**; **liver** exceeds the target F1 but with an **AUC of 0.685**, indicating a poorly discriminating model (F1 inflated by the majority class). For liver, the API should display a warning or use a different selection criterion (AUC or AUPRC)."),
    ("Le **Stacking** est recommandé pour 3 catégories sur 4, en accord avec la conclusion principale de l'article.",
     "**Stacking** is recommended for 3 out of 4 categories, in agreement with the main conclusion of the article."),
    ("L'écart-type du cœur (± 0,070) est le plus élevé : la recommandation y est moins stable d'un fold à l'autre.",
     "The standard deviation for heart (± 0.070) is the highest: the recommendation is less stable across folds."),

    # ── Code comments ────────────────────────────────────────────────────────
    ("# 9.2b — Disparate Impact + écart de Recall (DSO3), avec alerte automatique",
     "# 9.2b — Disparate Impact + Recall gap (DSO3), with automatic alert"),
    ("# Âge (seuil = âge médian du jeu de test)",
     "# Age (threshold = median age of the test set)"),
    ("# ── Résultats ────────────────────────────────────────────────────────────",
     "# ── Results ─────────────────────────────────────────────────────────────"),
    ("# 10.3b — Recours actionnable sur TOUS les patients à haut risque (KPI BO4 / DSO4)",
     "# 10.3b — Actionable recourse for ALL high-risk patients (KPI BO4 / DSO4)"),
    ("# Réutilise : rf_xai, X_te_xai, y_te_xai, Xd9_arr, feat_names_d9  (Section 3.7)",
     "# Reuses: rf_xai, X_te_xai, y_te_xai, Xd9_arr, feat_names_d9  (Section 3.7)"),

    # ── DataFrame column names (used consistently → safe to translate) ───────
    ("'Taux réel de malades'",  "'actual disease rate'"),
    ("'Taux prédit positif'",   "'predicted positive rate'"),

    # ── Print / f-string display text ────────────────────────────────────────
    ("print(f'\\n=== Audit d\\'équité : {attr_name} ===')",
     "print(f'\\n=== Fairness audit: {attr_name} ===')"),
    ("print(f'Ratio des taux réels de malades     = {base_ratio:.3f}   (référence)')",
     "print(f'Actual disease rate ratio           = {base_ratio:.3f}   (reference)')"),
    ("print(f'Écart de Recall max                 = {d_recall*100:.1f} pp (seuil < 5 pp)')",
     "print(f'Max Recall gap                      = {d_recall*100:.1f} pp (threshold < 5 pp)')"),
    ("print('⚠ ALERTE : ' + ' ; '.join(alerts) if alerts else '✓ Aucune alerte')",
     "print('⚠ ALERT: ' + ' ; '.join(alerts) if alerts else '✓ No alert')"),
    ("alerts.append(f'écart de Recall = {d_recall*100:.1f} pp > 5 pp')",
     "alerts.append(f'Recall gap = {d_recall*100:.1f} pp > 5 pp')"),
    ("f'Âge (seuil {med:.0f} ans)'",
     "f'Age (threshold {med:.0f} yrs)'"),
    ('print("Features modifiables trouvées :", feat_idx)',
     'print("Modifiable features found:", feat_idx)'),
    ("print(f'Test set : {len(X_te_xai)} patients | prédits à haut risque : {len(high_risk)}\\n')",
     "print(f'Test set: {len(X_te_xai)} patients | predicted high risk: {len(high_risk)}\\n')"),
    ("print('KPI BO4 — Recours actionnable (D9-Pima, patients prédits à haut risque)')",
     "print('KPI BO4 — Actionable recourse (D9-Pima, high-risk patients)')"),
    ("print(f'  KPI 2  recours trouvé (P passe sous 0,5)  : {kpi2:6.1%}  (cible : ≥ 90 %)')",
     "print(f'  KPI 2  recourse found (P drops below 0.5): {kpi2:6.1%}  (target: >= 90%)')"),
    ("print(f'  KPI 3  recommandation stable sous bruit 5% : {1-flip_rate:6.1%}  '",
     "print(f'  KPI 3  recommendation stable under 5%% noise: {1-flip_rate:6.1%}  '"),
    ("print('\\n  Variable principale recommandée :')",
     "print('\\n  Main recommended variable:')"),

    # ── Cell output strings ───────────────────────────────────────────────────
    ("=== Audit d'équité : Sexe ===",
     "=== Fairness audit: Sex ==="),
    ("=== Audit d'équité : Âge (seuil 54 ans) ===",
     "=== Fairness audit: Age (threshold 54 yrs) ==="),
    ("Taux réel de malades",    "actual disease rate"),
    ("Taux prédit positif",     "predicted positive rate"),
    ("Ratio des taux réels de malades",   "Actual disease rate ratio"),
    ("Écart de Recall max",     "Max Recall gap"),
    ("(référence)",             "(reference)"),
    ("(seuil < 5 pp)",          "(threshold < 5 pp)"),
    ("⚠ ALERTE : DI = 0.35 < 0.80",
     "⚠ ALERT: DI = 0.35 < 0.80"),
    ("⚠ ALERTE : DI = 0.65 < 0.80 ; écart de Recall = 10.4 pp > 5 pp",
     "⚠ ALERT: DI = 0.65 < 0.80 ; Recall gap = 10.4 pp > 5 pp"),
    ("Features modifiables trouvées :",  "Modifiable features found:"),
    ("prédits à haut risque :",          "predicted high risk:"),
    ("Test set :",                        "Test set:"),
    ("KPI BO4 — Recours actionnable (D9-Pima, patients prédits à haut risque)",
     "KPI BO4 — Actionable recourse (D9-Pima, high-risk patients)"),
    ("recours trouvé (P passe sous 0,5)",  "recourse found (P drops below 0.5)"),
    ("(cible : ≥ 90 %)",                   "(target: >= 90%)"),
    ("recommandation stable sous bruit 5%", "recommendation stable under 5% noise"),
    ("(flip rate = 16.7%, cible : < 10 %)", "(flip rate = 16.7%, target: < 10%)"),
    ("Variable principale recommandée :",   "Main recommended variable:"),
]


def apply_replacements(s: str) -> str:
    for fr, en in REPLACEMENTS:
        s = s.replace(fr, en)
    return s


def translate_cell_source(lines):
    return [apply_replacements(line) for line in lines]


def translate_outputs(outputs):
    result = []
    for out in outputs:
        out = copy.deepcopy(out)
        if "text" in out:
            out["text"] = [apply_replacements(line) for line in out["text"]]
        if "data" in out:
            for key in out["data"]:
                if isinstance(out["data"][key], list):
                    out["data"][key] = [apply_replacements(l) for l in out["data"][key]]
                elif isinstance(out["data"][key], str):
                    out["data"][key] = apply_replacements(out["data"][key])
        result.append(out)
    return result


def main():
    with open(SRC, encoding="utf-8") as f:
        nb = json.load(f)

    new_cells = []
    for cell in nb["cells"]:
        cell = copy.deepcopy(cell)
        cell["source"] = translate_cell_source(cell.get("source", []))
        if "outputs" in cell:
            cell["outputs"] = translate_outputs(cell["outputs"])
        new_cells.append(cell)

    nb["cells"] = new_cells

    with open(DST, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    # Verify
    with open(DST, encoding="utf-8") as f:
        nb2 = json.load(f)
    print(f"OK — {len(nb2['cells'])} cells saved to {DST}")

    # Quick check: count remaining French
    remaining = []
    for word in ["équité", "malades", "prédit", "recommandé", "données", "résultat"]:
        for cell in nb2["cells"]:
            for line in cell.get("source", []):
                if word in line:
                    remaining.append((word, line.strip()[:80]))
    if remaining:
        print(f"\n{len(remaining)} remaining French strings:")
        for w, l in remaining[:10]:
            print(f"  [{w}] {l}")
    else:
        print("No French strings remaining in source cells.")


if __name__ == "__main__":
    main()
