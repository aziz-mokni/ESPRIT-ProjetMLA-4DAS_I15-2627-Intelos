"""Insert cell 10.3b (recours actionnable KPI BO4) after interp-counterfactual."""
import json

NB_PATH = 'notebooks/00_complete_pipeline_XAI_rempli (2).ipynb'

with open(NB_PATH, encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# ── New cells to insert ───────────────────────────────────────────────────────

cell_md = {
    "cell_type": "markdown",
    "id": "s310b-recours-bo4",
    "metadata": {},
    "source": (
        "## Section 10.3b \u2014 Recours Actionnable sur TOUS les Patients \u00e0 Haut Risque\n\n"
        "**KPI BO4 / DSO4** \u2014 Mesure syst\u00e9matique sur le jeu de test complet (D9-Pima) :\n\n"
        "| KPI | Cible |\n|---|---|\n"
        "| KPI\u00a01 : \u2265 1 variable modifiable utile identifi\u00e9e | 100\u00a0% des patients \u00e0 haut risque |\n"
        "| KPI\u00a02 : recours trouv\u00e9 (P passe sous 0,5) | \u2265 90\u00a0% des cas |\n"
        "| KPI\u00a03 : stabilit\u00e9 sous bruit \u03c3\u00a0=\u00a05\u00a0% | flip rate <\u00a010\u00a0% |\n\n"
        "*Variables modifiables* : Glucose, BMI, BloodPressure  \u2014  "
        "*Exclues* : Age, Pregnancies, DiabetesPedigreeFunction"
    )
}

cell_code = {
    "cell_type": "code",
    "id": "code-recours-bo4",
    "metadata": {},
    "source": """\
# 10.3b \u2014 Recours actionnable sur TOUS les patients \u00e0 haut risque (KPI BO4 / DSO4)
# R\u00e9utilise : rf_xai, X_te_xai, y_te_xai, Xd9_arr, feat_names_d9  (Section 3.7)
import numpy as np
import pandas as pd

THRESHOLD = 0.5
N_STEPS   = 40          # finesse de la recherche (pas de la grille)

MODIFIABLE = {
    'Glucose':       {'direction': -1, 'limit': 70.0},
    'BMI':           {'direction': -1, 'limit': 18.5},
    'BloodPressure': {'direction': -1, 'limit': 60.0},
}
NON_MODIFIABLE = ['Age', 'Pregnancies', 'DiabetesPedigreeFunction']

feat_idx = {f: feat_names_d9.index(f) for f in MODIFIABLE if f in feat_names_d9}
print("Features modifiables trouv\u00e9es :", feat_idx)


def grid(value, f):
    lim = MODIFIABLE[f]['limit']
    if value <= lim:
        return np.array([value])
    return np.linspace(value, lim, N_STEPS + 1)[1:]


def find_recourse(x):
    p0 = rf_xai.predict_proba([x])[0][1]
    best = None
    # 1 variable
    for f, i in feat_idx.items():
        g = grid(x[i], f)
        if len(g) == 1 and g[0] == x[i]:
            continue
        cand = np.repeat(x[None, :], len(g), axis=0); cand[:, i] = g
        p = rf_xai.predict_proba(cand)[:, 1]
        ok = np.where(p < THRESHOLD)[0]
        if len(ok):
            k = ok[0]
            rel = abs(g[k] - x[i]) / max(abs(x[i]), 1e-9)
            if best is None or rel < best['rel_change']:
                best = {'type': '1 variable',
                        'changes': {f: (x[i], g[k])},
                        'p_before': p0, 'p_after': p[k], 'rel_change': rel}
    if best:
        return best
    # 2 variables
    fs = list(feat_idx)
    for a in range(len(fs)):
        for b in range(a + 1, len(fs)):
            fa, fb = fs[a], fs[b]
            ia, ib = feat_idx[fa], feat_idx[fb]
            ga, gb = grid(x[ia], fa), grid(x[ib], fb)
            A, B = np.meshgrid(ga, gb, indexing='ij')
            cand = np.repeat(x[None, :], A.size, axis=0)
            cand[:, ia] = A.ravel(); cand[:, ib] = B.ravel()
            p = rf_xai.predict_proba(cand)[:, 1]
            ok = np.where(p < THRESHOLD)[0]
            if len(ok):
                rel = (np.abs(cand[ok, ia] - x[ia]) / max(abs(x[ia]), 1e-9)
                       + np.abs(cand[ok, ib] - x[ib]) / max(abs(x[ib]), 1e-9))
                k = ok[np.argmin(rel)]
                r = {'type': '2 variables',
                     'changes': {fa: (x[ia], cand[k, ia]), fb: (x[ib], cand[k, ib])},
                     'p_before': p0, 'p_after': p[k], 'rel_change': rel.min()}
                if best is None or r['rel_change'] < best['rel_change']:
                    best = r
    return best


# \u2500\u2500 Patients \u00e0 haut risque \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
proba_te  = rf_xai.predict_proba(X_te_xai)[:, 1]
high_risk = np.where(proba_te > THRESHOLD)[0]
print(f'Test set : {len(X_te_xai)} patients | pr\u00e9dits \u00e0 haut risque : {len(high_risk)}\\n')

rows = []
for idx in high_risk:
    x = X_te_xai[idx].astype(float)
    # KPI 1 : au moins une variable modifiable fait baisser le risque
    lowers = []
    for f, i in feat_idx.items():
        g = grid(x[i], f)
        if len(g) > 1:
            cand = x.copy(); cand[i] = g[-1]
            if rf_xai.predict_proba([cand])[0][1] < proba_te[idx]:
                lowers.append(f)
    rec = find_recourse(x)
    main_var = (max(rec['changes'],
                    key=lambda f: abs(rec['changes'][f][1] - rec['changes'][f][0])
                                  / max(abs(rec['changes'][f][0]), 1e-9))
                if rec else '\u2014')
    rows.append({
        'patient':                    int(idx),
        'vrai_label':                 int(y_te_xai[idx]),
        'P_avant':                    round(proba_te[idx], 3),
        'nb_var_modifiables_utiles':  len(lowers),
        'recours_trouve':             rec is not None,
        'type':                       rec['type'] if rec else '\u2014',
        'changement':                 '; '.join(f'{f} {v0:.1f}\u2192{v1:.1f}'
                                                for f, (v0, v1) in rec['changes'].items())
                                      if rec else '\u2014',
        'P_apres':                    round(rec['p_after'], 3) if rec else float('nan'),
        'variable_principale':        main_var,
    })

res = pd.DataFrame(rows)

# \u2500\u2500 KPI 3 : stabilit\u00e9 sous bruit \u03c3 = 5 % \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
rng = np.random.default_rng(42)
std = Xd9_arr.std(axis=0)
same = []
for _, r in res[res['recours_trouve']].iterrows():
    x  = X_te_xai[r['patient']].astype(float)
    xn = x + rng.normal(0, 0.05 * std)
    rn = find_recourse(xn)
    main_n = (max(rn['changes'],
                  key=lambda f: abs(rn['changes'][f][1] - rn['changes'][f][0])
                                / max(abs(rn['changes'][f][0]), 1e-9))
              if rn else None)
    same.append(main_n == r['variable_principale'])
flip_rate = 1 - np.mean(same) if same else float('nan')

# \u2500\u2500 R\u00e9sultats \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
n    = len(res)
kpi1 = (res['nb_var_modifiables_utiles'] >= 1).mean() if n else float('nan')
kpi2 = res['recours_trouve'].mean()                   if n else float('nan')

print(res.round(3).to_string(index=False))
print('\\n' + '=' * 70)
print('KPI BO4 \u2014 Recours actionnable (D9-Pima, patients pr\u00e9dits \u00e0 haut risque)')
print('=' * 70)
print(f'  KPI 1  \u2265 1 variable modifiable utile      : {kpi1:6.1%}  (cible : 100 %)')
print(f'  KPI 2  recours trouv\u00e9 (P passe sous 0,5)  : {kpi2:6.1%}  (cible : \u2265 90 %)')
print(f'         dont 1 variable                     : {(res["type"] == "1 variable").mean():6.1%}')
print(f'         dont 2 variables                    : {(res["type"] == "2 variables").mean():6.1%}')
print(f'  KPI 3  recommandation stable sous bruit 5% : {1-flip_rate:6.1%}  '
      f'(flip rate = {flip_rate:.1%}, cible : < 10 %)')

if res['recours_trouve'].any():
    print('\\n  Variable principale recommand\u00e9e :')
    print(res.loc[res['recours_trouve'], 'variable_principale'].value_counts().to_string())
    ok = res[res['recours_trouve']]
    print(f'\\n  P(diab\u00e8te) moyenne : {ok["P_avant"].mean():.1%} \u2192 {ok["P_apres"].mean():.1%}')

print('\\n  Variables NON modifiables exclues :', ', '.join(NON_MODIFIABLE))
""",
    "outputs": [],
    "execution_count": None
}

# ── Find insertion point ──────────────────────────────────────────────────────
insert_after = None
for i, c in enumerate(cells):
    if c.get('id') == 'interp-counterfactual':
        insert_after = i
        break

if insert_after is None:
    print("ERROR: cell 'interp-counterfactual' not found")
    exit(1)

# Insert markdown then code right after the counterfactual cell
cells.insert(insert_after + 1, cell_md)
cells.insert(insert_after + 2, cell_code)

nb['cells'] = cells
with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Inserted 2 cells after index {insert_after} (interp-counterfactual)")
print(f"Total cells: {len(nb['cells'])}")
print("Saved OK.")
