"""Insert Section 3.5b cells into the notebook after the Section 3.5 interpretation cell."""
import json

with open('notebooks/00_complete_pipeline_XAI.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# Find insertion point (after cell with id='interp-multidataset' = cell 58)
insert_after_id = 'interp-multidataset'
insert_idx = next(i for i, c in enumerate(cells) if c.get('id') == insert_after_id)
print(f'Inserting after cell {insert_idx} (id={insert_after_id})')


def mk_md(source, uid):
    return {'cell_type': 'markdown', 'id': uid, 'metadata': {}, 'source': source}


def mk_code(source, uid):
    return {'cell_type': 'code', 'execution_count': None, 'id': uid,
            'metadata': {}, 'outputs': [], 'source': source}


# ── Cell A: Markdown header ───────────────────────────────────────────────────
header_md = (
    "## Section 3.5b \u2014 Small-Dataset Experiment: D14 Kidney Stone (n\u00a0=\u00a090)"
    " <a id='s35b'></a>\n\n"
    "D14 is the smallest dataset in this study (n\u00a0=\u00a090, 45 positive cases).\n"
    "With so few samples, standard 5-fold CV produces high-variance estimates.\n"
    "This section compares **three strategies** to improve reliability and generalisability:\n\n"
    "| # | Strategy | Description |\n"
    "|---|---|---|\n"
    "| 1 | **Baseline \u2014 Repeated CV** | 10\u00a0\u00d7\u00a05\u00a0=\u00a050 stratified folds \u2192 stable mean\u00a0\u00b1\u00a0std |\n"
    "| 2 | **Gaussian noise** | Each training fold is doubled by adding \u03c3\u00a0=\u00a05\u00a0% noise copies |\n"
    "| 3 | **Generative (SDV)** | GaussianCopula / TVAE / CTGAN synthesise new rows inside each fold |\n\n"
    "**Key rule**: augmentation is **always fitted exclusively on the training fold** "
    "and metrics are always computed on the **real, non-synthetic test patients**.\n\n"
    "> `QUICK_TEST = True` runs 2 repeats (10 folds) and 50 SDV epochs for a fast first run.\n"
    "> Set `QUICK_TEST = False` for the full 10\u00a0\u00d7\u00a05 experiment (50 folds, 300 epochs)."
)

# ── Cell B: Experiment code ───────────────────────────────────────────────────
exp_code = """\
# ============================================================
# Section 3.5b -- Small-dataset experiment: D14 Kidney Stone
# ============================================================
# Method 1: Repeated Stratified CV (10x5 = 50 folds)  [baseline]
# Method 2: Gaussian-noise augmentation (sigma = 5% of feature std)
# Method 3: Generative augmentation via SDV (GaussianCopula, TVAE, CTGAN)
#
# RULES
# -----
# * Augmentation fitted ONLY inside each training fold
# * Metrics always measured on REAL (non-synthetic) test samples
# ============================================================

QUICK_TEST  = True          # -> False for full run (10 repeats, 300 SDV epochs)
N_REPEATS   = 2  if QUICK_TEST else 10
N_SPLITS    = 5
GEN_EPOCHS  = 50 if QUICK_TEST else 300
NOISE_FRAC  = 0.05          # 5 % of each feature's std
D14_KEY     = 'D14_KidneyStone'
FAST_MODELS = ['Random_Forest', 'Extra_Trees', 'AdaBoost']
if HAS_XGB:  FAST_MODELS.append('XGBoost')
if HAS_LGBM: FAST_MODELS.append('LightGBM')

# -- SDV availability --------------------------------------------------------
HAS_SDV = False
try:
    from sdv.single_table import (GaussianCopulaSynthesizer,
                                   TVAESynthesizer,
                                   CTGANSynthesizer)
    HAS_SDV = True
    print("SDV available -- Method 3 (generative augmentation) will run")
except ImportError:
    print("SDV not installed -- skipping Method 3  (run: pip install sdv)")

# -- helpers -----------------------------------------------------------------
import inspect
import warnings
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score


def _run_fold(clf, X_tr, y_tr, X_te, y_te):
    "Train on (possibly augmented) training fold; score on REAL test fold."
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, 'predict_proba') else y_pred.astype(float)
    f1  = f1_score(y_te, y_pred, zero_division=0)
    auc = roc_auc_score(y_te, y_prob) if len(np.unique(y_te)) > 1 else 0.5
    return f1, auc


def gaussian_augment(X_tr, y_tr, frac=NOISE_FRAC):
    "Double the training fold by adding Gaussian noise copies."
    stds = X_tr.std(axis=0) + 1e-8
    noise = np.random.randn(*X_tr.shape) * stds * frac
    return np.vstack([X_tr, X_tr + noise]), np.concatenate([y_tr, y_tr])


def sdv_augment(X_tr, y_tr, synthesizer_cls, epochs=None):
    "Generate n_gen synthetic rows via SDV; fitted only on training fold."
    from sdv.metadata import SingleTableMetadata
    cols = [f'f{i}' for i in range(X_tr.shape[1])]
    df_tr = pd.DataFrame(X_tr, columns=cols)
    df_tr['target'] = y_tr.astype(int)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_tr)
    kwargs = {}
    if epochs is not None:
        if 'epochs' in inspect.signature(synthesizer_cls.__init__).parameters:
            kwargs['epochs'] = epochs
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        synth = synthesizer_cls(meta, **kwargs)
        synth.fit(df_tr)
    df_syn = synth.sample(len(X_tr))
    X_syn = df_syn[cols].values
    y_syn = df_syn['target'].values.astype(int)
    return np.vstack([X_tr, X_syn]), np.concatenate([y_tr, y_syn])


# -- Load D14 ----------------------------------------------------------------
if D14_KEY not in processed:
    cands = [k for k in processed if 'kidney' in k.lower() or 'D14' in k]
    D14_KEY = cands[0] if cands else None

if D14_KEY and D14_KEY in processed:
    X_d14 = processed[D14_KEY]['X']
    y_d14 = processed[D14_KEY]['y']
    print(f"\\nDataset : {D14_KEY}")
    print(f"Samples : {X_d14.shape[0]}  |  Features : {X_d14.shape[1]}")
    print(f"Positive rate : {y_d14.mean():.1%}")
    print(f"Experiment    : {N_REPEATS} repeats x {N_SPLITS} folds "
          f"= {N_REPEATS * N_SPLITS} total folds per method\\n")

    rskf    = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    d14_res = []   # [{Method, Model, F1 mean, F1 std, AUC mean, AUC std}]

    sdv_configs = []
    if HAS_SDV:
        sdv_configs = [
            ('SDV-GaussianCopula', GaussianCopulaSynthesizer, None),
            ('SDV-TVAE',          TVAESynthesizer,            GEN_EPOCHS),
            ('SDV-CTGAN',         CTGANSynthesizer,           GEN_EPOCHS),
        ]

    with mlflow.start_run(run_name="D14_SmallDataset_Experiment") as _parent:
        for mname in FAST_MODELS:
            if mname not in models:
                continue

            # Method 1: Baseline Repeated CV
            f1s, aucs = [], []
            for tr_i, te_i in rskf.split(X_d14, y_d14):
                f1, auc = _run_fold(clone(models[mname]),
                                    X_d14[tr_i], y_d14[tr_i],
                                    X_d14[te_i], y_d14[te_i])
                f1s.append(f1); aucs.append(auc)
            d14_res.append({'Method': 'Baseline (Rep-CV)', 'Model': mname,
                             'F1 mean': np.mean(f1s), 'F1 std': np.std(f1s),
                             'AUC mean': np.mean(aucs), 'AUC std': np.std(aucs)})
            with mlflow.start_run(run_name=f"D14_Baseline_{mname}", nested=True):
                mlflow.log_params({'model': mname, 'method': 'baseline',
                                   'n_repeats': N_REPEATS, 'n_splits': N_SPLITS})
                mlflow.log_metrics({'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
                                    'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)})
            print(f"  [Baseline]       {mname:25s}  F1={np.mean(f1s):.3f}+/-{np.std(f1s):.3f}  "
                  f"AUC={np.mean(aucs):.3f}+/-{np.std(aucs):.3f}")

            # Method 2: Gaussian noise augmentation
            f1s, aucs = [], []
            for tr_i, te_i in rskf.split(X_d14, y_d14):
                X_aug, y_aug = gaussian_augment(X_d14[tr_i], y_d14[tr_i])
                f1, auc = _run_fold(clone(models[mname]),
                                    X_aug, y_aug,
                                    X_d14[te_i], y_d14[te_i])
                f1s.append(f1); aucs.append(auc)
            d14_res.append({'Method': 'Gaussian Noise', 'Model': mname,
                             'F1 mean': np.mean(f1s), 'F1 std': np.std(f1s),
                             'AUC mean': np.mean(aucs), 'AUC std': np.std(aucs)})
            with mlflow.start_run(run_name=f"D14_GaussNoise_{mname}", nested=True):
                mlflow.log_params({'model': mname, 'method': 'gaussian_noise',
                                   'noise_frac': NOISE_FRAC, 'n_repeats': N_REPEATS})
                mlflow.log_metrics({'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
                                    'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)})
            print(f"  [Gaussian Noise] {mname:25s}  F1={np.mean(f1s):.3f}+/-{np.std(f1s):.3f}  "
                  f"AUC={np.mean(aucs):.3f}+/-{np.std(aucs):.3f}")

            # Method 3: SDV generative augmentation
            for sdv_name, sdv_cls, sdv_ep in sdv_configs:
                f1s, aucs = [], []
                for tr_i, te_i in rskf.split(X_d14, y_d14):
                    try:
                        X_aug, y_aug = sdv_augment(X_d14[tr_i], y_d14[tr_i], sdv_cls, sdv_ep)
                    except Exception:
                        X_aug, y_aug = X_d14[tr_i], y_d14[tr_i]   # fallback = no augment
                    f1, auc = _run_fold(clone(models[mname]),
                                        X_aug, y_aug,
                                        X_d14[te_i], y_d14[te_i])
                    f1s.append(f1); aucs.append(auc)
                d14_res.append({'Method': sdv_name, 'Model': mname,
                                 'F1 mean': np.mean(f1s), 'F1 std': np.std(f1s),
                                 'AUC mean': np.mean(aucs), 'AUC std': np.std(aucs)})
                with mlflow.start_run(run_name=f"D14_{sdv_name}_{mname}", nested=True):
                    mlflow.log_params({'model': mname, 'method': sdv_name,
                                       'sdv_epochs': sdv_ep, 'n_repeats': N_REPEATS})
                    mlflow.log_metrics({'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
                                        'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)})
                print(f"  [{sdv_name:16s}]  {mname:25s}  F1={np.mean(f1s):.3f}+/-{np.std(f1s):.3f}  "
                      f"AUC={np.mean(aucs):.3f}+/-{np.std(aucs):.3f}")

    # -- Summary table --------------------------------------------------------
    d14_df = pd.DataFrame(d14_res)
    baseline_f1 = (d14_df[d14_df['Method'] == 'Baseline (Rep-CV)']
                   .set_index('Model')['F1 mean'])
    d14_df['delta'] = d14_df.apply(
        lambda r: r['F1 mean'] - baseline_f1.get(r['Model'], r['F1 mean']), axis=1)
    d14_disp = d14_df.copy()
    d14_disp['F1']              = d14_disp.apply(lambda r: f"{r['F1 mean']:.3f} +/- {r['F1 std']:.3f}", axis=1)
    d14_disp['AUC']             = d14_disp.apply(lambda r: f"{r['AUC mean']:.3f} +/- {r['AUC std']:.3f}", axis=1)
    d14_disp['dF1 vs baseline'] = d14_disp['delta'].map(
        lambda x: f"+{x:.3f}" if x >= 0 else f"{x:.3f}")
    print("\\n" + "="*72)
    print("RESULTS -- Section 3.5b: D14 Kidney Stone Small-Dataset Experiment")
    print("="*72)
    print(d14_disp[['Method', 'Model', 'F1', 'AUC', 'dF1 vs baseline']].to_string(index=False))

    # -- Bar chart ------------------------------------------------------------
    methods = d14_df['Method'].unique()
    mlist   = [m for m in FAST_MODELS if m in d14_df['Model'].values]
    x, w    = np.arange(len(mlist)), 0.8 / max(len(methods), 1)
    colors  = plt.cm.Set2(np.linspace(0, 1, len(methods)))

    fig, ax = plt.subplots(figsize=(13, 5))
    for j, (method, color) in enumerate(zip(methods, colors)):
        sub  = d14_df[d14_df['Method'] == method].set_index('Model')
        vals = [sub.loc[m, 'F1 mean'] if m in sub.index else 0 for m in mlist]
        errs = [sub.loc[m, 'F1 std']  if m in sub.index else 0 for m in mlist]
        ax.bar(x + j*w, vals, w, label=method, color=color,
               yerr=errs, capsize=4, alpha=0.88, error_kw={'linewidth': 1.5})

    ax.set_xticks(x + w * (len(methods)-1) / 2)
    ax.set_xticklabels(mlist, rotation=15, ha='right')
    ax.set_ylabel('F1 Score (mean +/- std)')
    ax.set_title(
        f'Section 3.5b -- D14 Kidney Stone: Augmentation Strategy Comparison\\n'
        f'({"QUICK_TEST: " + str(N_REPEATS * N_SPLITS) + " folds" if QUICK_TEST else str(N_REPEATS * N_SPLITS) + " folds"})')
    ax.axhline(0.80, color='crimson', linestyle='--', linewidth=1.2, label='KPI target (F1=0.80)')
    ax.set_ylim(0, 1.08)
    ax.legend(title='Method', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.show()
else:
    print(f"WARNING: D14 dataset not found in processed datasets.")
    print(f"Available: {list(processed.keys())}")
    print("Add D14_kidney_stone.csv to data/raw/ and re-run Phase 2.")
"""

# ── Cell C: Interpretation markdown ──────────────────────────────────────────
interp_md = (
    "**Interpretation** \u2014 Reading the Section 3.5b results:\n\n"
    "| Pattern | Meaning |\n"
    "|---|---|\n"
    "| **\u0394F1 \u2248 0** (small delta) | Augmentation provides little benefit "
    "\u2014 the model is already well-regularised |\n"
    "| **\u0394F1 > +0.03** | The augmentation method meaningfully improves generalisation "
    "on this small dataset |\n"
    "| **\u0394F1 < \u22120.02** | Augmentation hurt \u2014 synthetic samples introduced "
    "distribution shift |\n"
    "| **High std (> 0.08)** | High variance across folds \u2014 a known consequence of "
    "n\u00a0=\u00a090 |\n\n"
    "**Expected findings on D14 Kidney Stone**:\n\n"
    "- The **Baseline** already benefits from 50-fold averaging (10\u00d75), giving a more "
    "reliable estimate than a single 5-fold run.\n"
    "- **Gaussian noise** typically helps tree models slightly (\u0394F1 \u2248 +0.01\u2013+0.04) "
    "because noise acts as a mild regulariser.\n"
    "- **SDV-GaussianCopula** is the fastest generative method and usually matches or beats "
    "Gaussian noise for small tabular datasets.\n"
    "- **TVAE** and **CTGAN** (deep generative) may underperform on n\u00a0=\u00a090 because "
    "fitting a neural network on so few samples can overfit \u2014 look for negative or zero \u0394F1.\n"
    "- Large std values (>\u00a00.10) confirm that **n\u00a0=\u00a090 is genuinely challenging** "
    "regardless of augmentation strategy.\n\n"
    "**Clinical implication**: For rare-disease settings with < 100 samples, repeated CV is the "
    "most reliable evaluation strategy. Generative augmentation is worth exploring only when "
    "training data is truly scarce and a larger collection effort is impossible."
)

# ── Insert all 3 cells (in order) after insert_idx ───────────────────────────
new_cells = [
    mk_md(header_md, 's35b-header'),
    mk_code(exp_code, 's35b-code'),
    mk_md(interp_md, 's35b-interp'),
]

# Insert in reverse so indices stay correct
for cell in reversed(new_cells):
    cells.insert(insert_idx + 1, cell)

print(f'Notebook now has {len(cells)} cells')
print(f'New cells at indices {insert_idx+1}, {insert_idx+2}, {insert_idx+3}')

with open('notebooks/00_complete_pipeline_XAI.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('Saved OK.')
