"""
Full translation of the notebook from French to English.
Uses per-line string replacement on source arrays.
"""
import json, re, os

INPUT  = r"c:/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/notebooks/00_complete_pipeline_XAI_rempli (2).ipynb"
OUTPUT = r"c:/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/notebooks/00_complete_pipeline_XAI_EN.ipynb"

# ---------------------------------------------------------------------------
# Cell-level translations  (cell_id -> list of translated source strings)
# ---------------------------------------------------------------------------
CELL_TRANSLATIONS = {

"s11-context": [
    "## Section 1.1 — Project Context\n",
    "\n",
    "This project is an **extended clinical study** based on Mahajan et al. (2024) — *\u201cA comparative evaluation of machine learning ensemble approaches for disease prediction\u201d* — published in *Health & Technology*.\n",
    "\n",
    "The article benchmarks **15 ensemble variants** on **the same 16 datasets** (Kaggle + UCI) with 6 metrics: accuracy, precision, recall, F1, AUC, AUPRC. Main findings: Stacking (Classical + Multi-Level) outperforms Bagging and Boosting; LogitBoost is the worst performer.\n",
    "\n",
    "**What the article does not do** (our contributions):\n",
    "- No missing-value handling (raw normalised data)\n",
    "- No class balancing (no SMOTE)\n",
    "- Accuracy as the main metric \u2014 not optimised for clinical use (Recall, F1)\n",
    "- No explainability (no XAI)\n",
    "- No demographic fairness audit\n",
    "- No automated deployment\n",
    "\n",
    "We extend this work by adding a **clinically rigorous pipeline**: EnsembleImputer, intra-fold SMOTE, 3-pillar XAI, fairness audit, and Docker + Prefect + FastAPI deployment on the same 16 datasets.",
],

"s12-kpis": [
    "## Section 1.2 \u2014 Business Objectives (BOs) & Data Science Objectives (DSOs)\n",
    "\n",
    "---\n",
    "\n",
    "### BO1 \u2014 Improve Early Disease Diagnosis\n",
    "\n",
    "**Problem**: Chronic diseases (cardiac, diabetes, renal, hepatic, skin) are often diagnosed late, increasing mortality and treatment costs.\n",
    "\n",
    "**Objective**: Identify the best-performing prediction model for each disease category to assist clinicians in early diagnosis.\n",
    "\n",
    "**DSO1**: Train and compare 15 ensemble model variants on 16 disease datasets, optimising F1-score (\u2265 0.80) and AUC-ROC (\u2265 0.85) as clinically relevant metrics.\n",
    "\n",
    "| KPI | Target threshold | Clinical justification |\n",
    "|---|---|---|\n",
    "| F1-score | \u2265 0.80 | Balance between false positives (over-treatment) and false negatives (missed disease) |\n",
    "| AUC-ROC | \u2265 0.85 | Discriminative power across all clinical decision thresholds |\n",
    "| Recall (Sensitivity) | \u2265 0.80 | Priority: do not miss a sick patient (false negative = life-threatening risk) |\n",
    "\n",
    "---\n",
    "\n",
    "### BO2 \u2014 Provide Reliable and Interpretable Predictions to Clinicians\n",
    "\n",
    "**Problem**: A \"black-box\" model with 90% accuracy is unusable in clinical settings \u2014 a doctor cannot justify a medical decision without understanding why the model made it. The Mahajan et al. article does not address this.\n",
    "\n",
    "**Objective**: Produce predictions with clear explanations so the clinician can validate, correct, or reject the model's recommendation.\n",
    "\n",
    "**DSO2**: Apply SHAP and Permutation Importance on the best model per dataset to produce a feature ranking consistent with established medical knowledge.\n",
    "\n",
    "| KPI | Target threshold | Clinical justification |\n",
    "|---|---|---|\n",
    "| Top-3 explanatory features identified | For each prediction | Clinician must understand the \"why\" |\n",
    "| Consistency global / local explanation | \u2265 80% agreement | A contradictory explanation destroys trust |\n",
    "| Alignment with medical knowledge | Clinically validated features ranked first | E.g.: Glucose #1 for diabetes (ADA criterion) |\n",
    "\n",
    "---\n",
    "\n",
    "### BO3 \u2014 Ensure Diagnostic Fairness Regardless of Patient Profile\n",
    "\n",
    "**Problem**: A model trained on historically biased data may under-diagnose certain groups \u2014 with potentially fatal consequences. The Mahajan et al. article conducts no fairness audit.\n",
    "\n",
    "**Objective**: Verify that models predict with the same reliability for all demographic subgroups.\n",
    "\n",
    "**DSO3**: Compute the Disparate Impact and Recall gap between demographic subgroups (gender, age) and automatically raise an alert if the legal threshold (4/5 rule) is violated.\n",
    "\n",
    "| KPI | Target threshold | Clinical justification |\n",
    "|---|---|---|\n",
    "| Disparate Impact (disadvantaged / advantaged group) | \u2265 0.80 | Legal threshold \u2014 4/5 rule (GDPR / AI Act) |\n",
    "| Recall gap between subgroups | < 5% | A larger gap = at-risk patients not detected |\n",
    "| Automatic alert if bias detected | Systematic | Mandatory audit before deployment |\n",
    "\n",
    "---\n",
    "\n",
    "### BO4 \u2014 Enable the Patient to Understand and Act on Their Prediction\n",
    "\n",
    "**Problem**: Telling a patient \"you have a 78% risk of diabetes\" without explanation or recommendation generates neither engagement nor behaviour change. The article does not address actionable recourse.\n",
    "\n",
    "**Objective**: Identify modifiable risk factors and propose concrete recommendations.\n",
    "\n",
    "**DSO4**: For each patient classified as high-risk, generate a minimal counterfactual (via local SHAP and LIME) indicating the smallest change to biological variables sufficient to reverse the prediction.\n",
    "\n",
    "| KPI | Target threshold | Clinical justification |\n",
    "|---|---|---|\n",
    "| Modifiable factors identified per patient | \u2265 1 actionable variable | E.g.: reduce Glucose from 180 \u2192 125 mg/dL |\n",
    "| Recourse generated for high-risk patients | \u2265 90% of cases | Right to explanation (AI Act Art. 13) |\n",
    "| Recommendation stability | Flip rate < 10% under noise \u03c3=5% | Recommendation robust to measurement errors |\n",
    "\n",
    "---\n",
    "\n",
    "### BO5 \u2014 Identify the Best Modelling Strategy per Disease Type\n",
    "\n",
    "**Problem**: The Mahajan et al. (2024) article uses accuracy as the primary evaluation metric and does not account for class imbalance \u2014 which can mask poor performance on the minority class (disease). Across 16 heterogeneous datasets, selecting the right model per category remains an open question under a clinically rigorous evaluation protocol.\n",
    "\n",
    "**Objective**: Determine whether certain ensemble model types (Bagging, Boosting, Stacking) are systematically superior for certain disease categories.\n",
    "\n",
    "**DSO5**: Conduct Friedman tests and paired t-tests on 5-fold cross-validation results to statistically identify (p < 0.05) the optimal model per disease category with our SMOTE + imputation pipeline, and compare with the article results on the same datasets.\n",
    "\n",
    "| KPI | Target threshold | Justification |\n",
    "|---|---|---|\n",
    "| Best model identified per category | Statistical validation (p < 0.05) | Differences due to signal, not chance |\n",
    "| Article protocol vs our pipeline comparison | On the 16 common datasets | Assess impact of SMOTE + imputation on F1 and Recall |\n",
    "| Deployment recommendation produced | For each disease category | Decision guide for hospitals |",
],

"s13-stakeholders": [
    "## Section 1.3 \u2014 Stakeholders & Roles\n",
    "\n",
    "| Stakeholder | Need |\n",
    "|---|---|\n",
    "| **Clinicians / Doctors** | Interpretable predictions to assist diagnosis |\n",
    "| **Patients** | Understand their risk and receive actionable recommendations |\n",
    "| **Hospitals / IT Depts** | Choose the right model to deploy per disease type |\n",
    "| **Regulators (GDPR / AI Act)** | Auditability, fairness, right to explanation |\n",
    "| **Researchers** | Rigorous comparison vs Mahajan et al. (2024) \u2014 same 16 datasets, more clinical protocol |",
],

"s14-ethics": [
    "## Section 1.4 \u2014 Identified Risks\n",
    "\n",
    "| Risk | Impact | Mitigation |\n",
    "|---|---|---|\n",
    "| Performant but demographically biased model | Critical \u2014 under-diagnosed patients | Systematic fairness audit (BO3) |\n",
    "| False negatives on serious diseases | Vital \u2014 patient sent away without treatment | Prioritise Recall optimisation over Precision |\n",
    "| F1 lower than the article on some datasets | Stricter CV protocol (5-fold with SMOTE) | Honesty: our evaluation is more conservative but more reliable |\n",
    "| Explanation inconsistent with clinical knowledge | Loss of physician trust | SHAP validation vs medical knowledge (BO2) |\n",
    "| Overfitting on small datasets (D14: n=90) | Non-generalisable results | 5-fold CV + strictly isolated test set |",
],

"interp-summary": [
    "**Interpretation of results \u2014 summary table**\n",
    "\n",
    "- **16/16 datasets loaded**, ranging from 90 patients (D14 Kidney Stone) to 10,015 (D15 HAM10000), with 4 to 34 features.\n",
    "- **10 out of 16 datasets are flagged as imbalanced** \u2192 F1, Recall and AUPRC are more reliable than accuracy for these datasets.\n",
    "- \u26a0\ufe0f **Loading anomaly: 5 datasets have 0.0% positives** (D7 LiverCancer, D8 EarlyDiabetes, D10 Diabetes2019, D12 CKD_Kaggle, D15 HAM10000). The article (Table 2) nevertheless indicates non-empty positive classes for these datasets (e.g. D8: 320 positives / 520; D12: 150 / 400). The target binarisation does not recognise their positive label (text such as \"Positive\", \"ckd\", \"yes\" or multi-class). Consequence: these 5 datasets obtain F1 = 0 in Section 3.5 \u2014 this is a **data preparation bug**, not a model failure.\n",
    "- \u26a0\ufe0f **D2 Cleveland: 18.2% positives**, whereas the article indicates 165/303 (54.5%). The target variable (`num` 0\u20134) is probably binarised on a single value instead of `num > 0`.\n",
    "- **Missing values**: D7 (33.3%) and D12 (10.5%) are the most affected; D9 shows 0.0% even though it contains physiologically impossible zeros (see Section 2.6).",
],

"interp-class-dist": [
    "**Interpretation of results \u2014 class distribution**\n",
    "\n",
    "- The genuinely imbalanced and correctly loaded datasets are **D2 (18.2%)**, **D6 ILPD (28.6%)**, **D16 (30.6%)**, **D4 (32.1%)** and **D9 (34.9%)**: these benefit most from SMOTE.\n",
    "- D1, D3, D5, D11, D13 and D14 are close to balance (51\u201363%): SMOTE changes little for them, as expected.\n",
    "- The 5 datasets with 0% positives (D7, D8, D10, D12, D15) have **only one class** after binarisation: no model can learn the disease until the target encoding is fixed.",
],

"interp-missing": [
    "**Interpretation of results \u2014 missing values**\n",
    "\n",
    "- **D7 LiverCancer (33.3%)** is the most incomplete dataset, followed by **D12 CKD (10.5%)**: these are the natural targets for the EnsembleImputer (moderate rate, < 50%, so no entire column removed).\n",
    "- All other datasets have less than 0.3% missing cells.\n",
    "- **D9 Pima shows 0.0%** at the pandas level: its missing values are encoded as **zeros** (Glucose, BloodPressure, SkinThickness, Insulin, BMI). They are therefore not seen as missing \u2014 only IQR outlier detection catches some of them (Section 2.7).",
],

"interp-corr": [
    "**Interpretation of results \u2014 correlations (D9 Pima)**\n",
    "\n",
    "| Variable | Correlation with diabetes |\n",
    "|---|---|\n",
    "| Glucose | **0.467** |\n",
    "| BMI | 0.293 |\n",
    "| Age | 0.238 |\n",
    "| Pregnancies | 0.222 |\n",
    "| Pedigree | 0.174 |\n",
    "| Insulin | 0.131 |\n",
    "| SkinThickness | 0.075 |\n",
    "| BloodPressure | 0.065 |\n",
    "\n",
    "- **Glucose is by far the strongest predictor** (r = 0.47), followed by BMI and Age: consistent with clinical diagnostic criteria (blood glucose) and known risk factors (obesity, age).\n",
    "- These 3 variables rank top in SHAP, Permutation and Gini explanations in Section 3.7: the importance learned by the model agrees with the descriptive statistics.\n",
    "- Insulin, SkinThickness and BloodPressure are weakly correlated, partly because their zeros (missing values) blur the relationship.",
],

"interp-stats": [
    "**Interpretation of results \u2014 descriptive statistics**\n",
    "\n",
    "- **D9 Pima**: the minimum is **0** for Glucose, BloodPressure, SkinThickness, Insulin and BMI \u2014 biologically impossible values.\n",
    "- For **SkinThickness and Insulin, even the 25th percentile is 0**: at least one quarter of patients have a missing value on these two columns.\n",
    "- Insulin is very dispersed (mean 79.8; std 115.2; max 846): highly skewed distribution, difficult to impute.\n",
    "- **D1 Heart**: `cholesterol` and `resting bp s` also have a minimum of **0**, equally impossible \u2014 same problem of zeros encoding missing values.\n",
    "- \u27a1\ufe0f **Recommended action**: replace zeros with `NaN` for these columns **before** the EnsembleImputer, so they are treated as missing rather than merely as outliers.",
],

"interp-imputer": [
    "**Interpretation of results \u2014 EnsembleImputer (D9 Pima)**\n",
    "\n",
    "| Column | Treated | Consensus (ML) | Fallback (median) |\n",
    "|---|---|---|---|\n",
    "| BloodPressure | 45 | 36 | 9 |\n",
    "| Insulin | 34 | 3 | 31 |\n",
    "| Pedigree | 29 | 4 | 25 |\n",
    "| BMI | 19 | 11 | 8 |\n",
    "| Age | 9 | 4 | 5 |\n",
    "| Glucose | 5 | 5 | 0 |\n",
    "| Pregnancies | 4 | 2 | 2 |\n",
    "| SkinThickness | 1 | 0 | 1 |\n",
    "| **Total** | **146** | **65 (44.5%)** | **81 (55.5%)** |\n",
    "\n",
    "- The 4 models (KNN, ANN, RF, GB) agree (CoV \u2264 10%) for **44.5%** of values: the ML prediction is then retained. For the remaining 55.5%, falling back to the median avoids injecting an uncertain prediction.\n",
    "- Consensus is strong for **Glucose (5/5)** and **BloodPressure (36/45)**, variables well explained by the others; it is weak for **Insulin (3/34)** and **Pedigree (4/25)**, variables that are poorly predictable from other features.\n",
    "- All treated values come from **IQR outlier detection** (0 missing values detected): the zeros in Insulin and SkinThickness (several hundred in the standard Pima dataset: approximately 374 and 227) are not treated as missing (see Section 2.6).\n",
    "- After imputation, **5 columns retain residual anomalies**, handled by the safety net SimpleImputer.",
],

"interp-smote": [
    "**Interpretation of results \u2014 SMOTE before / after**\n",
    "\n",
    "- After SMOTE, each training fold is balanced to 50/50; validation and test sets are **never resampled** and retain the real prevalence.\n",
    "- The effect is visible on imbalanced datasets (D2, D4); on datasets close to 50% (D1, D3, D5), SMOTE changes almost nothing \u2014 this is the expected behaviour.",
],

"interp-split-data": [
    "**Interpretation of results \u2014 60/20/20 split (D9)**\n",
    "\n",
    "| Set | Patients | % positives |\n",
    "|---|---|---|\n",
    "| Train (original) | 460 | 34.8% |\n",
    "| Train (after SMOTE) | 600 | 50.0% |\n",
    "| Validation | 154 | 35.1% |\n",
    "| Test (held-out) | 154 | 35.1% |\n",
    "\n",
    "- SMOTE created **140 synthetic diabetic patients** (160 \u2192 300 positives) to balance training.\n",
    "- Validation and test retain the natural prevalence (~35%): the measured scores correspond to what the model would encounter in a clinical setting.\n",
    "- Stratification maintains the same proportion of diabetic patients across all three sets.",
],

"interp-models": [
    "**Interpretation of results \u2014 model registry**\n",
    "\n",
    "- The **15 variants** from Mahajan et al. (2024) are properly defined: 6 Bagging (Classical Bagging, Decision Tree, Random Forest, Extra Trees, Dagging, Random Subspace), 6 Boosting (Classical Boosting, AdaBoost, CatBoost, XGBoost, LightGBM, LogitBoost) and 3 Stacking (Classical, Two-Level, Multi-Level).\n",
    "- XGBoost, LightGBM and CatBoost are available (\"OK\" in Section 2.0): no variant was excluded. The comparison with the article therefore covers exactly the same 15 algorithms.",
],

"interp-eval-log": [
    "**Interpretation of results \u2014 D9 evaluation (5-fold CV + SMOTE)**\n",
    "\n",
    "- All 15 models were evaluated and **logged to MLflow** (experiment `ensemble_disease`).\n",
    "- F1 scores range from **0.559 (Decision Tree)** to **0.692 (CatBoost)**; AUC from **0.655** to **0.828 (Dagging)**.\n",
    "- **No model reaches the KPI F1 \u2265 0.80** on D9. However, several models exceed AUC \u2265 0.80: they rank patients well by risk level, but the default decision threshold (0.5) is not optimal for F1.",
],

"interp-d9-results": [
    "**Interpretation of results \u2014 D9 results table**\n",
    "\n",
    "- The **boosting models dominate the top of the rankings** (4 of the top 5). Unlike the article, **the three Stacking models are at the bottom** (ranks 11, 12 and 14): their Recall is low (0.56\u20130.60), they poorly detect diabetic patients.\n",
    "- **Dagging achieves the best AUC (0.828)** despite a lower F1 (0.663): it ranks patients well by risk level but the threshold of 0.5 is poorly calibrated for it.",
],

"interp-barcharts": [
    "**Interpretation of results \u2014 F1 and AUC charts (D9)**\n",
    "\n",
    "- **No F1 bar exceeds the KPI line of 0.80**: BO1 is not achieved on D9.\n",
    "- The gap between AUC (\u2248 0.80\u20130.83) and F1 (\u2248 0.62\u20130.69) shows that the **decision threshold** is the main lever: lowering the threshold (e.g. 0.35\u20130.40) would increase Recall and likely F1. This is a simple and low-cost improvement path.\n",
    "- D9 Pima is a notoriously difficult dataset (few features, zeros masking missing values): the article itself does not exceed 0.80 F1 on it.",
],

"interp-split-results": [
    "**Interpretation of results \u2014 final test on the held-out set (D9)**\n",
    "\n",
    "| Model | Val F1 | Test F1 | Gap | Test AUC | Test Accuracy |\n",
    "|---|---|---|---|---|---|\n",
    "| **Random Forest** | 0.685 | **0.661** | \u22122.4 pp | **0.813** | **0.760** |\n",
    "| AdaBoost | 0.733 | 0.638 | \u22129.5 pp | 0.808 | 0.727 |\n",
    "| Extra Trees | 0.684 | 0.630 | \u22125.4 pp | 0.797 | 0.740 |\n",
    "| Multi-Level Stacking | 0.580 | 0.515 | \u22126.5 pp | 0.732 | 0.695 |\n",
    "\n",
    "- **Random Forest generalises best**: validation \u2192 test gap of only 2.4 pp and best test scores. It is the most reliable model for deployment on D9.\n",
    "- **AdaBoost over-fits**: the best validation F1 (0.733) but a drop of 9.5 pp on the test.\n",
    "- **Multi-Level Stacking is the worst** (test F1 0.515, AUC 0.732): with 460 training patients, stacking two levels adds variance without gain.",
],

"interp-multidataset": [
    "**Interpretation of results \u2014 generalisation across 16 datasets (F1, CV + SMOTE)**\n",
    "\n",
    "| Datasets | Best model | F1 | Note |\n",
    "|---|---|---|---|\n",
    "| D1, D3, D13, D14, D16 | XGBoost / AdaBoost / Extra Trees | \u2265 0.80 | KPI BO1 achieved |\n",
    "| D2, D4, D5, D6, D9, D11 | Various | 0.51\u20130.79 | KPI not achieved |\n",
    "| D7, D8, D10, D12, D15 | \u2014 | 0.000 | Incorrectly encoded target |\n",
    "\n",
    "- On the **11 correctly loaded datasets, the KPI F1 \u2265 0.80 is achieved on 5** (D1, D3, D13, D14, D16): cardiac (2 out of 4), kidney (2 out of 2 valid) and skin (1 out of 1 valid).\n",
    "- **No model wins everywhere**: XGBoost/LightGBM dominate on cardiac and retinopathy, AdaBoost on the most imbalanced datasets (D2, D6, D9), bagging/stacking on kidney and dermatology. Model selection must therefore be done **per disease** (BO5).\n",
    "- **Liver is the hardest category** (D6 ILPD: max F1 0.511), consistent with the article (max F1 74% on D6).\n",
    "- The 5 zero rows and the D2 row stem from the target encoding issue (Section 2.1): once fixed, these datasets will need to be re-evaluated.",
],

"interp-s35b": [
    "**Interpretation of results \u2014 Section 3.5b (D14 Kidney Stone, n = 90)**\n",
    "\n",
    "\u26a0\ufe0f This run was executed in **quick-test mode** (`QUICK_TEST = True`: 2 repetitions \u00d7 5 folds = 10 folds) and **SDV was not installed**: method 3 (GaussianCopula / TVAE / CTGAN) was not executed.\n",
    "\n",
    "| Model | Baseline (repeated CV) | + Gaussian noise | \u0394F1 |\n",
    "|---|---|---|---|\n",
    "| AdaBoost | **0.825 \u00b1 0.080** | 0.780 \u00b1 0.081 | \u22120.045 |\n",
    "| Random Forest | 0.815 \u00b1 0.104 | 0.775 \u00b1 0.093 | \u22120.040 |\n",
    "| Extra Trees | 0.802 \u00b1 0.072 | 0.819 \u00b1 0.084 | +0.017 |\n",
    "| XGBoost | 0.789 \u00b1 0.108 | **0.824 \u00b1 0.095** | +0.035 |\n",
    "| LightGBM | 0.787 \u00b1 0.083 | 0.817 \u00b1 0.066 | +0.030 |\n",
    "\n",
    "- **Baseline**: 4 out of 5 models are around or above F1 = 0.80; best is AdaBoost (0.825). AUC values are high (0.87\u20130.89).\n",
    "- **Gaussian noise has a mixed effect**: it helps gradient boosting models and Extra Trees (+0.017 to +0.035) but degrades AdaBoost and Random Forest (\u22120.04).\n",
    "- **Standard deviations (0.07\u20130.11) are larger than the differences between methods**: no difference is significant with 10 folds. This is exactly the variance problem expected with 90 patients.\n",
    "- **Conclusion**: on D14, the priority is a **reliable evaluation** (repeated CV) rather than augmentation. Next steps: rerun with `QUICK_TEST = False` (10 \u00d7 5 = 50 folds) and `pip install sdv` to test method 3.",
],

"interp-friedman": [
    "**Interpretation of results \u2014 Friedman test (D9, 15 models)**\n",
    "\n",
    "- **\u03c7\u00b2 = 29.88; p = 0.0079 < 0.05** \u2192 H\u2080 rejected: the 15 models are **not equivalent**, at least one differs significantly.\n",
    "- Ranking by mean F1: **CatBoost (0.692)** > Classical Boosting (0.666) > Dagging (0.663) > AdaBoost (0.658) > Random Forest (0.650) \u2026 > Multi-Level Stacking (0.591) > Decision Tree (0.559).\n",
    "- This test validates the \"statistical significance\" aspect of **DSO5** on D9. It does not say *which* pairs differ: a post-hoc test (Nemenyi) would be needed to assert that CatBoost beats a specific model.",
],

"interp-ttest": [
    "**Interpretation of results \u2014 paired t-tests**\n",
    "\n",
    "| Comparison | t | p | Conclusion |\n",
    "|---|---|---|---|\n",
    "| Multi-Level vs Classical Stacking | \u22122.09 | 0.105 | **Not significant** |\n",
    "| Our Multi-Level vs article (0.72) | \u22125.36 | 0.006 | Article significantly better |\n",
    "\n",
    "- **The two stackings are not distinguished** (p = 0.105); the negative sign even indicates Multi-Level is slightly worse (F1 0.591 vs 0.622). The hypothesis \"multi-level stacking is the best\" from the article **is not confirmed** on D9 with our protocol.\n",
    "- **Comparison with the article**: our 5 fold scores are compared to a **single published value** (0.72). This is in reality a one-sample test, not a paired test. Moreover, the article's F1 is very close to its accuracy, suggesting a **weighted average over both classes**, while our F1 covers only the positive class. This result must therefore be read with caution: it does not compare exactly the same quantity.",
],

"interp-pval-viz": [
    "**Interpretation of results \u2014 p-value and t charts**\n",
    "\n",
    "- Only one of the two stacking comparisons is significant: the one against the published article value (bar below \u03b1 = 0.05). The internal comparison Multi-Level vs Classical remains above the threshold.\n",
    "- With only 5 folds (4 degrees of freedom), the critical t is high (\u00b1 2.78): only large and consistent differences are detectable. A repeated CV (10 \u00d7 5) would increase the power of the tests.",
],

"interp-rf-accuracy": [
    "**Interpretation of results** \u2014 the Random Forest used for all explainability reaches **75.3% accuracy** on the D9 test set (154 patients), consistent with CV (74.3%). The 8 Pima variables serve as the basis for the SHAP, LIME, PDP and ICE analyses that follow.",
],

"interp-shap-global": [
    "**Interpretation of results \u2014 global SHAP (D9)**\n",
    "\n",
    "- **Glucose is the most influential variable**: high blood glucose (red points) strongly pushes towards diabetes (SHAP up to \u2248 +0.3), low blood glucose (blue) protects (\u2248 \u22120.3).\n",
    "- **BMI** then **Age** follow: obesity and age increase risk, as expected clinically.\n",
    "- Insulin and SkinThickness have little influence: their numerous zeros (missing values) make them poorly informative.\n",
    "- \u27a1\ufe0f The model relies on **plausible medical signals** (KPI BO2 \"alignment with medical knowledge\": \u2705).",
],

"interp-permutation": [
    "**Interpretation of results \u2014 Permutation Importance (D9)**\n",
    "\n",
    "- Shuffling **Glucose** drops F1 by approximately **0.15**, **BMI** by approximately **0.08**, **Age** by approximately **0.06**; other variables have an effect \u2264 0.02.\n",
    "- **SkinThickness** has a slightly negative importance: shuffling it does not damage the model, it contributes nothing (or even noise).\n",
    "- The **top-3 is identical to SHAP** (Glucose > BMI > Age): importance is not an artefact of the explanation method.",
],

"interp-pdp": [
    "**Interpretation of results \u2014 Partial Dependence Plots (D9)**\n",
    "\n",
    "- **Glucose**: mean diabetes probability rises from approximately **0.19 at 80 mg/dL** to approximately **0.71 beyond 165 mg/dL**, with a clear rise between 140 and 165 mg/dL \u2014 a zone corresponding to clinical hyperglycaemia thresholds.\n",
    "- **BMI**: step-function effect \u2014 approximately **0.23 below 26**, then **\u2248 0.43\u20130.46 beyond 30** (obesity threshold), then a plateau.\n",
    "- Both curves rise monotonically: the model has learned **clinically coherent relationships**.",
],

"interp-shap-dep": [
    "**Interpretation of results \u2014 SHAP Dependence Glucose \u00d7 BMI**\n",
    "\n",
    "- The contribution of Glucose grows **almost linearly** with blood glucose (\u2248 \u22120.3 at 60\u201380 mg/dL, \u2248 +0.3 beyond 160 mg/dL).\n",
    "- The colours (BMI) are mixed at each glucose level: **no clear Glucose \u00d7 BMI interaction** visible in this model. The two factors act mostly in an additive fashion.\n",
    "- No cluster of points at Glucose = 0 appears in the test set: the few glucose zeros were handled by the EnsembleImputer.",
],

"interp-gini": [
    "**Interpretation of results \u2014 Gini (D9)**\n",
    "\n",
    "- Gini ranking: **Glucose (\u2248 0.26) > BMI (\u2248 0.17) > Age (\u2248 0.14)** > Pedigree > BloodPressure > Pregnancies > SkinThickness > Insulin.\n",
    "- **All three methods (SHAP, Permutation, Gini) give exactly the same top-3** \u2192 100% agreement on the first 3 variables, well beyond the 80% BO2 objective.\n",
    "- Ranks 4\u20135 differ by method (Pedigree or BloodPressure): these are low-effect variables for which methods are naturally less stable.",
],

"interp-patient-select": [
    "**Interpretation of results \u2014 selected patients**\n",
    "\n",
    "- **Patient #3**: truly **diabetic**, but P(diabetes) = **37.5%** \u2192 classified as healthy: this is a **false negative**.\n",
    "- **Patient #0**: truly **healthy**, but P(diabetes) = **73.0%** \u2192 classified as diabetic: this is a **false positive**.\n",
    "- SHAP base value: **0.50** (model mean after SMOTE).\n",
    "- The cell picks the first patient of each true class, without checking that the prediction is correct. The result is nonetheless instructive: local explainability shows **why the model is wrong** on these two cases. To illustrate correct predictions, one would need to filter on `y_pred == y_true`.",
],

"interp-waterfall-d": [
    "**Interpretation of results \u2014 SHAP Waterfall, patient #3 (diabetic, classified healthy)**\n",
    "\n",
    "- **BMI = 27.4 \u2192 \u22120.169**: low BMI is the main protective factor \u2014 it alone accounts for most of the drop from 0.50 to 0.375.\n",
    "- Glucose 114 adds only +0.023: a glycaemia of 114 mg/dL is close to the normal range; the model does not classify it as alarming.\n",
    "- For the clinician: despite 7 pregnancies and a Pedigree of 0.73, the **combination of normal BMI and glycaemia in the near-normal range** produces a low risk estimate. This false negative should trigger a clinical re-examination (HbA1c).",
],

"interp-waterfall-h": [
    "**Interpretation of results \u2014 SHAP Waterfall, patient #0 (healthy, classified diabetic)**\n",
    "\n",
    "- **Glucose = 159 mg/dL \u2192 +0.26**: this is almost solely the cause of the false alarm (0.50 \u2192 0.73).\n",
    "- BMI 27.4 (\u22120.11) protects; Age 40 (+0.08) and 7 pregnancies (+0.04) add a little risk.\n",
    "- Comparison of both patients: **same BMI (27.4), same number of pregnancies (7)**; the difference in prediction comes mainly from **blood glucose (159 vs 114)**. The model relies heavily on Glucose: a single elevated blood glucose reading is enough to trigger an alert.",
],

"interp-lime": [
    "**Interpretation of results \u2014 LIME, patient #3**\n",
    "\n",
    "| Condition | Effect on risk |\n",
    "|---|---|\n",
    "| BMI \u2264 27.6 | **\u22120.215** |\n",
    "| 99 < Glucose \u2264 117 | \u22120.085 |\n",
    "| 29 < Age \u2264 40 | +0.071 |\n",
    "| Pedigree > 0.59 | +0.071 |\n",
    "| BloodPressure \u2264 64 | \u22120.052 |\n",
    "| Pregnancies > 6 | +0.034 |\n",
    "\n",
    "- **LIME and SHAP agree**: BMI is the first factor and reduces risk, Glucose comes next in the same direction, Age / Pedigree / Pregnancies push towards diabetes.\n",
    "- Both methods share **3 of their top 4 variables** (BMI, Glucose, Age), with the same direction of effect: **consistent** explanation (KPI BO2).",
],

"interp-ice": [
    "**Interpretation of results \u2014 ICE + PDP (Glucose)**\n",
    "\n",
    "- The red line (mean) goes from approximately **0.18 at 80 mg/dL** to approximately **0.71 beyond 165 mg/dL**. It crosses **0.5 around 145 mg/dL**, with two clear rises (around 125\u2013130 and 150\u2013160 mg/dL), then a plateau.\n",
    "- The blue lines (individual patients) almost all rise with blood glucose, but **at very different levels**: some patients are already above 0.6 at 80 mg/dL (other high risk factors), others remain below 0.4 even at 180 mg/dL.\n",
    "- \u27a1\ufe0f The effect of glucose is **homogeneous in direction** but **heterogeneous in intensity**: a single glucose threshold is not enough to classify patients, hence the value of a multivariate model.",
],

"interp-shap-heart": [
    "**Interpretation of results \u2014 SHAP on D1 Heart (protected attributes in red)**\n",
    "\n",
    "- The most important variables are **clinical**: **ST slope (\u2248 0.15)**, chest pain type (\u2248 0.12), exercise angina (\u2248 0.07), oldpeak (\u2248 0.06).\n",
    "- **sex is 5th out of 11** (\u2248 0.055) and **age is 7th** (\u2248 0.035): protected attributes do not dominate, but sex weighs as much as oldpeak. The model is therefore partly sex-dependent \u2192 the subgroup audit (next cell) is justified.",
],

"interp-fairness": [
    "**Interpretation of results \u2014 fairness audit (D1 Heart, test set, global accuracy 0.912)**\n",
    "\n",
    "| Group | Patients | Precision | Recall | F1 |\n",
    "|---|---|---|---|---|\n",
    "| Male | 189 | 0.936 | 0.887 | 0.911 |\n",
    "| Female | 49 | **1.000** | **0.909** | **0.952** |\n",
    "| **Gap (F \u2212 M)** | | +0.064 | **+0.022** | +0.041 |\n",
    "\n",
    "- **Women are better detected than men**: Recall 0.909 vs 0.887. The Recall gap (**2.2 pp**) is **below the 5% KPI BO3 threshold** \u2192 **no alert**.\n",
    "- \u26a0\ufe0f The text *\"Recall(Female) << Recall(Male) \u2192 harmful bias\"* displayed by the cell is **hard-coded** and **contradicts the figures**: it should not be taken at face value. It should be replaced by a computed conclusion (e.g. `if abs(r_f - r_m) > 0.05: alert`).\n",
    "- **Limitations**: only **49 women** (21% of the test set), so estimates are unstable. **Disparate Impact** and age-based audit are computed in cell 9.2b below.",
],

"fairness-di-interp": [
    "**Conclusion for BO3**\n",
    "- The audit mechanism works: it computes DI and Recall and **triggers alerts automatically**.\n",
    "- With different prevalences between groups, the raw DI (demographic parity) is not suitable alone: it must be read alongside the ratio of real rates, and the focus should primarily be on the Recall gap.\n",
    "- Status: **age bias detected** before deployment \u2014 exactly the role of BO3 \u2014 but fairness is not yet guaranteed until the correction is applied.",
],

"interp-sex-shap": [
    "**Interpretation of results \u2014 SHAP by sex**\n",
    "\n",
    "- \"Male\" panel: **ST slope** is variable #1, chest pain type #2, exercise angina #3. The model's reasoning is primarily clinical.\n",
    "- \"Female\" panel: **ST slope** remains #1, but **sex moves to 2nd position** (ahead of chest pain type). Among women, the sex attribute therefore weighs more in the decision than in the global population (5th).\n",
    "- This is not a performance bias (see the audit table), but it is a **point of vigilance**: the model uses sex as a shortcut. To be monitored after correcting the chart and on a larger female sample.",
],

"interp-patient-info": [
    "**Interpretation of results \u2014 clinical report for patient #3**\n",
    "\n",
    "- Ground truth: **diabetic**; prediction: **healthy** (37.5%) \u2192 false negative.\n",
    "- Values: Glucose 114, BMI 27.4, Age 34, **7 pregnancies**, **Pedigree 0.73**, Insulin = 0 and SkinThickness = 0 (missing values not measured).\n",
    "- For the physician, this report signals a **borderline case**: two measurements are missing and family risk factors are high. A probability of 37.5% in a patient with family history justifies a check (HbA1c, fasting blood glucose) rather than exclusion.",
],

"interp-counterfactual": [
    "**Interpretation of results \u2014 counterfactual analysis (patient #3)**\n",
    "\n",
    "| Change (towards 25th percentile) | New probability | Effect | Modifiable? |\n",
    "|---|---|---|---|\n",
    "| **Glucose 114 \u2192 99 mg/dL** | **29.5%** | **\u22128.0 pp** | \u2705 yes |\n",
    "| Pregnancies 7 \u2192 1 | 31.5% | \u22126.0 pp | \u274c no |\n",
    "| Pedigree 0.73 \u2192 0.24 | 35.0% | \u22122.5 pp | \u274c no |\n",
    "| BMI 27.4 \u2192 27.5 | 38.5% | +1.0 pp | \u2014 |\n",
    "| Age 34 \u2192 24 | 38.0% | +0.5 pp | \u274c no |\n",
    "\n",
    "- **Glucose is the only modifiable lever with high impact**: bringing blood glucose to 99 mg/dL reduces the estimated risk by 8 points (KPI BO4 \"\u2265 1 actionable variable\": \u2705 for this patient).\n",
    "- Limitations relative to DSO4:\n",
    "  - this patient is already predicted \"healthy\": there is **no prediction flip** to achieve. DSO4 targets patients **predicted high-risk** (P > 0.5);\n",
    "  - the method tests **one variable at a time**, fixed at the 25th percentile: this is not a minimal counterfactual;\n",
    "  - the analysis covers **one patient only**: the KPI \"recourse for \u2265 90% of high-risk patients\" is not yet measured.\n",
    "- To do: loop over all test patients with P > 0.5 and count the share for which a modifiable variable brings P below 0.5.",
],

"s310b-recours-bo4": [
    "## Section 3.10b \u2014 Actionable Recourse for ALL High-Risk Patients\n",
    "\n",
    "**KPI BO4 / DSO4** \u2014 Systematic measurement on the full test set (D9-Pima):\n",
    "\n",
    "| KPI | Target |\n",
    "|---|---|\n",
    "| KPI 1: \u2265 1 useful modifiable variable identified | 100% of high-risk patients |\n",
    "| KPI 2: recourse found (P drops below 0.5) | \u2265 90% of cases |\n",
    "\n",
    "*Modifiable variables*: Glucose, BMI, BloodPressure  \u2014  *Excluded*: Age, Pregnancies, DiabetesPedigreeFunction",
],

"interp-force": [
    "**Interpretation of results \u2014 SHAP force plot**\n",
    "\n",
    "- The interactive render does not appear (SHAP JavaScript not loaded), but the values are in the output: **base 0.50 \u2192 output 0.375**, with BMI (\u22120.169) as the main protective factor and Age (+0.045), Pregnancies (+0.036), Pedigree (+0.023) as risk factors.\n",
    "- These values are **identical to the SHAP waterfall** and **consistent with LIME**: three concordant views of the same decision.",
],

"interp-pred-stability": [
    "**Interpretation of results \u2014 prediction stability under noise (RF, D9)**\n",
    "\n",
    "| Noise (% of std) | 0% | 1% | 5% | 10% | 20% | 30% |\n",
    "|---|---|---|---|---|---|---|\n",
    "| Predictions changed | 0% | 0% | **1%** | **9%** | 10% | 11% |\n",
    "\n",
    "- Up to **10% noise**, fewer than 10% of predictions change: the Random Forest is **robust to realistic measurement errors**.\n",
    "- At **\u03c3 = 5%** (the BO4 KPI threshold), only **1%** of predictions flip, well below the 10% limit.\n",
    "- The curve stabilises around 10\u201311% beyond 10% noise: only patients close to the decision boundary change class.",
],

"interp-explanation-stab": [
    "**Interpretation of results \u2014 explanation stability**\n",
    "\n",
    "- **Spearman r = 1.00** between the original SHAP ranking and the one obtained with 5% noise: the variable ordering is **perfectly preserved**.\n",
    "- The explanations provided to the clinician therefore do not depend on small measurement errors: a prerequisite for trust in BO2.",
],

"interp-robustness": [
    "**Interpretation of results \u2014 Random Forest vs Decision Tree**\n",
    "\n",
    "| Model | 5% noise | 10% noise | 20% noise |\n",
    "|---|---|---|---|\n",
    "| Random Forest | 2% | 7% | 5% |\n",
    "| Decision Tree | 5% | 12% | 9% |\n",
    "\n",
    "- Random Forest is consistently more robust than Decision Tree across all noise levels: **ensemble averaging reduces sensitivity to perturbations**.\n",
    "- At 10% noise, the Decision Tree already exceeds the 10% flip-rate threshold \u2014 it would not be safe to deploy in a noisy clinical environment.",
],

"s51-comparison": [
    "## Section 5.1 \u2014 Comparison vs Mahajan et al. (2024) <a id='s51'></a>\n",
    "\n",
    "Mahajan et al. (2024) evaluate the **same 15 variants** on the **same 16 datasets** with **6 metrics** (accuracy, precision, recall, F1, AUC, AUPRC \u2014 Tables 3 to 13 of the article), after normalisation and hyperparameter tuning via GridSearchCV. They do not describe missing-value treatment and do not balance classes.\n",
    "\n",
    "The table below compares the **published accuracy** (Table 3, D9) with ours (5-fold CV + SMOTE + EnsembleImputer). The interpretation that follows extends the comparison to the other 5 metrics from the article.",
],

"interp-comparison": [
    "**Interpretation of results \u2014 comparison with the article on D9**\n",
    "\n",
    "**Accuracy (table above)**: mean gap **\u22120.8 pp**, **8 models out of 15 improved**.\n",
    "- Largest gains: Classical Stacking (+3.3), CatBoost (+1.6), XGBoost (+1.4), Random Subspace (+1.3).\n",
    "- Largest drops: Two-Level Stacking (\u22125.8), Decision Tree (\u22125.6), LogitBoost (\u22124.8), AdaBoost (\u22123.2).\n",
    "\n",
    "**Comparison on the 6 article metrics** (Tables 3, 7, 9, 11 and 13 of the article, D9, mean over 15 models):\n",
    "\n",
    "| Metric | Mean gap (us \u2212 article) | Models improved | Best article | Our best |\n",
    "|---|---|---|---|---|\n",
    "| Accuracy | \u22120.8 pp | 8/15 | 0.80 (Two-Level) | 0.766 (CatBoost) |\n",
    "| Recall | \u22125.8 pp | 3/15 | 0.80 (Two-Level) | 0.754 (CatBoost) |\n",
    "| F1 | \u22126.6 pp | 2/15 | 0.80 (Two-Level) | 0.692 (CatBoost) |\n",
    "| **AUC** | **+5.6 pp** | **13/15** | 0.81 (Two-Level) | **0.828 (Dagging)** |\n",
    "| **AUPRC** | **+7.8 pp** | **13/15** | 0.65 (Classical St.) | **0.717 (Dagging)** |\n",
    "\n",
    "- **Our pipeline clearly wins on threshold-independent metrics** (AUC, AUPRC), for almost all models: SMOTE + EnsembleImputer improve the **ability to rank patients by risk level**, especially on the minority class (AUPRC).\n",
    "- **It loses on F1 and Recall.** Two likely reasons:\n",
    "  1. **F1 definition**: in the article, F1, precision and recall are almost equal to accuracy for D9, suggesting a weighted average over both classes (`classification_report`). Our F1 covers only the \"diabetic\" class, which is harder: the two values are not directly comparable;\n",
    "  2. **Protocol**: our scores are averages over 5 folds with the real test prevalence, whereas the article reports a score on a test set after GridSearchCV.\n",
    "- \u27a1\ufe0f The goal \"improvement \u2265 +2 pp of accuracy\" from the old version of BO1 is **not achieved**; the measurable added value on D9 is the **gain in AUC and AUPRC**.",
],

"interp-segmentation": [
    "**Interpretation of results \u2014 segmentation by disease category**\n",
    "\n",
    "| Category | Recommended model | F1 (\u00b1 std) | AUC |\n",
    "|---|---|---|---|\n",
    "| Kidney | Classical Stacking | 0.994 \u00b1 0.008 | 1.000 |\n",
    "| Diabetes | Classical Stacking | 0.955 \u00b1 0.010 | 0.977 |\n",
    "| Liver | LogitBoost | 0.826 \u00b1 0.014 | 0.685 |\n",
    "| Heart | Two-Level Stacking | 0.808 \u00b1 0.070 | 0.908 |\n",
    "\n",
    "- **No model wins everywhere**: recommendation must be made per disease, validating the BO5 approach.\n",
    "- On the API data, **Stacking wins 3 out of 4 categories**, consistent with the article; on the notebook datasets with SMOTE, bagging and boosting dominate instead.\n",
    "- **Liver**: high F1 (0.826) but **low AUC (0.685)** \u2014 the model mostly predicts the majority class and discriminates poorly. This is not a deployable model as-is.\n",
    "- The two sources do not use the same datasets or the same protocol (with/without SMOTE): they should not be mixed in the same results table.",
],

"interp-sig-article": [
    "**Interpretation of results \u2014 our best model vs the article best**\n",
    "\n",
    "- **t = \u22125.08; p = 0.0071**: the published article value (Two-Level Stacking, 0.80) is significantly above our 5 fold scores for Multi-Level Stacking.\n",
    "- This test compares 5 values to **a constant** (one-sample test) and compares our worst stacking against the article's best model: it is unfavourable by construction. Our best model (CatBoost, accuracy 0.766) also remains below 0.80.\n",
    "- \u27a1\ufe0f Honest conclusion: **on D9, our pipeline does not improve the article's accuracy or F1**; it improves AUC and AUPRC (Section 5.1) and adds explainability, fairness and deployment, all absent from the article.",
],

"s53-kpi": [
    "## Section 5.3 \u2014 KPI Summary <a id='s53'></a>\n",
    "\n",
    "Final verification of the 5 Business Objectives defined in Section 1.2, with actual results from this run.\n",
    "\n",
    "| BO | KPI (Section 1.2) | Threshold | Result obtained | Status |\n",
    "|---|---|---|---|---|\n",
    "| **BO1** Early diagnosis | F1 / AUC / Recall of best model | \u2265 0.80 / \u2265 0.85 / \u2265 0.80 | **D9**: F1 0.692, AUC 0.822, Recall 0.754 (CatBoost). **16 datasets**: F1 \u2265 0.80 on **5 of the 11** valid datasets (D1, D3, D13, D14, D16). **API**: F1 \u2265 0.80 on 4/4 categories, AUC \u2265 0.85 on 3/4 | \u26a0\ufe0f Partial |\n",
    "| **BO2** Interpretable predictions | Top-3 features per prediction / global-local consistency / medical alignment | For each prediction / \u2265 80% / clinical variables first | Top-3 **identical** for SHAP, Permutation and Gini (Glucose > BMI > Age) = 100%; SHAP and LIME concordant on patient #3; Glucose #1 | \u2705 Achieved |\n",
    "| **BO3** Fairness | Disparate Impact / Recall gap / alert | \u2265 0.80 / < 5% / systematic | **Sex**: DI 0.354 (\u2248 prevalence ratio 0.369), Recall gap 2.2 pp \u2713. **Age**: DI 0.655 (ratio 0.692), Recall gap **10.4 pp** \u2717. Alerts triggered automatically | \u26a0\ufe0f Bias detected (age) |\n",
    "| **BO4** Actionable recourse | Modifiable variable / recourse for \u2265 90% / flip rate | \u2265 1 / \u2265 90% / < 10% at \u03c3 = 5% | Glucose identified (\u22128 pp) for 1 patient; flip rate **1% at \u03c3 = 5%**; recourse rate for high-risk patients **not measured** | \u26a0\ufe0f Partial |\n",
    "| **BO5** Strategy by disease | Significance / article comparison / recommendation | p < 0.05 / 16 datasets / per category | Friedman **p = 0.0079** (D9); article comparison on D9 (6 metrics); recommendations for **4 categories** (API) and 5 categories (heatmap) | \u26a0\ufe0f Partial |\n",
    "\n",
    "**Summary reading**\n",
    "- **1 objective achieved (BO2)**, 4 partially achieved. No objective is a complete failure: mechanisms are in place, but some measurements are missing or cover only one dataset.\n",
    "- **BO1**: performance is excellent on kidney, heart (D1, D3) and dermatology, but **D9 Pima remains below thresholds** and 5 datasets are not evaluable (incorrectly encoded target).\n",
    "- **BO3**: the audit works and detected an **age-related Recall bias** (10.4 pp); the sex-related gap is small (2.2 pp). Fairness will be guaranteed after correcting the age bias.\n",
    "- **BO4, BO5** would move to \"achieved\" with limited additions: counterfactual for all high-risk patients, article comparison on 16 datasets after encoding correction.",
],

"s54-limitations": [
    "## Section 5.4 \u2014 Limitations & Future Work <a id='s54'></a>\n",
    "\n",
    "**Limitations observed in this run**\n",
    "\n",
    "| Limitation | Impact | Proposed correction |\n",
    "|---|---|---|\n",
    "| **Incorrectly binarised target** for D7, D8, D10, D12, D15 (0% positives) and D2 (18.2% instead of 54.5%) | 6 non-evaluable or distorted datasets; F1 = 0 in the heatmap | Adapt binarisation to each label (`yes`, `Positive`, `ckd`, `num > 0`, malignant class for HAM10000) |\n",
    "| **Zeros not recoded as NaN** (D9: Glucose, Insulin, SkinThickness, BMI, BloodPressure; D1: cholesterol) | EnsembleImputer only handles IQR outliers | `X[cols] = X[cols].replace(0, np.nan)` before imputation |\n",
    "| **Decision threshold fixed at 0.5** | F1 / Recall underestimated while AUC is good | Optimise threshold on validation set (maximise F1 or Recall \u2265 0.80) |\n",
    "| **Section 3.5b in quick mode, SDV absent** | 10 folds instead of 50; method 3 not tested | `QUICK_TEST = False` and `pip install sdv` |\n",
    "| **MLflow only contains D9** | BO5 segmentation incomplete | Also log Section 3.5 runs |\n",
    "| **Age-related Recall bias** (10.4 pp); fairness conclusion of cell 9.2 hard-coded | Patients under 54 years less well detected; misleading message | Age-specific threshold or `sample_weight` for young sick patients; conclusion generated from the figures |\n",
    "| **Empty SHAP \"Male\" chart** | Sex comparison incomplete | `plt.sca(ax)` before `shap.summary_plot` |\n",
    "| **Counterfactual on 1 patient, 1 variable** | KPI \"\u2265 90% of cases\" not measured | Loop over patients with P > 0.5, search for smallest modification |\n",
    "| Only 49 women in the audit | Unstable fairness estimate | CV-based audit, confidence intervals |\n",
    "| EnsembleImputer slow (4 models per column) | Time cost | Parallelisation, or restrict to columns with > 1% anomalies |\n",
    "\n",
    "**Future work**\n",
    "1. Fix target encoding then **rerun the full benchmark on 16 datasets**, comparing the 6 metrics with the article dataset by dataset.\n",
    "2. **Probability calibration** (Platt / isotonic) and **clinical threshold optimisation**.\n",
    "3. **Intersectional fairness audit** (sex \u00d7 age) with Equalized Odds.\n",
    "4. Prospective validation with clinicians.",
],

"s55-conclusions": [
    "## Section 5.5 \u2014 Final Conclusions <a id='s55'></a>\n",
    "\n",
    "### Key Results\n",
    "\n",
    "1. **The 15 article variants are reproduced** on the same datasets, with a stricter protocol: stratified 5-fold CV, SMOTE only in training folds, isolated test, MLflow tracking.\n",
    "\n",
    "2. **On D9 Pima, CatBoost is the best model** (F1 0.692, AUC 0.822, Recall 0.754), and differences between models are **significant** (Friedman, p = 0.0079). On the isolated test set, **Random Forest generalises best** (F1 0.661, gap of only 2.4 pp).\n",
    "\n",
    "3. **Multi-level stacking does not confirm its superiority** on D9: 14th out of 15 in CV, and F1 0.515 on the test. It is not significantly different from classical stacking (p = 0.105).\n",
    "\n",
    "4. **Against the article, our pipeline gains on AUC (+5.6 pp) and AUPRC (+7.8 pp)** for 13 out of 15 models, but loses on F1 and Recall \u2014 partly because the two F1 values are not computed the same way.\n",
    "\n",
    "5. **Across all valid datasets, F1 \u2265 0.80 is achieved on 5 of the 11** (cardiac D1 and D3, kidney D13 and D14, dermatology D16). No model wins everywhere: recommendation must be made **per disease**. Liver remains the hardest category.\n",
    "\n",
    "6. **Explainability is consistent and clinically plausible**: SHAP, Permutation and Gini give the same top-3 (Glucose > BMI > Age); SHAP and LIME explain model errors concordantly; the SHAP ranking is perfectly stable under noise (Spearman r = 1.00).\n",
    "\n",
    "7. **The fairness audit detects an age-related bias**: on D1, Recall is 0.822 for patients under 54 vs 0.926 for older patients (gap 10.4 pp > 5 pp). For sex, the Recall gap is small (2.2 pp) and the low Disparate Impact (0.354) is explained by the prevalence difference (real ratio 0.369).\n",
    "\n",
    "8. **The model is robust**: 1% of predictions changed at 5% noise, 7% for the forest vs 12% for a single tree at 10%.\n",
    "\n",
    "9. **The pipeline is automated and deployable**: Docker Compose, Prefect, MLflow and an API exposing a recommended model for 4 categories.\n",
    "\n",
    "### Contribution vs Mahajan et al. (2024)\n",
    "\n",
    "| Dimension | Mahajan et al. (2024) | This work |\n",
    "|---|---|---|\n",
    "| Datasets / models / metrics | 16 / 15 / 6 | Same 16 / 15 / 6, with std per fold |\n",
    "| Missing values | Not described | EnsembleImputer (consensus KNN + ANN + RF + GB) |\n",
    "| Class imbalance | Not handled (limitation cited by the article) | SMOTE in training folds |\n",
    "| Statistical tests | Test on number of wins | Friedman + t-tests on folds |\n",
    "| Explainability | None (cited in outlook) | SHAP, LIME, PDP, ICE, Permutation, Gini |\n",
    "| Fairness | None (cited in outlook) | Audit by sex and age (DI + Recall, alerts) |\n",
    "| Robustness | Not evaluated | Stability under noise, stability of explanations |\n",
    "| Deployment | None | Docker + Prefect + MLflow + API |\n",
    "\n",
    "> This project shows that a useful clinical model is not judged solely by its score: it must be explained, audited, robust and reproducible. The next priority steps are fixing target encoding, recoding zeros as missing values, and optimising the decision threshold.",
],

"interp-api-recommandations": [
    "**Interpretation of results \u2014 recommendations exposed by the API**\n",
    "\n",
    "| Category | Recommended model | F1 (\u00b1 std) | AUC | KPI BO1 (F1 \u2265 0.80 / AUC \u2265 0.85) |\n",
    "|---|---|---|---|---|\n",
    "| Kidney | Classical Stacking | 0.994 \u00b1 0.008 | 1.000 | \u2705 / \u2705 |\n",
    "| Diabetes | Classical Stacking | 0.955 \u00b1 0.010 | 0.977 | \u2705 / \u2705 |\n",
    "| Liver | LogitBoost | 0.826 \u00b1 0.014 | 0.685 | \u2705 / \u274c |\n",
    "| Heart | Two-Level Stacking | 0.808 \u00b1 0.070 | 0.908 | \u2705 / \u2705 |\n",
    "\n",
    "- These scores come from the **API protocol** (`benchmark_models`, 5-fold CV **without SMOTE**) on the **application datasets**, not on D9: they are not directly comparable to Sections 3.4\u20133.5 results.\n",
    "- **3 out of 4 categories meet both BO1 thresholds**; **Liver** exceeds the F1 target but with an **AUC of 0.685**, indicating a model that discriminates poorly (F1 inflated by the majority class). For Liver, the API should display a warning or use a different selection criterion (AUC or AUPRC).\n",
    "- **Stacking** is recommended for 3 out of 4 categories, consistent with the article's main conclusion.\n",
    "- The heart std (\u00b1 0.070) is the highest: the recommendation is less stable across folds.",
],

}  # end CELL_TRANSLATIONS

# ---------------------------------------------------------------------------
# Code-comment translations (applied line-by-line to code cells)
# ---------------------------------------------------------------------------
CODE_COMMENT_MAP = {
    # section markers / task descriptions
    "# =============================================================\n": "# =============================================================\n",
    "# PHASE 2 — Dataset Registry (all 16 datasets from article)\n": "# PHASE 2 \u2014 Dataset Registry (all 16 datasets from article)\n",
    "# \u2014\u2014 HEART DISEASE \u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\n": "# \u2014\u2014 HEART DISEASE \u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\n",
    "# Chargement et préparation des données": "# Data loading and preparation",
    "# Pr\u00e9traitement": "# Preprocessing",
    "# Normalisation avec StandardScaler": "# Normalisation with StandardScaler",
    "# SMOTE appliqu\u00e9 uniquement dans les folds d'entra\u00eenement": "# SMOTE applied only in training folds",
    "# S\u00e9paration des donn\u00e9es": "# Data splitting",
    "# D\u00e9finition des mod\u00e8les": "# Model definitions",
    "# Enregistrement MLflow": "# MLflow logging",
    "# Calcul des m\u00e9triques": "# Metrics computation",
    "# Validation crois\u00e9e": "# Cross-validation",
    "# G\u00e9n\u00e9ralisation": "# Generalisation",
    "# Tests statistiques": "# Statistical tests",
    "# XAI globale": "# Global XAI",
    "# XAI locale": "# Local XAI",
    "# \u00c9quit\u00e9": "# Fairness",
    "# Recours": "# Recourse",
    "# Robustesse": "# Robustness",
    "# D\u00e9ploiement": "# Deployment",
    "# Comparaison": "# Comparison",
    "# Segmentation": "# Segmentation",
    "# Conclusions": "# Conclusions",
    "# Visualisation": "# Visualisation",
    "# Configuration": "# Configuration",
    "# Initialisation": "# Initialisation",
    "# Affichage des r\u00e9sultats": "# Display results",
    "# Chargement": "# Loading",
    "# Cr\u00e9ation": "# Creation",
    "# Calcul": "# Computation",
    "# V\u00e9rification": "# Verification",
    "# Entra\u00eenement": "# Training",
    "# Pr\u00e9diction": "# Prediction",
    "# \u00c9valuation": "# Evaluation",
    "# Param\u00e8tres": "# Parameters",
    "# R\u00e9sultats": "# Results",
    "# Modèle": "# Model",
    "# Jeu de test": "# Test set",
    "# Jeu d'entra\u00eenement": "# Training set",
    "# Jeu de validation": "# Validation set",
}

def translate_comment_line(line):
    """Translate a single code comment line (starting with #)."""
    stripped = line.lstrip()
    if not stripped.startswith('#'):
        return line
    leading = line[:len(line) - len(stripped)]
    # Apply comment map
    for fr, en in CODE_COMMENT_MAP.items():
        if stripped == fr or stripped == fr.rstrip('\n'):
            return leading + en
    # Simple substring replacements for common French fragments in comments
    comment = stripped
    replacements = [
        ("Pr\u00e9paration", "Preparation"),
        ("pr\u00e9paration", "preparation"),
        ("Chargement", "Loading"),
        ("chargement", "loading"),
        ("Visualisation", "Visualisation"),
        ("visualisation", "visualisation"),
        ("Configuration", "Configuration"),
        ("configuration", "configuration"),
        ("Initialisation", "Initialisation"),
        ("initialisation", "initialisation"),
        ("Entra\u00eenement", "Training"),
        ("entra\u00eenement", "training"),
        ("Pr\u00e9diction", "Prediction"),
        ("pr\u00e9diction", "prediction"),
        ("\u00c9valuation", "Evaluation"),
        ("\u00e9valuation", "evaluation"),
        ("Param\u00e8tres", "Parameters"),
        ("param\u00e8tres", "parameters"),
        ("R\u00e9sultats", "Results"),
        ("r\u00e9sultats", "results"),
        ("D\u00e9finition", "Definition"),
        ("d\u00e9finition", "definition"),
        ("Calcul", "Computation"),
        ("calcul", "computation"),
        ("Affichage", "Display"),
        ("affichage", "display"),
        ("Validation", "Validation"),
        ("validation", "validation"),
        ("Cr\u00e9ation", "Creation"),
        ("cr\u00e9ation", "creation"),
        ("V\u00e9rification", "Verification"),
        ("v\u00e9rification", "verification"),
        ("S\u00e9lection", "Selection"),
        ("s\u00e9lection", "selection"),
        ("Comparaison", "Comparison"),
        ("comparaison", "comparison"),
        ("Normalisation", "Normalisation"),
        ("normalisation", "normalisation"),
        ("G\u00e9n\u00e9ralisation", "Generalisation"),
        ("g\u00e9n\u00e9ralisation", "generalisation"),
        ("modèle", "model"),
        ("Modèle", "Model"),
        ("données", "data"),
        ("Données", "Data"),
        ("résultats", "results"),
        ("Résultats", "Results"),
        ("métriques", "metrics"),
        ("Métriques", "Metrics"),
        ("features", "features"),
        ("Features", "Features"),
        ("dataset", "dataset"),
        ("Dataset", "Dataset"),
        ("valeurs manquantes", "missing values"),
        ("Valeurs manquantes", "Missing values"),
        ("équité", "fairness"),
        ("Équité", "Fairness"),
        ("robustesse", "robustness"),
        ("Robustesse", "Robustness"),
        ("déploiement", "deployment"),
        ("Déploiement", "Deployment"),
        ("recours", "recourse"),
        ("Recours", "Recourse"),
        ("biais", "bias"),
        ("Biais", "Bias"),
        ("entraînement", "training"),
        ("Entraînement", "Training"),
    ]
    for fr, en in replacements:
        comment = comment.replace(fr, en)
    return leading + comment


def translate_notebook(input_path, output_path):
    print(f"Loading: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    cells = nb['cells']
    print(f"Total cells: {len(cells)}")
    changed = 0

    for i, cell in enumerate(cells):
        cell_id = cell.get('id', '')
        cell_type = cell.get('cell_type', '')
        source = cell.get('source', [])

        if cell_type == 'markdown':
            if cell_id in CELL_TRANSLATIONS:
                new_source = CELL_TRANSLATIONS[cell_id]
                cells[i]['source'] = new_source
                changed += 1
            # else keep as-is (already English or no translation needed)

        elif cell_type == 'code':
            new_source = []
            modified = False
            for line in source:
                stripped = line.lstrip()
                if stripped.startswith('#'):
                    new_line = translate_comment_line(line)
                    new_source.append(new_line)
                    if new_line != line:
                        modified = True
                else:
                    new_source.append(line)
            if modified:
                cells[i]['source'] = new_source
                changed += 1

    print(f"Cells modified: {changed}")
    print(f"Writing: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("Done.")

if __name__ == '__main__':
    translate_notebook(INPUT, OUTPUT)
