import json

NOTEBOOK_PATH = r"c:/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/notebooks/00_complete_pipeline_XAI_rempli (2).ipynb"

TRANSLATIONS = {
"s11-context": [
"## Section 1.1 \u2014 Project Context\n",
"\n",
"This project is a **clinical extension** of Mahajan et al. (2024) \u2014 *\"A comparative evaluation of machine learning ensemble approaches for disease prediction\"* \u2014 published in *Health & Technology*.\n",
"\n",
"The article benchmarks **15 ensemble variants** on **the same 16 datasets** (Kaggle + UCI) with 6 metrics: accuracy, precision, recall, F1, AUC, AUPRC. Its conclusions: Stacking (Classical + Multi-Level) outperforms Bagging and Boosting; LogitBoost is the worst performer.\n",
"\n",
"**What the article does not do** (our contributions):\n",
"- No handling of missing values (raw normalised data)\n",
"- No class balancing (no SMOTE)\n",
"- Accuracy as the main metric \u2014 not optimised for clinical use (Recall, F1)\n",
"- No explainability (no XAI)\n",
"- No demographic fairness audit\n",
"- No automated deployment\n",
"\n",
"We extend this work by adding a **clinically rigorous pipeline**: EnsembleImputer, intra-fold SMOTE, XAI 3 pillars, fairness audit and Docker + Prefect + FastAPI deployment on the same 16 datasets."
],

"s12-kpis": [
"## Section 1.2 \u2014 Business Objectives (BOs) & Data Science Objectives (DSOs)\n",
"\n",
"---\n",
"\n",
"### BO1 \u2014 Improve Early Disease Diagnosis\n",
"\n",
"**Problem**: Chronic diseases (cardiac, diabetes, renal, hepatic, skin) are often diagnosed too late, increasing mortality and treatment costs.\n",
"\n",
"**Objective**: Identify the best-performing prediction model for each disease category to assist clinicians in early diagnosis.\n",
"\n",
"**DSO1**: Train and compare 15 ensemble model variants on 16 disease datasets, optimising F1-score (\u2265 0.80) and AUC-ROC (\u2265 0.85) as clinically relevant metrics.\n",
"\n",
"| KPI | Target threshold | Clinical justification |\n",
"|---|---|---|\n",
"| F1-score | \u2265 0.80 | Balance between false positives (overtreatment) and false negatives (missed disease) |\n",
"| AUC-ROC | \u2265 0.85 | Discriminative power at all clinical decision thresholds |\n",
"| Recall (Sensitivity) | \u2265 0.80 | Priority: do not miss a sick patient (false negative = vital risk) |\n",
"\n",
"---\n",
"\n",
"### BO2 \u2014 Provide Reliable and Interpretable Predictions to Clinicians\n",
"\n",
"**Problem**: A \"black box\" model with 90% accuracy is unusable in clinical practice \u2014 a doctor cannot justify a medical decision without understanding why the model made it. Mahajan et al.'s article does not address this.\n",
"\n",
"**Objective**: Produce predictions accompanied by clear explanations so that the clinician can validate, correct, or reject the model's recommendation.\n",
"\n",
"**DSO2**: Apply SHAP and Permutation Importance on the best model per dataset to produce an explanatory feature ranking consistent with established medical knowledge.\n",
"\n",
"| KPI | Target threshold | Clinical justification |\n",
"|---|---|---|\n",
"| Top-3 explanatory features identified | For each prediction | Clinician must understand the \"why\" |\n",
"| Global / local explanation consistency | \u2265 80% agreement | A contradictory explanation destroys trust |\n",
"| Alignment with medical knowledge | Clinically validated features at the top | E.g.: Glucose #1 for diabetes (ADA criterion) |\n",
"\n",
"---\n",
"\n",
"### BO3 \u2014 Guarantee Diagnostic Fairness Regardless of Patient Profile\n",
"\n",
"**Problem**: A model trained on historically biased data may under-diagnose certain groups \u2014 with potentially fatal consequences. Mahajan et al. conduct no fairness audit.\n",
"\n",
"**Objective**: Verify that models predict with equal reliability for all demographic subgroups.\n",
"\n",
"**DSO3**: Calculate Disparate Impact and Recall gap between demographic subgroups (gender, age) and generate an automatic alert if the legal threshold (4/5 rule) is violated.\n",
"\n",
"| KPI | Target threshold | Clinical justification |\n",
"|---|---|---|\n",
"| Disparate Impact (disadvantaged / privileged group) | \u2265 0.80 | Legal threshold \u2014 4/5 rule (GDPR / AI Act) |\n",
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
"**DSO4**: Generate for each patient classified as high-risk a minimal counterfactual (via local SHAP and LIME) indicating the smallest modification of biological variables sufficient to reverse the prediction.\n",
"\n",
"| KPI | Target threshold | Clinical justification |\n",
"|---|---|---|\n",
"| Modifiable factors identified per patient | \u2265 1 actionable variable | E.g.: reduce Glucose from 180 \u2192 125 mg/dL |\n",
"| Recourse generated for high-risk patients | \u2265 90% of cases | Right to explanation (AI Act Art. 13) |\n",
"| Recommendation stability | Flip rate < 10% under noise \u03c3=5% | Recommendation robust to measurement errors |\n",
"\n",
"---\n",
"\n",
"### BO5 \u2014 Identify the Best Modelling Strategy by Disease Type\n",
"\n",
"**Problem**: Mahajan et al. (2024) use accuracy as the main metric and do not account for class imbalance \u2014 which can mask poor performance on the minority class (disease). Across 16 heterogeneous datasets, choosing the right model per category remains an open question under a clinically rigorous evaluation protocol.\n",
"\n",
"**Objective**: Produce a clinical recommendation table: for each disease category, which ensemble model to deploy with SMOTE + EnsembleImputer, and at what decision threshold.\n",
"\n",
"**DSO5**: Conduct Friedman tests and paired t-tests on 5-fold cross-validation results to statistically identify (p < 0.05) the optimal model per disease category with our SMOTE + imputation pipeline, and compare with the article's results on the same datasets.\n",
"\n",
"| KPI | Target threshold | Justification |\n",
"|---|---|---|\n",
"| Best model identified per category | Statistical validation (p < 0.05) | Differences due to signal, not chance |\n",
"| Article protocol vs our pipeline comparison | On the 16 common datasets | Assess impact of SMOTE + imputation on F1 and Recall |\n",
"| Deployment recommendation produced | For each disease category | Decision guide for hospitals |"
],

"s13-stakeholders": [
"## Section 1.3 \u2014 Stakeholders\n",
"\n",
"| Stakeholder | Need |\n",
"|---|---|\n",
"| **Clinicians / Doctors** | Interpretable predictions to assist diagnosis |\n",
"| **Patients** | Understand their risk and receive actionable recommendations |\n",
"| **Hospitals / IT Departments** | Choose the right model to deploy per disease type |\n",
"| **Regulators (GDPR / AI Act)** | Auditability, fairness, right to explanation |\n",
"| **Researchers** | Rigorous comparison vs Mahajan et al. (2024) \u2014 same 16 datasets, more clinical protocol |"
],

"s14-ethics": [
"## Section 1.4 \u2014 Identified Risks\n",
"\n",
"| Risk | Impact | Mitigation |\n",
"|---|---|---|\n",
"| Performant but demographically biased model | Critical \u2014 under-diagnosed patients | Systematic fairness audit (BO3) |\n",
"| False negatives on serious diseases | Vital \u2014 patient discharged without treatment | Recall optimisation as priority over Precision |\n",
"| F1 lower than the article on some datasets | Stricter CV protocol (5-fold with SMOTE) | Honesty: our evaluation is more conservative but more reliable |\n",
"| Explanation inconsistent with clinical knowledge | Loss of physician confidence | SHAP validation vs medical knowledge (BO2) |\n",
"| Overfitting on small datasets (D14: n=90) | Non-generalisable results | 5-fold CV + strictly isolated test set |"
],

"interp-summary": [
"**Interpretation of obtained results \u2014 summary table**\n",
"\n",
"- **16/16 datasets loaded**, from 90 patients (D14 Kidney Stone) to 10,015 (D15 HAM10000), from 4 to 34 features.\n",
"- **10 out of 16 datasets are flagged as imbalanced** \u2192 F1, Recall and AUPRC are more reliable than accuracy for these datasets.\n",
"- \u26a0\ufe0f **Loading anomaly: 5 datasets have 0.0% positives** (D7 LiverCancer, D8 EarlyDiabetes, D10 Diabetes2019, D12 CKD_Kaggle, D15 HAM10000). The article (Table 2) nonetheless indicates non-empty positive classes for these datasets (e.g. D8: 320 positives / 520; D12: 150 / 400). The target binarisation does not recognise their positive label (text such as \"Positive\", \"ckd\", \"yes\" or multiple classes). Consequence: these 5 datasets achieve F1 = 0 in Section 3.5 \u2014 this is a **data preparation bug**, not a model failure.\n",
"- \u26a0\ufe0f **D2 Cleveland: 18.2% positives**, while the article reports 165 / 303 (54.5%). The target variable (`num` 0\u20134) is probably binarised on a single value instead of `num > 0`.\n",
"- **Missing values**: D7 (33.3%) and D12 (10.5%) are the most affected; D9 shows 0.0% while it contains physiologically impossible zeros (see Section 2.6)."
],

"interp-class-dist": [
"**Interpretation of obtained results \u2014 class distribution**\n",
"\n",
"- The genuinely imbalanced and correctly loaded datasets are **D2 (18.2%)**, **D6 ILPD (28.6%)**, **D16 (30.6%)**, **D4 (32.1%)** and **D9 (34.9%)**: these benefit most from SMOTE.\n",
"- D1, D3, D5, D11, D13 and D14 are close to balance (51\u201363%): SMOTE makes little difference there, which is expected.\n",
"- The 5 datasets with 0% positives (D7, D8, D10, D12, D15) have **only one class** after binarisation: no model can learn the disease until the target encoding is corrected."
],

"interp-missing": [
"**Interpretation of obtained results \u2014 missing values**\n",
"\n",
"- **D7 LiverCancer (33.3%)** is the most incomplete dataset, followed by **D12 CKD (10.5%)**: these are the natural targets for the EnsembleImputer (moderate rate, < 50%, so no entire column removed).\n",
"- The other datasets have fewer than 0.3% empty cells.\n",
"- **D9 Pima shows 0.0%** at the pandas level: its missing values are encoded as **zeros** (Glucose, BloodPressure, SkinThickness, Insulin, BMI). They are therefore not seen as missing \u2014 only the IQR outlier detection catches some of them (Section 2.7)."
],

"interp-corr": [
"**Interpretation of obtained results \u2014 correlations (D9 Pima)**\n",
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
"- **Glucose is by far the strongest predictor** (r = 0.47), followed by BMI and Age: this is consistent with clinical diagnostic criteria (blood glucose) and known risk factors (obesity, age).\n",
"- These 3 variables appear at the top of SHAP, Permutation and Gini explanations in Section 3.7: the importance learned by the model agrees with the descriptive statistics.\n",
"- Insulin, SkinThickness and BloodPressure are weakly correlated, partly because their zeros (missing values) obscure the relationship."
],

"interp-stats": [
"**Interpretation of obtained results \u2014 descriptive statistics**\n",
"\n",
"- **D9 Pima**: the minimum is **0** for Glucose, BloodPressure, SkinThickness, Insulin and BMI \u2014 biologically impossible values.\n",
"- For **SkinThickness and Insulin, even the 25th percentile is 0**: at least a quarter of patients have a missing value on these two columns.\n",
"- Insulin is highly dispersed (mean 79.8; standard deviation 115.2; max 846): very skewed distribution, difficult to impute.\n",
"- **D1 Heart**: `cholesterol` and `resting bp s` also have a minimum of **0**, equally impossible \u2014 the same problem of zeros encoding missing values.\n",
"- \u27a1\ufe0f **Recommended action**: replace zeros with `NaN` for these columns **before** the EnsembleImputer, so they are treated as missing rather than just as outliers."
],

"interp-imputer": [
"**Interpretation of obtained results \u2014 EnsembleImputer (D9 Pima)**\n",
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
"- The 4 models (KNN, ANN, RF, GB) agree (CoV \u2264 10%) for **44.5%** of the values: the ML prediction is then used. For the remaining 55.5%, the fallback to the median avoids injecting an uncertain prediction.\n",
"- Consensus is strong on **Glucose (5/5)** and **BloodPressure (36/45)**, variables well explained by the others; it is weak on **Insulin (3/34)** and **Pedigree (4/25)**, variables that are poorly predictable from the other features.\n",
"- All treated values come from **IQR outlier detection** (0 missing values detected): the zeros in Insulin and SkinThickness (several hundreds in the standard Pima dataset: approximately 374 and 227) are not treated as missing (see Section 2.6).\n",
"- After imputation, **5 columns retain residual anomalies**, handled by the SimpleImputer safety net."
],

"interp-smote": [
"**Interpretation of obtained results \u2014 SMOTE before / after**\n",
"\n",
"- After SMOTE, each training fold is balanced to 50 / 50; validation and test sets are **never resampled** and retain the real prevalence.\n",
"- The effect is visible on imbalanced datasets (D2, D4); on datasets close to 50% (D1, D3, D5), SMOTE changes almost nothing \u2014 this is the expected behaviour."
],

"interp-split-data": [
"**Interpretation of obtained results \u2014 60 / 20 / 20 split (D9)**\n",
"\n",
"| Set | Patients | % positives |\n",
"|---|---|---|\n",
"| Train (original) | 460 | 34.8% |\n",
"| Train (after SMOTE) | 600 | 50.0% |\n",
"| Validation | 154 | 35.1% |\n",
"| Test (held-out) | 154 | 35.1% |\n",
"\n",
"- SMOTE created **140 synthetic diabetic patients** (160 \u2192 300 positives) to balance the training.\n",
"- Validation and test preserve the natural prevalence (~35%): the measured scores correspond to what the model would encounter in clinical practice.\n",
"- Stratification maintains the same proportion of diabetics in all three sets."
],

"interp-models": [
"**Interpretation of obtained results \u2014 model registry**\n",
"\n",
"- The **15 variants** from Mahajan et al. (2024) are well defined: 6 Bagging (Classical Bagging, Decision Tree, Random Forest, Extra Trees, Dagging, Random Subspace), 6 Boosting (Classical Boosting, AdaBoost, CatBoost, XGBoost, LightGBM, LogitBoost) and 3 Stacking (Classical, Two-Level, Multi-Level).\n",
"- XGBoost, LightGBM and CatBoost are available (\u00abOK\u00bb in Section 2.0): no variant has been excluded. The comparison with the article therefore covers exactly the same 15 algorithms."
],

"interp-eval-log": [
"**Interpretation of obtained results \u2014 D9 evaluation (CV 5-fold + SMOTE)**\n",
"\n",
"- The 15 models were evaluated and **logged to MLflow** (experiment `ensemble_disease`).\n",
"- F1 scores range from **0.559 (Decision Tree)** to **0.692 (CatBoost)**; AUC from **0.655** to **0.828 (Dagging)**.\n",
"- **No model meets the KPI F1 \u2265 0.80** on D9. However, several models exceed AUC \u2265 0.80: they rank patients well by risk level, but the default decision threshold (0.5) is not optimal for F1."
],

"interp-d9-results": [
"**Interpretation of obtained results \u2014 D9 results table**\n",
"\n",
"| Rank | Model | Accuracy | Recall | F1 | AUC | AUPRC |\n",
"|---|---|---|---|---|---|---|\n",
"| 1 | **CatBoost** | 0.766 | **0.754** | **0.692** | 0.822 | 0.677 |\n",
"| 2 | Classical Boosting | 0.751 | 0.713 | 0.666 | 0.815 | 0.681 |\n",
"| 3 | Dagging | 0.747 | 0.705 | 0.663 | **0.828** | **0.717** |\n",
"| 4 | AdaBoost | 0.738 | 0.720 | 0.658 | 0.815 | 0.698 |\n",
"| 5 | Random Forest | 0.743 | 0.683 | 0.650 | 0.808 | 0.648 |\n",
"| 14 | Multi-Level Stacking | 0.732 | 0.560 | 0.591 | 0.798 | 0.632 |\n",
"| 15 | Decision Tree | 0.674 | 0.589 | 0.559 | 0.655 | 0.460 |\n",
"\n",
"- **CatBoost is the best model on D9** for accuracy, Recall and F1; **Dagging** is best on AUC and AUPRC.\n",
"- **Boosting models dominate the top of the ranking** (4 of the top 5). Unlike the article, **all three Stacking models are at the bottom** (ranks 11, 12 and 14): their Recall is low (0.56\u20130.60), they poorly detect diabetics.\n",
"- The **Decision Tree** alone is last on all metrics: it confirms the value of ensemble methods.\n",
"- CatBoost's Recall (0.754) remains below the clinical KPI of 0.80: approximately 1 in 4 diabetics is not detected."
],

"interp-barcharts": [
"**Interpretation of obtained results \u2014 F1 and AUC charts (D9)**\n",
"\n",
"- **No F1 bar exceeds the KPI line of 0.80**: BO1 is not achieved on D9.\n",
"- The gap between AUC (\u2248 0.80\u20130.83) and F1 (\u2248 0.62\u20130.69) shows that the **decision threshold** is the main lever: lowering the threshold (e.g. 0.35\u20130.40) would increase Recall and likely F1. This is a simple and low-cost improvement avenue.\n",
"- D9 Pima is a notoriously difficult dataset (few features, zeros masking missing values): even the article does not exceed F1 of 0.80 on it."
],

"interp-split-results": [
"**Interpretation of obtained results \u2014 final test on the held-out set (D9)**\n",
"\n",
"| Model | Validation F1 | Test F1 | Gap | Test AUC | Test Accuracy |\n",
"|---|---|---|---|---|---|\n",
"| **Random Forest** | 0.685 | **0.661** | \u22122.4 pp | **0.813** | **0.760** |\n",
"| AdaBoost | 0.733 | 0.638 | \u22129.5 pp | 0.808 | 0.727 |\n",
"| Extra Trees | 0.684 | 0.630 | \u22125.4 pp | 0.797 | 0.740 |\n",
"| Multi-Level Stacking | 0.580 | 0.515 | \u22126.5 pp | 0.732 | 0.695 |\n",
"\n",
"- **Random Forest generalises best**: validation \u2192 test gap of only 2.4 pp and best scores on the test set. It is the most reliable model for deployment on D9.\n",
"- **AdaBoost overfits**: the best validation F1 (0.733) but a drop of 9.5 pp on the test.\n",
"- **Multi-Level Stacking is the worst** (test F1 0.515, AUC 0.732): with 460 training patients, stacking two model levels adds variance without gain."
],

"interp-multidataset": [
"**Interpretation of obtained results \u2014 generalisation across 16 datasets (F1, CV + SMOTE)**\n",
"\n",
"| Dataset | Best model (among 7) | F1 | KPI \u2265 0.80 |\n",
"|---|---|---|---|\n",
"| D1 Heart | Classical Stacking | 0.930 | \u2705 |\n",
"| D3 Heart Disease | XGBoost / LightGBM | 1.000 | \u2705 |\n",
"| D13 CKD v2 | Extra Trees / Classical Stacking | 0.998 | \u2705 |\n",
"| D16 Dermatology | RF / Stacking | 0.996 | \u2705 |\n",
"| D14 Kidney Stone | LightGBM | 0.817 | \u2705 |\n",
"| D5 Liver Disorders | Extra Trees | 0.768 | \u274c |\n",
"| D4 Heart Failure | XGBoost | 0.743 | \u274c |\n",
"| D11 Diabetic Retinopathy | XGBoost | 0.696 | \u274c |\n",
"| D9 Diabetes Pima | AdaBoost | 0.658 | \u274c |\n",
"| D6 ILPD | AdaBoost | 0.511 | \u274c |\n",
"| D2 Cleveland | AdaBoost | 0.210 | \u274c (target to check) |\n",
"| D7, D8, D10, D12, D15 | \u2014 | 0.000 | target badly encoded |\n",
"\n",
"- Out of **11 correctly loaded datasets, the KPI F1 \u2265 0.80 is achieved on 5** (D1, D3, D13, D14, D16): heart (2 out of 4), kidney (2 out of 2 valid) and skin (1 out of 1 valid).\n",
"- **No model wins everywhere**: XGBoost/LightGBM dominate on heart and retinopathy, AdaBoost on the most imbalanced datasets (D2, D6, D9), bagging/stacking on kidney and dermatology. The model choice must therefore be made **per disease** (BO5).\n",
"- **Liver is the most difficult category** (D6 ILPD: max F1 0.511), consistent with the article (max F1 74% on D6).\n",
"- The 5 rows at 0.000 and the D2 row come from the target encoding problem (Section 2.1): once corrected, these datasets will need to be re-evaluated."
],

"s35b-interp": [
"**Interpretation of obtained results \u2014 Section 3.5b (D14 Kidney Stone, n = 90)**\n",
"\n",
"\u26a0\ufe0f This run was executed in **quick test mode** (`QUICK_TEST = True`: 2 repetitions \u00d7 5 folds = 10 folds) and **SDV was not installed**: method 3 (GaussianCopula / TVAE / CTGAN) was not executed.\n",
"\n",
"| Model | Baseline (Repeated CV) | + Gaussian noise | \u0394F1 |\n",
"|---|---|---|---|\n",
"| AdaBoost | **0.825 \u00b1 0.080** | 0.780 \u00b1 0.081 | \u22120.045 |\n",
"| Random Forest | 0.815 \u00b1 0.104 | 0.775 \u00b1 0.093 | \u22120.040 |\n",
"| Extra Trees | 0.802 \u00b1 0.072 | 0.819 \u00b1 0.084 | +0.017 |\n",
"| XGBoost | 0.789 \u00b1 0.108 | **0.824 \u00b1 0.095** | +0.035 |\n",
"| LightGBM | 0.787 \u00b1 0.083 | 0.817 \u00b1 0.066 | +0.030 |\n",
"\n",
"- **Baseline**: 4 out of 5 models are around or above F1 = 0.80; the best is AdaBoost (0.825). AUCs are high (0.87\u20130.89).\n",
"- **Gaussian noise has a mixed effect**: it helps gradient boosting and Extra Trees (+0.017 to +0.035) but degrades AdaBoost and Random Forest (\u22120.04).\n",
"- **Standard deviations (0.07\u20130.11) are larger than differences between methods**: no difference is significant with 10 folds. This is exactly the expected variance problem with 90 patients.\n",
"- **Conclusion**: on D14, the priority is **reliable evaluation** (repeated CV) rather than augmentation. Next steps: rerun with `QUICK_TEST = False` (10 \u00d7 5 = 50 folds) and `pip install sdv` to test method 3."
],

"interp-friedman": [
"**Interpretation of obtained results \u2014 Friedman test (D9, 15 models)**\n",
"\n",
"- **\u03c7\u00b2 = 29.88; p = 0.0079 < 0.05** \u2192 we reject H\u2080: the 15 models **are not equivalent**, at least one differs significantly.\n",
"- Ranking by mean F1: **CatBoost (0.692)** > Classical Boosting (0.666) > Dagging (0.663) > AdaBoost (0.658) > Random Forest (0.650) \u2026 > Multi-Level Stacking (0.591) > Decision Tree (0.559).\n",
"- This test validates the \"statistical significance\" component of **DSO5** on D9. It does not say *which* pairs differ: a post-hoc test (Nemenyi) would be needed to claim that CatBoost beats a specific model."
],

"interp-ttest": [
"**Interpretation of obtained results \u2014 paired t-tests**\n",
"\n",
"| Comparison | t | p | Conclusion |\n",
"|---|---|---|---|\n",
"| Multi-Level vs Classical Stacking | \u22122.09 | 0.105 | **Not significant** |\n",
"| Our Multi-Level vs article (0.72) | \u22125.36 | 0.006 | Article significantly better |\n",
"\n",
"- **The two stackings are not distinguishable** (p = 0.105); the negative sign even indicates Multi-Level is slightly worse (F1 0.591 vs 0.622). The article's hypothesis \"multi-level stacking is the best\" is **not confirmed** on D9 with our protocol.\n",
"- **Comparison with the article**: our 5 fold scores are compared to a **single published value** (0.72). This is in reality a one-sample test, not a paired test. Moreover, the article's F1 is very close to its accuracy, suggesting a **weighted average over both classes**, while our F1 covers only the positive class. This result must therefore be read with caution: it does not compare exactly the same quantity."
],

"interp-pval-viz": [
"**Interpretation of obtained results \u2014 p-value and t charts**\n",
"\n",
"- Only one of the two stacking comparisons is significant: the one against the published value from the article (bar below \u03b1 = 0.05). The internal Multi-Level vs Classical comparison remains above the threshold.\n",
"- With only 5 folds (4 degrees of freedom), the critical t is high (\u00b1 2.78): only large and consistent differences are detectable. Repeated CV (10 \u00d7 5) would increase test power."
],

"interp-xai-train": [
"**Interpretation of obtained results** \u2014 the Random Forest used for all explainability reaches **75.3% accuracy** on the D9 test set (154 patients), consistent with CV (74.3%). The 8 Pima variables serve as the basis for the SHAP, LIME, PDP and ICE analyses that follow."
],

"interp-shap-global": [
"**Interpretation of obtained results \u2014 global SHAP (D9)**\n",
"\n",
"- **Glucose is the most influential variable**: high blood glucose levels (red points) strongly push towards diabetes (SHAP up to \u2248 +0.3), low blood glucose (blue) is protective (\u2248 \u22120.3).\n",
"- **BMI** then **Age** follow: obesity and age increase risk, as expected clinically.\n",
"- Insulin and SkinThickness have little influence: their numerous zeros (missing values) make them poorly informative.\n",
"- \u27a1\ufe0f The model relies on **clinically plausible signals** (KPI BO2 \"alignment with medical knowledge\": \u2705)."
],

"interp-permutation": [
"**Interpretation of obtained results \u2014 Permutation Importance (D9)**\n",
"\n",
"- Shuffling **Glucose** causes a drop in F1 of approximately **0.15**, **BMI** approximately **0.08**, **Age** approximately **0.06**; other variables have an effect \u2264 0.02.\n",
"- **SkinThickness** has a slightly negative importance: shuffling it does not hurt the model, it contributes nothing (or even adds noise).\n",
"- The **top-3 is identical to SHAP** (Glucose > BMI > Age): the importance is not an artefact of the explanation method."
],

"interp-pdp": [
"**Interpretation of obtained results \u2014 Partial Dependence Plots (D9)**\n",
"\n",
"- **Glucose**: the average probability of diabetes increases from approximately **0.19 at 80 mg/dL** to approximately **0.71 beyond 165 mg/dL**, with a clear rise between 140 and 165 mg/dL \u2014 the zone corresponding to clinical hyperglycaemia thresholds.\n",
"- **BMI**: step effect \u2014 approximately **0.23 below 26**, then **\u2248 0.43\u20130.46 beyond 30** (obesity threshold), then a plateau.\n",
"- Both curves rise monotonically: the model has learned **clinically consistent** relationships."
],

"interp-shap-dep": [
"**Interpretation of obtained results \u2014 SHAP Dependence Glucose \u00d7 BMI**\n",
"\n",
"- Glucose's contribution grows **almost linearly** with blood glucose (\u2248 \u22120.3 at 60\u201380 mg/dL, \u2248 +0.3 beyond 160 mg/dL).\n",
"- The colours (BMI) are mixed at each glucose level: **no clear Glucose \u00d7 BMI interaction** visible in this model. The two factors act mostly additively.\n",
"- No cluster of points at Glucose = 0 appears in the test set: the few glucose zeros were treated by the EnsembleImputer."
],

"interp-gini": [
"**Interpretation of obtained results \u2014 Gini (D9)**\n",
"\n",
"- Gini ranking: **Glucose (\u2248 0.26) > BMI (\u2248 0.17) > Age (\u2248 0.14)** > Pedigree > BloodPressure > Pregnancies > SkinThickness > Insulin.\n",
"- **All three methods (SHAP, Permutation, Gini) give exactly the same top-3** \u2192 100% agreement on the first 3 variables, beyond the BO2 target of 80%.\n",
"- Ranks 4\u20135 differ across methods (Pedigree or BloodPressure): these are weak-effect variables, for which methods are naturally less stable."
],

"interp-patient-select": [
"**Interpretation of obtained results \u2014 selected patients**\n",
"\n",
"- **Patient #3**: actually **diabetic**, but P(diabetes) = **37.5%** \u2192 classified as healthy: this is a **false negative**.\n",
"- **Patient #0**: actually **healthy**, but P(diabetes) = **73.0%** \u2192 classified as diabetic: this is a **false positive**.\n",
"- SHAP base value: **0.50** (model average after SMOTE).\n",
"- The cell takes the first patient from each actual class, without checking that the prediction is correct. The result is nonetheless instructive: local explainability shows **why the model is wrong** on these two cases. To illustrate correct predictions, one would need to filter on `y_pred == y_true`."
],

"interp-waterfall-d": [
"**Interpretation of obtained results \u2014 SHAP Waterfall, patient #3 (diabetic, classified as healthy)**\n",
"\n",
"| Variable (value) | SHAP contribution |\n",
"|---|---|\n",
"| BMI (27.4) | **\u22120.169** \u2192 towards \"healthy\" |\n",
"| Age (34) | +0.045 |\n",
"| Pregnancies (7) | +0.036 |\n",
"| Glucose (114) | \u22120.026 |\n",
"| BloodPressure (64) | \u22120.023 |\n",
"| Pedigree (0.73) | +0.023 |\n",
"| SkinThickness (0) | \u22120.017 |\n",
"| Insulin (0) | +0.007 |\n",
"\n",
"- Starting from 0.50, the model falls to **0.375**: it is mainly a **\"normal\" BMI (27.4)** and **moderate blood glucose (114 mg/dL)** that lower the risk.\n",
"- This patient's real risk factors \u2014 **7 pregnancies** and **family history (Pedigree 0.73)** \u2014 push towards diabetes, but not enough.\n",
"- \u27a1\ufe0f The clinician can directly see **why** the model missed this case, and can decide not to follow the prediction: this is the value of XAI for trust (BO2)."
],

"interp-waterfall-h": [
"**Interpretation of obtained results \u2014 SHAP Waterfall, patient #0 (healthy, classified as diabetic)**\n",
"\n",
"- **Glucose = 159 mg/dL \u2192 +0.26**: this almost single-handedly causes the false alarm (0.50 \u2192 0.73).\n",
"- BMI 27.4 (\u22120.11) is protective; Age 40 (+0.08) and 7 pregnancies (+0.04) add a little risk.\n",
"- Comparing the two patients: **same BMI (27.4), same number of pregnancies (7)**; the difference in prediction comes mainly from **blood glucose (159 vs 114)**. The model relies heavily on Glucose: a single high blood glucose level is enough to trigger an alert."
],

"interp-lime": [
"**Interpretation of obtained results \u2014 LIME, patient #3**\n",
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
"- **LIME and SHAP agree**: BMI is the first factor and lowers risk, Glucose comes next in the same direction, Age / Pedigree / Pregnancies push towards diabetes.\n",
"- Both methods share **3 of their top 4 variables** (BMI, Glucose, Age), with the same direction of effect: **consistent** explanation (KPI BO2)."
],

"interp-ice": [
"**Interpretation of obtained results \u2014 ICE + PDP (Glucose)**\n",
"\n",
"- The red line (mean) goes from approximately **0.18 at 80 mg/dL** to approximately **0.71 beyond 165 mg/dL**. It crosses **0.5 around 145 mg/dL**, with two clear rises (around 125\u2013130 and 150\u2013160 mg/dL), then a plateau.\n",
"- The blue lines (individual patients) almost all rise with blood glucose, but **at very different levels**: some patients are already above 0.6 at 80 mg/dL (other high risk factors), others remain below 0.4 even at 180 mg/dL.\n",
"- \u27a1\ufe0f The effect of glucose is **homogeneous in direction** but **heterogeneous in intensity**: a single blood glucose threshold is not enough to classify patients, hence the value of a multivariate model."
],

"interp-shap-heart": [
"**Interpretation of obtained results \u2014 SHAP on D1 Heart (protected attributes in red)**\n",
"\n",
"- The most important variables are **clinical**: **ST slope (\u2248 0.15)**, chest pain type (\u2248 0.12), exercise angina (\u2248 0.07), oldpeak (\u2248 0.06).\n",
"- **sex is 5th out of 11** (\u2248 0.055) and **age is 7th** (\u2248 0.035): protected attributes do not dominate, but sex weighs as much as oldpeak. The model is therefore partially sex-dependent \u2192 the subgroup audit (next cell) is justified."
],

"interp-fairness": [
"**Interpretation of obtained results \u2014 fairness audit (D1 Heart, test set, overall accuracy 0.912)**\n",
"\n",
"| Group | Patients | Precision | Recall | F1 |\n",
"|---|---|---|---|---|\n",
"| Male | 189 | 0.936 | 0.887 | 0.911 |\n",
"| Female | 49 | **1.000** | **0.909** | **0.952** |\n",
"| **Gap (F \u2212 M)** | | +0.064 | **+0.022** | +0.041 |\n",
"\n",
"- **Women are better detected than men**: Recall 0.909 vs 0.887. The Recall gap (**2.2 pp**) is **below the 5% KPI BO3 threshold** \u2192 **no alert**.\n",
"- \u26a0\ufe0f The text \"*Recall(Female) << Recall(Male) \u2192 harmful bias*\" displayed by the cell is **hardcoded** and **contradicts the figures**: it should not be used. It should be replaced by a computed conclusion (e.g. `if abs(r_f - r_m) > 0.05: alert`).\n",
"- **Limitations**: only **49 women** (21% of the test set), so unstable estimates. **Disparate Impact** and age-based audit are computed in cell 9.2b below."
],

"fairness-di-interp": [
"**Interpretation of obtained results \u2014 Disparate Impact and Recall gap (D1 Heart)**\n",
"\n",
"| Attribute | Disparate Impact | Actual rate ratio | DI / actual ratio | Recall gap | Alerts |\n",
"|---|---|---|---|---|---|\n",
"| Sex (F / M) | 0.354 | 0.369 | **0.96** | **2.2 pp** (women better detected) | DI |\n",
"| Age (< 54 / \u2265 54 years) | 0.655 | 0.692 | **0.95** | **10.4 pp** (under-54s less well detected) | DI + Recall |\n",
"\n",
"**Sex \u2014 DI alert, but no model bias**\n",
"- The DI (0.354) is well below 0.80, but it is almost equal to the **actual disease rate ratio** (0.369): 22.4% of women in the test set are sick vs 60.8% of men.\n",
"- The model predicts \"sick\" approximately as often as the disease is present in each group (20.4% vs 22.4%; 57.7% vs 60.8%). The low DI therefore reflects a **prevalence difference**, not discrimination.\n",
"- The clinically relevant criterion is **equal opportunity** (same Recall among the sick): the gap is 2.2 pp, in favour of women, below the 5 pp threshold. \u27a1\ufe0f **No sex-related performance bias.**\n",
"\n",
"**Age \u2014 genuine performance bias**\n",
"- Here again, the DI (0.655) follows prevalence (ratio 0.692).\n",
"- But **Recall drops to 0.822 in under-54s** vs 0.926 in those aged 54 and over: **10.4 pp gap, above the 5 pp threshold**. The model misses approximately 1 in 6 young sick patients, vs 1 in 14 among older patients.\n",
"- Probable explanation: in younger patients, the disease is less frequent and often less typical; the model, which also relies on age (7th SHAP variable), associates \"young\" with \"healthy\".\n",
"- \u27a1\ufe0f **Alert justified.** Correction avenues: age-specific decision threshold for under-54s, weighting of young sick patients (`sample_weight`), then new audit.\n",
"\n",
"**Conclusion for BO3**\n",
"- The audit mechanism works: it computes DI and Recall and **triggers alerts automatically**.\n",
"- With different prevalences between groups, raw DI (demographic parity) is not sufficient alone: it must be read alongside the actual rate ratio, and the focus should be primarily on the Recall gap.\n",
"- Status: **age-related bias detected** before deployment \u2014 exactly the role of BO3 \u2014 but fairness is not yet guaranteed until the correction is applied."
],

"interp-sex-shap": [
"**Interpretation of obtained results \u2014 SHAP by sex**\n",
"\n",
"- \u26a0\ufe0f **The \"Male\" panel is empty**: `shap.summary_plot` always draws on the current axis, so both charts were drawn on the same axis (the right panel). Fix: add `plt.sca(ax)` before each call to `shap.summary_plot`.\n",
"- \"Female\" panel: **ST slope** remains variable #1, but **sex moves to 2nd position** (ahead of chest pain type). For women, the sex attribute weighs more heavily in the decision than in the global population (5th).\n",
"- This is not a performance bias (see the audit table), but it is a **point of vigilance**: the model uses sex as a shortcut. To monitor after fixing the chart and on a larger female sample."
],

"interp-patient-info": [
"**Interpretation of obtained results \u2014 clinical report for patient #3**\n",
"\n",
"- Ground truth: **diabetic**; prediction: **healthy** (37.5%) \u2192 false negative.\n",
"- Values: Glucose 114, BMI 27.4, Age 34, **7 pregnancies**, **Pedigree 0.73**, Insulin = 0 and SkinThickness = 0 (missing, unmeasured values).\n",
"- For the doctor, this report flags a **borderline** case: two measurements are missing and family risk factors are high. A probability of 37.5% in a patient with a family history justifies a follow-up (HbA1c, fasting glucose) rather than dismissal."
],

"interp-counterfactual": [
"**Interpretation of obtained results \u2014 counterfactual analysis (patient #3)**\n",
"\n",
"| Change (towards the 25th percentile) | New probability | Effect | Modifiable? |\n",
"|---|---|---|---|\n",
"| **Glucose 114 \u2192 99 mg/dL** | **29.5%** | **\u22128.0 pp** | \u2705 yes |\n",
"| Pregnancies 7 \u2192 1 | 31.5% | \u22126.0 pp | \u274c no |\n",
"| Pedigree 0.73 \u2192 0.24 | 35.0% | \u22122.5 pp | \u274c no |\n",
"| BMI 27.4 \u2192 27.5 | 38.5% | +1.0 pp | \u2014 |\n",
"| Age 34 \u2192 24 | 38.0% | +0.5 pp | \u274c no |\n",
"\n",
"- **Glucose is the only high-impact modifiable lever**: bringing blood glucose down to 99 mg/dL reduces the estimated risk by 8 points (KPI BO4 \"\u2265 1 actionable variable\": \u2705 for this patient).\n",
"- Limitations compared to DSO4:\n",
"  - this patient is already predicted \"healthy\": there is **no prediction flip** to achieve. DSO4 targets patients **predicted at high risk** (P > 0.5);\n",
"  - the method tests **one variable at a time**, fixed at the 25th percentile: this is not a minimal counterfactual;\n",
"  - the analysis covers **one patient only**: the KPI \"recourse for \u2265 90% of high-risk patients\" is not yet measured.\n",
"- Next step: loop over all test patients with P > 0.5 and count the proportion for which a modifiable variable brings P below 0.5."
],

"s310b-recours-bo4": [
"## Section 3.10b \u2014 Actionable Recourse for ALL High-Risk Patients\n",
"\n",
"**KPI BO4 / DSO4** \u2014 Systematic measurement on the full test set (D9-Pima):\n",
"\n",
"| KPI | Target |\n",
"|---|---|\n",
"| KPI 1: \u2265 1 useful modifiable variable identified | 100% of high-risk patients |\n",
"| KPI 2: recourse found (P falls below 0.5) | \u2265 90% of cases |\n",
"| KPI 3: stability under noise \u03c3 = 5% | flip rate < 10% |\n",
"\n",
"*Modifiable variables*: Glucose, BMI, BloodPressure  \u2014  *Excluded*: Age, Pregnancies, DiabetesPedigreeFunction"
],

"interp-force": [
"**Interpretation of obtained results \u2014 SHAP force plot**\n",
"\n",
"- The interactive rendering does not appear (SHAP JavaScript not loaded), but the values are in the output: **base 0.50 \u2192 output 0.375**, with BMI (\u22120.169) as the main protective factor and Age (+0.045), Pregnancies (+0.036), Pedigree (+0.023) as risk factors.\n",
"- These values are **identical to the SHAP waterfall** and **consistent with LIME**: three concordant views of the same decision."
],

"interp-pred-stability": [
"**Interpretation of obtained results \u2014 prediction stability under noise (RF, D9)**\n",
"\n",
"| Noise (% of std dev) | 0% | 1% | 5% | 10% | 20% | 30% |\n",
"|---|---|---|---|---|---|---|\n",
"| Predictions changed | 0% | 0% | **1%** | **9%** | 10% | 11% |\n",
"\n",
"- Up to **10% noise**, fewer than 10% of predictions change: the Random Forest is **robust to realistic measurement errors**.\n",
"- At **\u03c3 = 5%** (KPI BO4 threshold), only **1%** of predictions flip, well below the 10% limit.\n",
"- The curve stabilises around 10\u201311% beyond 10% noise: only patients close to the decision boundary change class."
],

"interp-explanation-stab": [
"**Interpretation of obtained results \u2014 explanation stability**\n",
"\n",
"- **Spearman r = 1.00** between the original SHAP ranking and that obtained with 5% noise: the variable order is **perfectly preserved**.\n",
"- Explanations provided to the clinician therefore do not depend on small measurement errors: a prerequisite for BO2 trust."
],

"interp-robustness": [
"**Interpretation of obtained results \u2014 Random Forest vs Decision Tree**\n",
"\n",
"| Noise | Random Forest | Decision Tree |\n",
"|---|---|---|\n",
"| 5% | 2.0% | 5.0% |\n",
"| 10% | **7.0%** | **12.0%** |\n",
"| 20% | 5.0% | 9.0% |\n",
"\n",
"- Random Forest changes **approximately 1.7 times fewer** predictions than a single tree; at 10% noise, the tree exceeds the 10% threshold, the forest does not.\n",
"- The rates are not strictly increasing (20% < 10%): the sample is small (100 predictions) and each noise level is drawn once. Repeating the draw several times and averaging would make the curve more reliable.\n",
"- \u27a1\ufe0f The average of many trees reduces variance: the ensemble is **more accurate and more robust** than a single model."
],

"s51-comparison": [
"## Section 5.1 \u2014 Comparison with Mahajan et al. (2024) <a id='s51'></a>\n",
"\n",
"Mahajan et al. (2024) evaluate the **same 15 variants** on the **same 16 datasets** with **6 metrics** (accuracy, precision, recall, F1, AUC, AUPRC \u2014 Tables 3 to 13 of the article), after normalisation and hyperparameter tuning via GridSearchCV. They do not describe any missing value treatment and do not balance the classes.\n",
"\n",
"The table below compares the **published accuracy** (Table 3, D9) to ours (CV 5-fold + SMOTE + EnsembleImputer). The interpretation that follows extends the comparison to the other 5 metrics from the article."
],

"interp-comparison": [
"**Interpretation of obtained results \u2014 comparison with the article on D9**\n",
"\n",
"**Accuracy (table above)**: mean gap **\u22120.8 pp**, **8 out of 15 models improved**.\n",
"- Largest gains: Classical Stacking (+3.3), CatBoost (+1.6), XGBoost (+1.4), Random Subspace (+1.3).\n",
"- Largest drops: Two-Level Stacking (\u22125.8), Decision Tree (\u22125.6), LogitBoost (\u22124.8), AdaBoost (\u22123.2).\n",
"\n",
"**Comparison across the 6 article metrics** (Tables 3, 7, 9, 11 and 13 from the article, D9, mean over 15 models):\n",
"\n",
"| Metric | Mean gap (ours \u2212 article) | Models improved | Article best | Our best |\n",
"|---|---|---|---|---|\n",
"| Accuracy | \u22120.8 pp | 8 / 15 | 0.80 (Two-Level) | 0.766 (CatBoost) |\n",
"| Recall | \u22125.8 pp | 3 / 15 | 0.80 (Two-Level) | 0.754 (CatBoost) |\n",
"| F1 | \u22126.6 pp | 2 / 15 | 0.80 (Two-Level) | 0.692 (CatBoost) |\n",
"| **AUC** | **+5.6 pp** | **13 / 15** | 0.81 (Two-Level) | **0.828 (Dagging)** |\n",
"| **AUPRC** | **+7.8 pp** | **13 / 15** | 0.65 (Classical St.) | **0.717 (Dagging)** |\n",
"\n",
"- **Our pipeline clearly wins on threshold-independent metrics** (AUC, AUPRC), for almost all models: SMOTE + EnsembleImputer improve the **ability to rank patients by risk level**, in particular on the minority class (AUPRC).\n",
"- **It loses on F1 and Recall.** Two probable reasons:\n",
"  1. **F1 definition**: in the article, F1, precision and recall are almost equal to accuracy for D9, indicating a weighted average over both classes (`classification_report`). Our F1 covers only the \"diabetic\" class, which is harder: the two values are not directly comparable;\n",
"  2. **protocol**: our scores are averages over 5 folds with the real prevalence in test, whereas the article reports a score on a test set after GridSearchCV.\n",
"- \u27a1\ufe0f The objective \"improvement \u2265 +2 pp accuracy\" from the old version of BO1 is **not achieved**; the measurable added value on D9 is the **gain in AUC and AUPRC**."
],

"interp-segmentation": [
"**Interpretation of obtained results \u2014 segmentation by category (BO5)**\n",
"\n",
"\u26a0\ufe0f The MLflow query found only **D9** (75 exploitable runs, 1 dataset): Section 3.5 does not log its runs to MLflow. The table therefore contains only the Diabetes category (CatBoost, F1 0.692). The complete segmentation relies on two other sources:\n",
"\n",
"**1. Heatmap from Section 3.5 (CV + SMOTE, correctly loaded datasets)**\n",
"\n",
"| Category | Valid datasets | Best model | Mean F1 |\n",
"|---|---|---|---|\n",
"| Kidney | D13, D14 | Extra Trees | 0.905 |\n",
"| Skin | D16 | RF / Stacking | 0.996 |\n",
"| Heart | D1\u2013D4 | LightGBM | 0.704 |\n",
"| Diabetes | D9, D11 | Random Forest | 0.670 |\n",
"| Liver | D5, D6 | AdaBoost | 0.628 |\n",
"\n",
"**2. API benchmark (final cell, application data, CV 5-fold without SMOTE)**\n",
"\n",
"| Category | Recommended model | F1 | AUC |\n",
"|---|---|---|---|\n",
"| Kidney | Classical Stacking | 0.994 \u00b1 0.008 | 1.000 |\n",
"| Diabetes | Classical Stacking | 0.955 \u00b1 0.010 | 0.977 |\n",
"| Liver | LogitBoost | 0.826 \u00b1 0.014 | **0.685** |\n",
"| Heart | Two-Level Stacking | 0.808 \u00b1 0.070 | 0.908 |\n",
"\n",
"- **No model wins everywhere**: the recommendation must be made per disease, which validates the BO5 approach.\n",
"- On API data, **Stacking wins 3 out of 4 categories**, consistent with the article; on notebook datasets with SMOTE, bagging and boosting tend to win instead.\n",
"- **Liver**: high F1 (0.826) but **low AUC (0.685)** \u2014 the model mainly predicts the majority class and discriminates poorly. It is not deployable as-is.\n",
"- The two sources do not use the same datasets or the same protocol (with / without SMOTE): they should not be mixed in the same results table."
],

"interp-sig-article": [
"**Interpretation of obtained results \u2014 our best model vs the article's best model**\n",
"\n",
"- **t = \u22125.08; p = 0.0071**: the article's published value (Two-Level Stacking, 0.80) is significantly above our 5 fold scores for Multi-Level Stacking.\n",
"- This test compares 5 values to **a constant** (one-sample test) and compares our worst stacking to the article's best model: it is unfavourable by construction. Our best model (CatBoost, accuracy 0.766) also remains below 0.80.\n",
"- \u27a1\ufe0f Honest conclusion: **on D9, our pipeline does not improve the article's accuracy or F1**; it improves AUC and AUPRC (Section 5.1) and adds explainability, fairness and deployment, all absent from the article."
],

"s53-kpi": [
"## Section 5.3 \u2014 KPI Summary <a id='s53'></a>\n",
"\n",
"Final verification of the 5 Business Objectives defined in Section 1.2, with the actual results from this run.\n",
"\n",
"| BO | KPI (Section 1.2) | Threshold | Result obtained | Status |\n",
"|---|---|---|---|---|\n",
"| **BO1** Early diagnosis | F1 / AUC / Recall of best model | \u2265 0.80 / \u2265 0.85 / \u2265 0.80 | **D9**: F1 0.692, AUC 0.822, Recall 0.754 (CatBoost). **16 datasets**: F1 \u2265 0.80 on **5 of the 11** valid datasets (D1, D3, D13, D14, D16). **API**: F1 \u2265 0.80 on 4/4 categories, AUC \u2265 0.85 on 3/4 | \u26a0\ufe0f Partial |\n",
"| **BO2** Interpretable predictions | Top-3 features per prediction / global-local consistency / medical alignment | For each prediction / \u2265 80% / clinical variables at the top | Top-3 **identical** for SHAP, Permutation and Gini (Glucose > BMI > Age) = 100%; SHAP and LIME concordant on patient #3; Glucose #1 | \u2705 Achieved |\n",
"| **BO3** Fairness | Disparate Impact / Recall gap / alert | \u2265 0.80 / < 5% / systematic | **Sex**: DI 0.354 (\u2248 prevalence ratio 0.369), Recall gap 2.2 pp \u2713. **Age**: DI 0.655 (ratio 0.692), Recall gap **10.4 pp** \u2717. Alerts triggered automatically | \u26a0\ufe0f Bias detected (age) |\n",
"| **BO4** Actionable recourse | Modifiable variable / recourse for \u2265 90% of cases / flip rate | \u2265 1 / \u2265 90% / < 10% at \u03c3 = 5% | Glucose identified (\u22128 pp) for 1 patient; flip rate **1% at \u03c3 = 5%**; recourse rate for high-risk patients **not measured** | \u26a0\ufe0f Partial |\n",
"| **BO5** Strategy by disease | Significance / article comparison / recommendation | p < 0.05 / 16 datasets / per category | Friedman **p = 0.0079** (D9); article comparison on D9 (6 metrics); recommendations for **4 categories** (API) and 5 categories (heatmap) | \u26a0\ufe0f Partial |\n",
"\n",
"**Summary reading**\n",
"- **1 objective achieved (BO2)**, 4 partially achieved. No objective is a complete failure: the mechanisms are in place, but some measurements are missing or cover only one dataset.\n",
"- **BO1**: performance is excellent on kidney, heart (D1, D3) and dermatology, but **D9 Pima remains below thresholds** and 5 datasets cannot be evaluated (target badly encoded).\n",
"- **BO3**: the audit works and detected an **age-related Recall bias** (10.4 pp); the sex-related gap is small (2.2 pp). Fairness will be guaranteed after correcting the age bias.\n",
"- **BO4, BO5** would move to \"achieved\" with limited additions: counterfactual on all high-risk patients, article comparison on all 16 datasets after correcting the encoding."
],

"s54-limitations": [
"## Section 5.4 \u2014 Limitations & Future Work <a id='s54'></a>\n",
"\n",
"**Limitations observed in this run**\n",
"\n",
"| Limitation | Impact | Proposed correction |\n",
"|---|---|---|\n",
"| **Target poorly binarised** for D7, D8, D10, D12, D15 (0% positives) and D2 (18.2% instead of 54.5%) | 6 datasets non-evaluable or skewed; F1 = 0 in the heatmap | Adapt binarisation to each label (`yes`, `Positive`, `ckd`, `num > 0`, malignant class for HAM10000) |\n",
"| **Zeros not recoded as NaN** (D9: Glucose, Insulin, SkinThickness, BMI, BloodPressure; D1: cholesterol) | EnsembleImputer only treats IQR outliers | `X[cols] = X[cols].replace(0, np.nan)` before imputation |\n",
"| **Decision threshold fixed at 0.5** | F1 / Recall underestimated while AUC is good | Optimise threshold on validation set (maximise F1 or Recall \u2265 0.80) |\n",
"| **Section 3.5b in quick mode, SDV absent** | 10 folds instead of 50; method 3 not tested | `QUICK_TEST = False` and `pip install sdv` |\n",
"| **MLflow contains only D9** | Incomplete BO5 segmentation | Also log runs from Section 3.5 |\n",
"| **Age-related Recall bias** (10.4 pp); fairness conclusion in cell 9.2 hardcoded | Patients under 54 less well detected; misleading message | Age-specific threshold or `sample_weight` for young sick patients; conclusion generated from figures |\n",
"| **SHAP \"Male\" chart empty** | Incomplete sex-based comparison | `plt.sca(ax)` before `shap.summary_plot` |\n",
"| **Counterfactual on 1 patient, 1 variable** | KPI \"\u2265 90% of cases\" not measured | Loop over patients with P > 0.5, search for smallest modification |\n",
"| Only 49 women in the audit | Unstable fairness estimate | CV-based audit, confidence intervals |\n",
"| EnsembleImputer slow (4 models per column) | Time cost | Parallelisation, or restrict to columns with > 1% anomalies |\n",
"\n",
"**Future work**\n",
"1. Fix target encoding then **rerun the full benchmark on all 16 datasets**, and compare all 6 metrics to the article dataset by dataset.\n",
"2. **Probability calibration** (Platt / isotonic) and **clinical threshold optimisation**.\n",
"3. **Intersectional fairness audit** (sex \u00d7 age) with Equalized Odds.\n",
"4. Prospective validation with clinicians."
],

"s55-conclusions": [
"## Section 5.5 \u2014 Final Conclusions <a id='s55'></a>\n",
"\n",
"### Key Results\n",
"\n",
"1. **The 15 article variants are reproduced** on the same datasets, with a stricter protocol: stratified 5-fold CV, SMOTE only in training folds, isolated test set, MLflow tracking.\n",
"\n",
"2. **On D9 Pima, CatBoost is the best model** (F1 0.692, AUC 0.822, Recall 0.754), and differences between models are **significant** (Friedman, p = 0.0079). On the isolated test set, **Random Forest generalises best** (F1 0.661, gap of only 2.4 pp).\n",
"\n",
"3. **Multi-level stacking does not confirm its superiority** on D9: 14th out of 15 in CV, and F1 0.515 on the test. It is not significantly different from classical stacking (p = 0.105).\n",
"\n",
"4. **Against the article, our pipeline gains on AUC (+5.6 pp) and AUPRC (+7.8 pp)** for 13 out of 15 models, but loses on F1 and Recall \u2014 partly because the two F1 scores are not computed in the same way.\n",
"\n",
"5. **Across all valid datasets, F1 \u2265 0.80 is achieved on 5 of the 11** (heart D1 and D3, kidney D13 and D14, dermatology D16). No model wins everywhere: the recommendation must be made **per disease**. Liver remains the most difficult category.\n",
"\n",
"6. **Explainability is consistent and clinically plausible**: SHAP, Permutation and Gini give the same top-3 (Glucose > BMI > Age); SHAP and LIME explain the model's errors concordantly; the SHAP ranking is perfectly stable under noise (Spearman r = 1.00).\n",
"\n",
"7. **The fairness audit detects an age-related bias**: on D1, Recall is 0.822 for under-54s vs 0.926 beyond (10.4 pp gap > 5 pp). For sex, the Recall gap is small (2.2 pp) and the low Disparate Impact (0.354) is explained by the prevalence difference (actual ratio 0.369).\n",
"\n",
"8. **The model is robust**: 1% of predictions changed at 5% noise, 7% for the forest vs 12% for a single tree at 10%.\n",
"\n",
"9. **The pipeline is automated and deployable**: Docker Compose, Prefect, MLflow and an API exposing a recommended model for 4 categories.\n",
"\n",
"### Contribution vs Mahajan et al. (2024)\n",
"\n",
"| Dimension | Mahajan et al. (2024) | This work |\n",
"|---|---|---|\n",
"| Datasets / models / metrics | 16 / 15 / 6 | Same 16 / 15 / 6, with per-fold standard deviation |\n",
"| Missing values | Not described | EnsembleImputer (consensus KNN + ANN + RF + GB) |\n",
"| Class imbalance | Not addressed (limitation cited in article) | SMOTE in training folds |\n",
"| Statistical tests | Win-count test | Friedman + t-tests on folds |\n",
"| Explainability | None (cited as perspective) | SHAP, LIME, PDP, ICE, Permutation, Gini |\n",
"| Fairness | None (cited as perspective) | Audit by sex and age (DI + Recall, alerts) |\n",
"| Robustness | Not evaluated | Stability under noise, explanation stability |\n",
"| Deployment | None | Docker + Prefect + MLflow + API |\n",
"\n",
"> This project shows that a useful clinical model is not judged solely by its score: it must be explained, audited, robust and reproducible. The next priority steps are correcting target encoding, recoding zeros as missing values, and optimising the decision threshold."
],
}

with open(NOTEBOOK_PATH, encoding='utf-8') as f:
    nb = json.load(f)

updated = 0
not_found = []
for cid in TRANSLATIONS:
    found = False
    for cell in nb['cells']:
        if cell.get('id', '') == cid:
            cell['source'] = TRANSLATIONS[cid]
            updated += 1
            found = True
            break
    if not found:
        not_found.append(cid)

print(f"Updated {updated} cells.")
if not_found:
    print(f"Cell IDs not found: {not_found}")

with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook saved.")
