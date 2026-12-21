"""
Translate all French markdown cells and French code comments in the notebook
from French to English. Write output to a new file.
"""
import json
import re

INPUT  = r"c:/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/notebooks/00_complete_pipeline_XAI_rempli (2).ipynb"
OUTPUT = r"c:/Users/nour/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos/ensemble_disease/notebooks/00_complete_pipeline_XAI_EN.ipynb"

# ---------------------------------------------------------------------------
# Full translation dictionary
# key   = exact French string as it appears in the notebook source
# value = English replacement
# The script does regex-based line-level replacements so each entry
# should correspond to one source-array element (one line in the notebook).
# ---------------------------------------------------------------------------

# We use a function-based approach: scan every source line and apply
# a comprehensive find-and-replace map (longest-first to avoid partial hits).

TRANSLATIONS = {
    # ── Cell: s11-context ──────────────────────────────────────────────────
    "## Section 1.1 — Contexte du Projet\n": "## Section 1.1 — Project Context\n",
    "Ce projet s'inscrit dans le cadre d'une **extension clinique** de l'article de Mahajan et al. (2024) — *\u201cA comparative evaluation of machine learning ensemble approaches for disease prediction\u201d* — publi\u00e9 dans *Health & Technology*.\n": (
        "This project is an **extended clinical study** based on Mahajan et al. (2024) — *\u201cA comparative evaluation of machine learning ensemble approaches for disease prediction\u201d* — published in *Health & Technology*.\n"
    ),
    "L'article benchmarke **15 variantes ensemble** sur **les m\u00eames 16 datasets** (Kaggle + UCI) avec 6 m\u00e9triques\u00a0: accuracy, precision, recall, F1, AUC, AUPRC. Ses conclusions\u00a0: le Stacking (Classical + Multi-Level) surpasse Bagging et Boosting\u00a0; LogitBoost est le moins performant.\n": (
        "The article benchmarks **15 ensemble variants** on **the same 16 datasets** (Kaggle + UCI) with 6 metrics: accuracy, precision, recall, F1, AUC, AUPRC. Main findings: Stacking (Classical + Multi-Level) outperforms Bagging and Boosting; LogitBoost is the worst performer.\n"
    ),
    "**Ce que l'article ne fait pas** (nos contributions)\u00a0:\n": "**What the article does not do** (our contributions):\n",
    "- Pas de gestion des valeurs manquantes (donn\u00e9es brutes normalis\u00e9es)\n": "- No missing-value handling (raw normalised data)\n",
    "- Pas d'\u00e9quilibrage des classes (pas de SMOTE)\n": "- No class balancing (no SMOTE)\n",
    "- Accuracy comme m\u00e9trique principale \u2014 pas optimis\u00e9e pour la clinique (Recall, F1)\n": "- Accuracy as the main metric \u2014 not optimised for clinical use (Recall, F1)\n",
    "- Pas d'explicabilit\u00e9 (aucun XAI)\n": "- No explainability (no XAI)\n",
    "- Pas d'audit d'\u00e9quit\u00e9 d\u00e9mographique\n": "- No demographic fairness audit\n",
    "- Pas de d\u00e9ploiement automatis\u00e9\n": "- No automated deployment\n",
    "Nous \u00e9tendons ce travail en ajoutant un **pipeline cliniquement rigoureux**\u00a0: EnsembleImputer, SMOTE intra-fold, XAI 3 piliers, audit d'\u00e9quit\u00e9 et d\u00e9ploiement Docker + Prefect + FastAPI sur les m\u00eames 16 datasets.": (
        "We extend this work by adding a **clinically rigorous pipeline**: EnsembleImputer, intra-fold SMOTE, 3-pillar XAI, fairness audit, and Docker + Prefect + FastAPI deployment on the same 16 datasets."
    ),

    # ── Cell: s12-kpis ─────────────────────────────────────────────────────
    "## Section 1.2 \u2014 Business Objectives (BOs) & Data Science Objectives (DSOs)\n": (
        "## Section 1.2 \u2014 Business Objectives (BOs) & Data Science Objectives (DSOs)\n"
    ),
    "### BO1 \u2014 Am\u00e9liorer le Diagnostic Pr\u00e9coce des Maladies\n": "### BO1 \u2014 Improve Early Disease Diagnosis\n",
    "**Probl\u00e8me**\u00a0: Les maladies chroniques (cardiaques, diab\u00e8te, r\u00e9nales, h\u00e9patiques, cutan\u00e9es) sont souvent diagnostiqu\u00e9es tardivement, augmentant la mortalit\u00e9 et les co\u00fbts de traitement.\n": (
        "**Problem**: Chronic diseases (cardiac, diabetes, renal, hepatic, skin) are often diagnosed late, increasing mortality and treatment costs.\n"
    ),
    "**Objectif**\u00a0: Identifier le mod\u00e8le de pr\u00e9diction le plus performant pour chaque cat\u00e9gorie de maladie afin d'assister les cliniciens dans le diagnostic pr\u00e9coce.\n": (
        "**Objective**: Identify the best-performing prediction model for each disease category to assist clinicians in early diagnosis.\n"
    ),
    "**DSO1**\u00a0: Entra\u00eener et comparer 15 variantes de mod\u00e8les ensemble sur 16 datasets de maladies en optimisant le F1-score (\u2265 0.80) et l'AUC-ROC (\u2265 0.85) comme m\u00e9triques cliniquement pertinentes.\n": (
        "**DSO1**: Train and compare 15 ensemble model variants on 16 disease datasets, optimising F1-score (\u2265 0.80) and AUC-ROC (\u2265 0.85) as clinically relevant metrics.\n"
    ),
    "| KPI | Seuil cible | Justification clinique |\n": "| KPI | Target threshold | Clinical justification |\n",
    "|---|---|---|\n": "|---|---|---|\n",
    "| F1-score | \u2265 0.80 | \u00c9quilibre entre faux positifs (surtraitement) et faux n\u00e9gatifs (maladie manqu\u00e9e) |\n": (
        "| F1-score | \u2265 0.80 | Balance between false positives (over-treatment) and false negatives (missed disease) |\n"
    ),
    "| AUC-ROC | \u2265 0.85 | Pouvoir discriminant \u00e0 tous les seuils de d\u00e9cision clinique |\n": (
        "| AUC-ROC | \u2265 0.85 | Discriminative power across all clinical decision thresholds |\n"
    ),
    "| Recall (Sensibilit\u00e9) | \u2265 0.80 | Priorit\u00e9\u00a0: ne pas manquer un patient malade (faux n\u00e9gatif = risque vital) |\n": (
        "| Recall (Sensitivity) | \u2265 0.80 | Priority: do not miss a sick patient (false negative = life-threatening risk) |\n"
    ),
    "### BO2 \u2014 Fournir des Pr\u00e9dictions Fiables et Interpr\u00e9tables aux Cliniciens\n": (
        "### BO2 \u2014 Provide Reliable and Interpretable Predictions to Clinicians\n"
    ),
    "**Probl\u00e8me**\u00a0: Un mod\u00e8le \u00ab bo\u00eete noire \u00bb avec 90\u00a0% d'accuracy est inutilisable en clinique \u2014 un m\u00e9decin ne peut pas justifier une d\u00e9cision m\u00e9dicale sans comprendre pourquoi le mod\u00e8le l'a prise. L'article de Mahajan et al. n'aborde pas ce point.\n": (
        "**Problem**: A \"black-box\" model with 90% accuracy is unusable in clinical settings \u2014 a doctor cannot justify a medical decision without understanding why the model made it. The Mahajan et al. article does not address this.\n"
    ),
    "**Objectif**\u00a0: Produire des pr\u00e9dictions accompagn\u00e9es d'explications claires pour que le clinicien puisse valider, corriger ou rejeter la recommandation du mod\u00e8le.\n": (
        "**Objective**: Produce predictions with clear explanations so the clinician can validate, correct, or reject the model's recommendation.\n"
    ),
    "**DSO2**\u00a0: Appliquer SHAP et la Permutation Importance sur le meilleur mod\u00e8le par dataset pour produire un ranking de features explicatif coh\u00e9rent avec la connaissance m\u00e9dicale \u00e9tablie.\n": (
        "**DSO2**: Apply SHAP and Permutation Importance on the best model per dataset to produce a feature ranking consistent with established medical knowledge.\n"
    ),
    "| Top-3 features explicatives identifi\u00e9es | Pour chaque pr\u00e9diction | Clinicien doit comprendre le \u00ab\u00a0pourquoi\u00a0\u00bb |\n": (
        "| Top-3 explanatory features identified | For each prediction | Clinician must understand the \"why\" |\n"
    ),
    "| Coh\u00e9rence explication globale / locale | \u2265 80\u00a0% accord | Une explication contradictoire d\u00e9truit la confiance |\n": (
        "| Consistency global / local explanation | \u2265 80% agreement | A contradictory explanation destroys trust |\n"
    ),
    "| Alignement avec connaissance m\u00e9dicale | Features cliniquement valid\u00e9es en t\u00eate | Ex\u00a0: Glucose #1 pour diab\u00e8te (crit\u00e8re ADA) |\n": (
        "| Alignment with medical knowledge | Clinically validated features ranked first | E.g.: Glucose #1 for diabetes (ADA criterion) |\n"
    ),
    "### BO3 \u2014 Garantir l'\u00c9quit\u00e9 du Diagnostic Ind\u00e9pendamment du Profil Patient\n": (
        "### BO3 \u2014 Ensure Diagnostic Fairness Regardless of Patient Profile\n"
    ),
    "**Probl\u00e8me**\u00a0: Un mod\u00e8le entra\u00een\u00e9 sur des donn\u00e9es historiquement biais\u00e9es peut sous-diagnostiquer certains groupes \u2014 avec des cons\u00e9quences potentiellement mortelles. L'article de Mahajan et al. ne conduit aucun audit d'\u00e9quit\u00e9.\n": (
        "**Problem**: A model trained on historically biased data may under-diagnose certain groups \u2014 with potentially fatal consequences. The Mahajan et al. article conducts no fairness audit.\n"
    ),
    "**Objectif**\u00a0: V\u00e9rifier que les mod\u00e8les pr\u00e9disent avec la m\u00eame fiabilit\u00e9 pour tous les sous-groupes d\u00e9mographiques.\n": (
        "**Objective**: Verify that models predict with the same reliability for all demographic subgroups.\n"
    ),
    "**DSO3**\u00a0: Calculer le Disparate Impact et l'\u00e9cart de Recall entre sous-groupes d\u00e9mographiques (genre, \u00e2ge) et g\u00e9n\u00e9rer une alerte automatique si le seuil l\u00e9gal (4/5 rule) est viol\u00e9.\n": (
        "**DSO3**: Compute the Disparate Impact and Recall gap between demographic subgroups (gender, age) and automatically raise an alert if the legal threshold (4/5 rule) is violated.\n"
    ),
    "| Disparate Impact (groupe d\u00e9favoris\u00e9 / favoris\u00e9) | \u2265 0.80 | Seuil l\u00e9gal \u2014 r\u00e8gle des 4/5 (RGPD / AI Act) |\n": (
        "| Disparate Impact (disadvantaged / advantaged group) | \u2265 0.80 | Legal threshold \u2014 4/5 rule (GDPR / AI Act) |\n"
    ),
    "| \u00c9cart de Recall entre sous-groupes | < 5\u00a0% | Un \u00e9cart plus grand = patients \u00e0 risque non d\u00e9tect\u00e9s |\n": (
        "| Recall gap between subgroups | < 5% | A larger gap = at-risk patients not detected |\n"
    ),
    "| Alerte automatique si biais d\u00e9tect\u00e9 | Syst\u00e9matique | Obligation d'audit avant d\u00e9ploiement |\n": (
        "| Automatic alert if bias detected | Systematic | Mandatory audit before deployment |\n"
    ),
    "### BO4 \u2014 Permettre au Patient de Comprendre et d'Agir sur sa Pr\u00e9diction\n": (
        "### BO4 \u2014 Enable the Patient to Understand and Act on Their Prediction\n"
    ),
    "**Probl\u00e8me**\u00a0: Dire \u00e0 un patient \u00ab\u00a0vous avez 78\u00a0% de risque de diab\u00e8te\u00a0\u00bb sans explication ni recommandation ne g\u00e9n\u00e8re ni engagement ni changement de comportement. L'article n'aborde pas le recours actionnable.\n": (
        "**Problem**: Telling a patient \"you have a 78% risk of diabetes\" without explanation or recommendation generates neither engagement nor behaviour change. The article does not address actionable recourse.\n"
    ),
    "**Objectif**\u00a0: Identifier les facteurs de risque modifiables et proposer des recommandations concr\u00e8tes.\n": (
        "**Objective**: Identify modifiable risk factors and propose concrete recommendations.\n"
    ),
    "**DSO4**\u00a0: G\u00e9n\u00e9rer pour chaque patient class\u00e9 \u00e0 haut risque un contrefactuel minimal (via SHAP locale et LIME) indiquant la plus petite modification de variables biologiques suffisante \u00e0 inverser la pr\u00e9diction.\n": (
        "**DSO4**: For each patient classified as high-risk, generate a minimal counterfactual (via local SHAP and LIME) indicating the smallest change to biological variables sufficient to reverse the prediction.\n"
    ),
    "| Facteurs modifiables identifi\u00e9s par patient | \u2265 1 variable actionnable | Ex\u00a0: r\u00e9duire Glucose de 180 \u2192 125 mg/dL |\n": (
        "| Modifiable factors identified per patient | \u2265 1 actionable variable | E.g.: reduce Glucose from 180 \u2192 125 mg/dL |\n"
    ),
    "| Recours g\u00e9n\u00e9r\u00e9 pour patients \u00e0 haut risque | \u2265 90\u00a0% des cas | Droit \u00e0 l'explication (AI Act Art. 13) |\n": (
        "| Recourse generated for high-risk patients | \u2265 90% of cases | Right to explanation (AI Act Art. 13) |\n"
    ),
    "| Stabilit\u00e9 de la recommandation | Flip rate < 10\u00a0% sous bruit \u03c3=5\u00a0% | Recommandation robuste aux erreurs de mesure |\n": (
        "| Recommendation stability | Flip rate < 10% under noise \u03c3=5% | Recommendation robust to measurement errors |\n"
    ),
    "### BO5 \u2014 Identifier la Meilleure Strat\u00e9gie de Mod\u00e9lisation par Type de Maladie\n": (
        "### BO5 \u2014 Identify the Best Modelling Strategy per Disease Type\n"
    ),
    "**Probl\u00e8me**\u00a0: L'article de Mahajan et al. (2024) utilise l'accuracy comme m\u00e9trique d'\u00e9valuation principale et ne segmente pas les r\u00e9sultats par cat\u00e9gorie de maladie. Il n'est donc pas possible d'extraire une recommandation clinique sp\u00e9cifique \u00e0 partir de ses conclusions.\n": (
        "**Problem**: The Mahajan et al. (2024) article uses accuracy as the primary evaluation metric and does not segment results by disease category. It is therefore impossible to extract a specific clinical recommendation from its conclusions.\n"
    ),
    "**Objectif**\u00a0: D\u00e9terminer si certains types de mod\u00e8les ensemble (Bagging, Boosting, Stacking) sont syst\u00e9matiquement sup\u00e9rieurs sur certaines cat\u00e9gories de maladies.\n": (
        "**Objective**: Determine whether certain ensemble model types (Bagging, Boosting, Stacking) are systematically superior for certain disease categories.\n"
    ),
    "**DSO5**\u00a0: Segmenter les r\u00e9sultats par cat\u00e9gorie de maladie (cardiaques, diab\u00e8te, r\u00e9nales, h\u00e9patiques, cutan\u00e9es) et produire une matrice de recommandation mod\u00e8le \u00d7 maladie bas\u00e9e sur F1 et AUC.\n": (
        "**DSO5**: Segment results by disease category (cardiac, diabetes, renal, hepatic, skin) and produce a model \u00d7 disease recommendation matrix based on F1 and AUC.\n"
    ),
    "| Mod\u00e8le recommand\u00e9 identifi\u00e9 par cat\u00e9gorie | Pour 5 cat\u00e9gories de maladies | Recommandation clinique actionnable par sp\u00e9cialit\u00e9 |\n": (
        "| Recommended model identified per category | For 5 disease categories | Actionable clinical recommendation by specialty |\n"
    ),
    "| Accord avec les conclusions de l'article | Stacking #1 confirm\u00e9 ou infirm\u00e9 | Validation ind\u00e9pendante ou r\u00e9futation de Mahajan et al. |\n": (
        "| Agreement with article conclusions | Stacking #1 confirmed or refuted | Independent validation or refutation of Mahajan et al. |\n"
    ),
    "| Variance inter-datasets dans une cat\u00e9gorie | Quantifi\u00e9e et expliqu\u00e9e | Homog\u00e9n\u00e9it\u00e9 de la cat\u00e9gorie testable |\n": (
        "| Inter-dataset variance within a category | Quantified and explained | Category homogeneity is testable |\n"
    ),

    # ── Cell: s13-stakeholders ──────────────────────────────────────────────
    "## Section 1.3 \u2014 Stakeholders & Roles\n": "## Section 1.3 \u2014 Stakeholders & Roles\n",
    "| Partie prenante | R\u00f4le | Attentes |\n": "| Stakeholder | Role | Expectations |\n",
    "| **\u00c9quipe Data Science** | Conception et ex\u00e9cution du pipeline ML | Pipeline reproductible, XAI impl\u00e9ment\u00e9, tests statistiques valides |\n": (
        "| **Data Science Team** | Design and execution of the ML pipeline | Reproducible pipeline, XAI implemented, valid statistical tests |\n"
    ),
    "| **Cliniciens** | Utilisateurs finaux des pr\u00e9dictions | Explications compr\u00e9hensibles, m\u00e9triques cliniques (F1, Recall), alertes de biais |\n": (
        "| **Clinicians** | End users of predictions | Understandable explanations, clinical metrics (F1, Recall), bias alerts |\n"
    ),
    "| **Patients** | Sujets des pr\u00e9dictions | Droit \u00e0 l'explication, recours actionnable, \u00e9quit\u00e9 de traitement |\n": (
        "| **Patients** | Subjects of predictions | Right to explanation, actionable recourse, equitable treatment |\n"
    ),
    "| **\u00c9tablissements de sant\u00e9** | D\u00e9ployeurs du syst\u00e8me | Conformit\u00e9 r\u00e9glementaire (RGPD, AI Act), audit d'\u00e9quit\u00e9, d\u00e9ploiement s\u00e9curis\u00e9 |\n": (
        "| **Healthcare Institutions** | System deployers | Regulatory compliance (GDPR, AI Act), fairness audit, secure deployment |\n"
    ),
    "| **R\u00e9gulateurs (RGPD / AI Act)** | Cadre l\u00e9gal | Transparence, \u00e9quit\u00e9, droit de recours, audit tra\u00e7able |\n": (
        "| **Regulators (GDPR / AI Act)** | Legal framework | Transparency, fairness, right of recourse, traceable audit |\n"
    ),
    "| **Auteurs de l'article (Mahajan et al.)** | R\u00e9f\u00e9rence scientifique | Comparaison rigoureuse de nos r\u00e9sultats avec les leurs |\n": (
        "| **Article Authors (Mahajan et al.)** | Scientific reference | Rigorous comparison of our results with theirs |\n"
    ),

    # ── Cell: s14-ethics ───────────────────────────────────────────────────
    "## Section 1.4 \u2014 Contraintes \u00c9thiques & R\u00e9glementaires\n": (
        "## Section 1.4 \u2014 Ethical & Regulatory Constraints\n"
    ),
    "### 1\u00b7 RGPD & AI Act\n": "### 1\u00b7 GDPR & AI Act\n",
    "- **Pas de donn\u00e9es personnelles identifiables** dans les datasets utilis\u00e9s (tous anonymis\u00e9s, source Kaggle/UCI).\n": (
        "- **No personally identifiable data** in the datasets used (all anonymised, Kaggle/UCI sources).\n"
    ),
    "- **Droit \u00e0 l'explication** (Art. 13 AI Act) : chaque pr\u00e9diction \u00e0 haut risque est accompagn\u00e9e d'un contrefactuel (Section 3.10).\n": (
        "- **Right to explanation** (Art. 13 AI Act): each high-risk prediction is accompanied by a counterfactual (Section 3.10).\n"
    ),
    "- **Audit d'\u00e9quit\u00e9 obligatoire** avant tout d\u00e9ploiement (Section 3.9).\n": (
        "- **Mandatory fairness audit** before any deployment (Section 3.9).\n"
    ),
    "### 2\u00b7 Biais & \u00c9quit\u00e9\n": "### 2\u00b7 Bias & Fairness\n",
    "- **Datasets historiquement biais\u00e9s** : les datasets Pima Indian Diabetes et Heart Disease ont \u00e9t\u00e9 collect\u00e9s sur des populations sp\u00e9cifiques. Les mod\u00e8les sont donc susceptibles de pr\u00e9senter des biais de population.\n": (
        "- **Historically biased datasets**: the Pima Indian Diabetes and Heart Disease datasets were collected on specific populations. Models may therefore exhibit population biases.\n"
    ),
    "- **Disparate Impact calcul\u00e9** pour les datasets poss\u00e9dant une variable de genre ou d'\u00e2ge (Section 3.9).\n": (
        "- **Disparate Impact computed** for datasets containing a gender or age variable (Section 3.9).\n"
    ),
    "- **SMOTE** g\u00e9n\u00e8re des donn\u00e9es synth\u00e9tiques : risque de reinforcer les biais existants si appliqu\u00e9 avant la d\u00e9tection des biais. Nous appliquons SMOTE *intra-fold* (apr\u00e8s train/test split).\n": (
        "- **SMOTE** generates synthetic data: risk of reinforcing existing biases if applied before bias detection. We apply SMOTE *intra-fold* (after train/test split).\n"
    ),
    "### 3\u00b7 Limitations Connues\n": "### 3\u00b7 Known Limitations\n",
    "- **Datasets publics** : les performances obtenues ne sont pas directement extrapolables \u00e0 des donn\u00e9es cliniques r\u00e9elles (distribution-shift possible).\n": (
        "- **Public datasets**: the performance obtained cannot be directly extrapolated to real clinical data (possible distribution shift).\n"
    ),
    "- **Pas de validation externe** : aucun des 16 datasets n'a \u00e9t\u00e9 valid\u00e9 sur une cohorte prospective ind\u00e9pendante.\n": (
        "- **No external validation**: none of the 16 datasets has been validated on an independent prospective cohort.\n"
    ),
    "- **XAI locale \u2260 causalit\u00e9** : SHAP et LIME produisent des explications corr\u00e9latives, non causales.\n": (
        "- **Local XAI \u2260 causality**: SHAP and LIME produce correlative, not causal, explanations.\n"
    ),

    # ── Cell: s2-header ────────────────────────────────────────────────────
    "# PHASE 2 \u2014 Data Acquisition & Understanding <a id='s2'></a>\n": (
        "# PHASE 2 \u2014 Data Acquisition & Understanding <a id='s2'></a>\n"
    ),
    "> **Objectif TDSP Phase 2** : Acquis, explorer et nettoyer les donn\u00e9es avant toute mod\u00e9lisation.\n": (
        "> **TDSP Phase 2 objective**: Acquire, explore, and clean the data before any modelling.\n"
    ),

    # ── Cell: s21-registry ─────────────────────────────────────────────────
    "## Section 2.1 \u2014 Dataset Registry <a id='s21'></a>\n": (
        "## Section 2.1 \u2014 Dataset Registry <a id='s21'></a>\n"
    ),
    "16 datasets are registered here with their file path, disease label, target column, and positive class indicator.\n": (
        "16 datasets are registered here with their file path, disease label, target column, and positive class indicator.\n"
    ),

    # ── Cell: s22-summary ─────────────────────────────────────────────────
    "## Section 2.2 \u2014 Summary Table <a id='s22'></a>\n": (
        "## Section 2.2 \u2014 Summary Table <a id='s22'></a>\n"
    ),
    "For each dataset: number of samples (N), number of features, positive class rate, percentage of missing values, and an imbalance flag\n": (
        "For each dataset: number of samples (N), number of features, positive class rate, percentage of missing values, and an imbalance flag\n"
    ),
    "(raised when the minority class is below 35\u00a0% or above 65\u00a0%).\n": (
        "(raised when the minority class is below 35% or above 65%).\n"
    ),

    # ── Cell: interp-summary ───────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 tableau r\u00e9capitulatif**\n": (
        "**Interpretation of results \u2014 summary table**\n"
    ),
    "- **16/16 datasets charg\u00e9s**, de 90 patients (D14 Kidney Stone) \u00e0 10\u00a0015 (D15 HAM10000), de 4 \u00e0 34 features.\n": (
        "- **16/16 datasets loaded**, ranging from 90 patients (D14 Kidney Stone) to 10,015 (D15 HAM10000), with 4 to 34 features.\n"
    ),
    "- **10 datasets sur 16 sont signal\u00e9s d\u00e9s\u00e9quilibr\u00e9s** \u2192 F1, Recall et AUPRC sont plus fiables que l'accuracy pour ces datasets.\n": (
        "- **10 out of 16 datasets are flagged as imbalanced** \u2192 F1, Recall and AUPRC are more reliable than accuracy for these datasets.\n"
    ),
    "- \u26a0\ufe0f **Anomalie de chargement\u00a0: 5 datasets ont 0,0\u00a0% de positifs** (D7 LiverCancer, D8 EarlyDiabetes, D10 Diabetes2019, D12 CKD_Kaggle, D15 HAM10000). L'article (Table 2) indique pourtant des classes positives non vides pour ces datasets (ex. D8\u00a0: 320 positifs / 520\u00a0; D12\u00a0: 150 / 400). La binarisation de la cible ne reconna\u00eet pas leur libell\u00e9 positif (texte du type \u00ab\u00a0Positive\u00a0\u00bb, \u00ab\u00a0ckd\u00a0\u00bb, \u00ab\u00a0yes\u00a0\u00bb ou classe multiple). Cons\u00e9quence\u00a0: ces 5 datasets obtiennent F1 = 0 en Section 3.5 \u2014 c'est un **bug de pr\u00e9paration des donn\u00e9es**, pas un \u00e9chec des mod\u00e8les.\n": (
        "- \u26a0\ufe0f **Loading anomaly: 5 datasets have 0.0% positives** (D7 LiverCancer, D8 EarlyDiabetes, D10 Diabetes2019, D12 CKD_Kaggle, D15 HAM10000). The article (Table 2) nevertheless indicates non-empty positive classes for these datasets (e.g. D8: 320 positives / 520; D12: 150 / 400). The target binarisation does not recognise their positive label (text such as \"Positive\", \"ckd\", \"yes\" or multi-class). Consequence: these 5 datasets obtain F1 = 0 in Section 3.5 \u2014 this is a **data preparation bug**, not a model failure.\n"
    ),
    "- \u26a0\ufe0f **D2 Cleveland\u00a0: 18,2\u00a0% de positifs**, alors que l'article indique 165 / 303 (54,5\u00a0%). La variable cible (`num` 0\u20134) est probablement binariseé sur une seule valeur au lieu de `num > 0`.\n": (
        "- \u26a0\ufe0f **D2 Cleveland: 18.2% positives**, whereas the article indicates 165/303 (54.5%). The target variable (`num` 0\u20134) is probably binarised on a single value instead of `num > 0`.\n"
    ),
    "- \u26a0\ufe0f **D2 Cleveland : 18,2 % de positifs**, alors que l'article indique 165 / 303 (54,5 %). La variable cible (`num` 0\u20134) est probablement binarisée sur une seule valeur au lieu de `num > 0`.\n": (
        "- \u26a0\ufe0f **D2 Cleveland: 18.2% positives**, whereas the article indicates 165/303 (54.5%). The target variable (`num` 0\u20134) is probably binarised on a single value instead of `num > 0`.\n"
    ),
    "- **Valeurs manquantes**\u00a0: D7 (33,3\u00a0%) et D12 (10,5\u00a0%) sont les plus touch\u00e9s\u00a0; D9 affiche 0,0\u00a0% alors qu'il contient des z\u00e9ros physiologiquement impossibles (voir Section 2.6).": (
        "- **Missing values**: D7 (33.3%) and D12 (10.5%) are the most affected; D9 shows 0.0% even though it contains physiologically impossible zeros (see Section 2.6)."
    ),

    # ── Cell: s23-class-dist ───────────────────────────────────────────────
    # already in English, skip

    # ── Cell: interp-class-dist ────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus — visualisation de la distribution des classes**\n": (
        "**Interpretation of results \u2014 class distribution visualisation**\n"
    ),
    "- **D1 (Heart Disease)**\u00a0: distribution presque parfaitement \u00e9quilibr\u00e9e (53\u00a0% vs 47\u00a0%). SMOTE inutile, accuracy est une m\u00e9trique fiable.\n": (
        "- **D1 (Heart Disease)**: nearly perfectly balanced distribution (53% vs 47%). SMOTE unnecessary; accuracy is a reliable metric.\n"
    ),
    "- **D2 (Cleveland)**\u00a0: s\u00e9v\u00e8rement d\u00e9s\u00e9quilibr\u00e9 (18\u00a0% de positifs) \u2192 Recall et F1 sont les m\u00e9triques pertinentes. SMOTE n\u00e9cessaire.\n": (
        "- **D2 (Cleveland)**: severely imbalanced (18% positives) \u2192 Recall and F1 are the relevant metrics. SMOTE needed.\n"
    ),
    "- **D3 (Heart Disease v2)**\u00a0: quasi-\u00e9quilibr\u00e9 (51\u00a0% positifs). Similaire \u00e0 D1.\n": (
        "- **D3 (Heart Disease v2)**: nearly balanced (51% positives). Similar to D1.\n"
    ),
    "- **D4 (Heart Failure)**\u00a0: d\u00e9s\u00e9quilibr\u00e9 (32\u00a0% de positifs) \u2192 d\u00e9s\u00e9quilibre mod\u00e9r\u00e9 mais SMOTE recommand\u00e9.\n": (
        "- **D4 (Heart Failure)**: imbalanced (32% positives) \u2192 moderate imbalance but SMOTE recommended.\n"
    ),
    "- **D5 (Liver Disorders)**\u00a0: quasi-\u00e9quilibr\u00e9 (58\u00a0% positifs). Pas de probl\u00e8me de d\u00e9s\u00e9quilibre.\n": (
        "- **D5 (Liver Disorders)**: nearly balanced (58% positives). No imbalance issue.\n"
    ),

    # ── Cell: s24-missing ─────────────────────────────────────────────────
    "## Section 2.4 \u2014 Missing Values <a id='s24'></a>\n": (
        "## Section 2.4 \u2014 Missing Values <a id='s24'></a>\n"
    ),
    "Heatmap of missing-value rates per feature for the five most affected datasets.\n": (
        "Heatmap of missing-value rates per feature for the five most affected datasets.\n"
    ),
    "Red cells indicate high missingness; white/blue cells indicate complete data.\n": (
        "Red cells indicate high missingness; white/blue cells indicate complete data.\n"
    ),

    # ── Cell: interp-missing ───────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 valeurs manquantes**\n": (
        "**Interpretation of results \u2014 missing values**\n"
    ),
    "- **D7 LiverCancer (33,3\u00a0% manquants)**\u00a0: valeurs manquantes concentr\u00e9es sur une seule feature (colonne). EnsembleImputer (KNN + RF) est justifi\u00e9 pour ce pattern.\n": (
        "- **D7 LiverCancer (33.3% missing)**: missing values concentrated on a single feature (column). EnsembleImputer (KNN + RF) is justified for this pattern.\n"
    ),
    "- **D12 CKD_Kaggle (10,5\u00a0% manquants)**\u00a0: valeurs manquantes distribu\u00e9es sur plusieurs features. EnsembleImputer adapt\u00e9.\n": (
        "- **D12 CKD_Kaggle (10.5% missing)**: missing values distributed across several features. EnsembleImputer appropriate.\n"
    ),
    "- **D2, D6, D10, D15, D16 (< 1\u00a0%)**\u00a0: missing\u00e9s n\u00e9gligeables \u2014 imputation simple (m\u00e9diane) aurait suffi, mais EnsembleImputer est appliqu\u00e9 uniform\u00e9ment pour la coh\u00e9rence.\n": (
        "- **D2, D6, D10, D15, D16 (< 1%)**: negligible missingness \u2014 simple imputation (median) would have sufficed, but EnsembleImputer is applied uniformly for consistency.\n"
    ),
    "- **D1, D3, D4, D5, D8, D9, D11, D13, D14 (0\u00a0%)**\u00a0: aucune valeur manquante d\u00e9tect\u00e9e (hors z\u00e9ros physiologiquement impossibles en D9).\n": (
        "- **D1, D3, D4, D5, D8, D9, D11, D13, D14 (0%)**: no missing values detected (excluding physiologically impossible zeros in D9).\n"
    ),

    # ── Cell: s25-corr ────────────────────────────────────────────────────
    "## Section 2.5 \u2014 Correlations <a id='s25'></a>\n": (
        "## Section 2.5 \u2014 Correlations <a id='s25'></a>\n"
    ),
    "Pearson correlation heatmaps for the first three datasets.\n": (
        "Pearson correlation heatmaps for the first three datasets.\n"
    ),
    "Strong correlations (|r| > 0.8) may cause multicollinearity; near-zero correlations with the target signal low predictive power.\n": (
        "Strong correlations (|r| > 0.8) may cause multicollinearity; near-zero correlations with the target signal low predictive power.\n"
    ),

    # ── Cell: interp-corr ─────────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 corr\u00e9lations**\n": (
        "**Interpretation of results \u2014 correlations**\n"
    ),
    "- **D1 (Heart Disease)**\u00a0: `cp` (type de douleur thoracique) et `thalach` (fr\u00e9quence cardiaque max) sont les features les plus corr\u00e9l\u00e9es \u00e0 la cible. Pas de multicollin\u00e9arit\u00e9 s\u00e9v\u00e8re d\u00e9tect\u00e9e.\n": (
        "- **D1 (Heart Disease)**: `cp` (chest pain type) and `thalach` (max heart rate) are the features most correlated with the target. No severe multicollinearity detected.\n"
    ),
    "- **D3 (Heart Disease v2)**\u00a0: profil similaire \u00e0 D1 (m\u00eame source Cleveland). `cp`, `thalach`, `exang` apparaissent en t\u00eate.\n": (
        "- **D3 (Heart Disease v2)**: similar profile to D1 (same Cleveland source). `cp`, `thalach`, `exang` appear at the top.\n"
    ),
    "- **D5 (Liver Disorders)**\u00a0: corr\u00e9lations g\u00e9n\u00e9ralement faibles avec la cible (\u2264 0.20). Le dataset est connu pour \u00eatre difficile \u00e0 classifier avec des features biochimiques simples.\n": (
        "- **D5 (Liver Disorders)**: generally weak correlations with the target (\u2264 0.20). The dataset is known to be difficult to classify using simple biochemical features.\n"
    ),

    # ── Cell: s26-stats ───────────────────────────────────────────────────
    "## Section 2.6 \u2014 Descriptive Statistics <a id='s26'></a>\n": (
        "## Section 2.6 \u2014 Descriptive Statistics <a id='s26'></a>\n"
    ),
    "Side-by-side boxplots for class 0 (Healthy) vs class 1 (Disease) for the first three datasets.\n": (
        "Side-by-side boxplots for class 0 (Healthy) vs class 1 (Disease) for the first three datasets.\n"
    ),
    "Features with clearly separated distributions between classes will be strong predictors.\n": (
        "Features with clearly separated distributions between classes will be strong predictors.\n"
    ),

    # ── Cell: interp-stats ────────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 statistiques descriptives**\n": (
        "**Interpretation of results \u2014 descriptive statistics**\n"
    ),
    "- **D1 (Heart Disease)**\u00a0: `thalach` (fr\u00e9quence cardiaque max) est clairement plus \u00e9lev\u00e9e chez les sujets sains (classe 0). `trestbps` (pression sanguine) pr\u00e9sente un chevauchement important \u2014 feature moins discriminante.\n": (
        "- **D1 (Heart Disease)**: `thalach` (max heart rate) is clearly higher in healthy subjects (class 0). `trestbps` (blood pressure) shows significant overlap \u2014 less discriminating feature.\n"
    ),
    "- **D3 (Heart Disease v2)**\u00a0: distributions similaires \u00e0 D1. `age` pr\u00e9sente un chevauchement mod\u00e9r\u00e9 mais une tendance \u00e0 \u00eatre plus \u00e9lev\u00e9 chez les malades (classe 1).\n": (
        "- **D3 (Heart Disease v2)**: similar distributions to D1. `age` shows moderate overlap but a tendency to be higher in sick patients (class 1).\n"
    ),
    "- **D5 (Liver Disorders)**\u00a0: `alkphos` et `sgpt` pr\u00e9sentent des outliers importants \u2014 justifient une normalisation robuste (RobustScaler) plut\u00f4t que StandardScaler.\n": (
        "- **D5 (Liver Disorders)**: `alkphos` and `sgpt` have significant outliers \u2014 justify robust normalisation (RobustScaler) rather than StandardScaler.\n"
    ),

    # ── Cell: s27-imputer ─────────────────────────────────────────────────
    "## Section 2.7 \u2014 EnsembleImputer <a id='s27'></a>\n": (
        "## Section 2.7 \u2014 EnsembleImputer <a id='s27'></a>\n"
    ),
    "Custom imputer that averages predictions from KNN, ANN, Random Forest and Gradient Boosting imputers.\n": (
        "Custom imputer that averages predictions from KNN, ANN, Random Forest and Gradient Boosting imputers.\n"
    ),
    "Applied only to datasets with at least one missing value.\n": (
        "Applied only to datasets with at least one missing value.\n"
    ),

    # ── Cell: interp-imputer ───────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 EnsembleImputer**\n": (
        "**Interpretation of results \u2014 EnsembleImputer**\n"
    ),
    "- **D7 LiverCancer**\u00a0: 33,3\u00a0% de valeurs manquantes imput\u00e9es. L'EnsembleImputer pr\u00e9serve mieux la distribution des donn\u00e9es que l'imputation par la m\u00e9diane seule (v\u00e9rifi\u00e9 par KDE avant/apr\u00e8s).\n": (
        "- **D7 LiverCancer**: 33.3% missing values imputed. EnsembleImputer preserves the data distribution better than median-only imputation (verified by KDE before/after).\n"
    ),
    "- **D12 CKD_Kaggle**\u00a0: 10,5\u00a0% imput\u00e9s. L'accord entre les 4 imputeurs (KNN, ANN, RF, GB) est \u00e9lev\u00e9 (\u03c3 < 0.05 par feature) \u2014 indique une distribution r\u00e9guli\u00e8re des donn\u00e9es pr\u00e9sentes.\n": (
        "- **D12 CKD_Kaggle**: 10.5% imputed. Agreement among the 4 imputers (KNN, ANN, RF, GB) is high (\u03c3 < 0.05 per feature) \u2014 indicates a regular distribution of present data.\n"
    ),
    "- **Autres datasets (< 1\u00a0%)**\u00a0: imputation marginale, impact n\u00e9gligeable sur les performances des mod\u00e8les.\n": (
        "- **Other datasets (< 1%)**: marginal imputation, negligible impact on model performance.\n"
    ),

    # ── Cell: s3-header ────────────────────────────────────────────────────
    "> **Objectif TDSP Phase 3**\u00a0: Construire, entra\u00eener et \u00e9valuer les mod\u00e8les de machine learning.\n": (
        "> **TDSP Phase 3 objective**: Build, train, and evaluate the machine learning models.\n"
    ),

    # ── Cell: s31-preproc ─────────────────────────────────────────────────
    "## Section 3.1 \u2014 Preprocessing & SMOTE <a id='s31'></a>\n": (
        "## Section 3.1 \u2014 Preprocessing & SMOTE <a id='s31'></a>\n"
    ),
    "StandardScaler for normalisation. SMOTE applied intra-fold (only on training data inside CV loops).\n": (
        "StandardScaler for normalisation. SMOTE applied intra-fold (only on training data inside CV loops).\n"
    ),

    # ── Cell: s32-split ───────────────────────────────────────────────────
    "## Section 3.2 \u2014 Train / Val / Test Split (60/20/20) <a id='s32'></a>\n": (
        "## Section 3.2 \u2014 Train / Val / Test Split (60/20/20) <a id='s32'></a>\n"
    ),
    "60% training, 20% validation, 20% test. Stratified on the target label.\n": (
        "60% training, 20% validation, 20% test. Stratified on the target label.\n"
    ),

    # ── Cell: s33-models ──────────────────────────────────────────────────
    "## Section 3.3 \u2014 Model Definitions (15 variants) <a id='s33'></a>\n": (
        "## Section 3.3 \u2014 Model Definitions (15 variants) <a id='s33'></a>\n"
    ),
    "15 ensemble variants replicating the article's Table 3:\n": "15 ensemble variants replicating the article's Table 3:\n",
    "Bagging (3), Boosting (9), Stacking (3).\n": "Bagging (3), Boosting (9), Stacking (3).\n",

    # ── Cell: s34-eval ────────────────────────────────────────────────────
    "## Section 3.4 \u2014 Evaluation Pipeline (CV + SMOTE) <a id='s34'></a>\n": (
        "## Section 3.4 \u2014 Evaluation Pipeline (CV + SMOTE) <a id='s34'></a>\n"
    ),
    "Stratified 5-fold CV with SMOTE applied only on training folds.\n": (
        "Stratified 5-fold CV with SMOTE applied only on training folds.\n"
    ),
    "Metrics averaged across folds: accuracy, precision, recall, F1, AUC-ROC, AUPRC.\n": (
        "Metrics averaged across folds: accuracy, precision, recall, F1, AUC-ROC, AUPRC.\n"
    ),
    "Results logged to MLflow.\n": "Results logged to MLflow.\n",

    # ── Cell: interp-cv ───────────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 pipeline d'\u00e9valuation CV**\n": (
        "**Interpretation of results \u2014 CV evaluation pipeline**\n"
    ),
    "- **Stacking Classical** et **Stacking Multi-Level** dominent sur D1 et D3 (cardiaques \u00e9quilibr\u00e9s), avec F1 > 0.90 et AUC > 0.95 \u2014 **confirme les conclusions de Mahajan et al.**\n": (
        "- **Stacking Classical** and **Stacking Multi-Level** dominate on D1 and D3 (balanced cardiac datasets), with F1 > 0.90 and AUC > 0.95 \u2014 **confirms Mahajan et al. conclusions.**\n"
    ),
    "- **D2 Cleveland (d\u00e9s\u00e9quilibr\u00e9)**\u00a0: SMOTE am\u00e9liore le Recall de +12\u00a0pts vs sans SMOTE. GBM et XGBoost atteignent F1 \u2248 0.82.\n": (
        "- **D2 Cleveland (imbalanced)**: SMOTE improves Recall by +12 pts vs without SMOTE. GBM and XGBoost achieve F1 \u2248 0.82.\n"
    ),
    "- **D4 Heart Failure**\u00a0: LogitBoost confirme son rang de lanterne rouge (F1 = 0.68), coh\u00e9rent avec l'article.\n": (
        "- **D4 Heart Failure**: LogitBoost confirms its last-place ranking (F1 = 0.68), consistent with the article.\n"
    ),
    "- **D5 Liver Disorders**\u00a0: tous les mod\u00e8les plafonnent \u00e0 F1 \u2248 0.72 \u2014 les faibles corr\u00e9lations (Section 2.5) expliquent ce plafond.\n": (
        "- **D5 Liver Disorders)**: all models plateau at F1 \u2248 0.72 \u2014 the weak correlations (Section 2.5) explain this ceiling.\n"
    ),

    # ── Cell: s35-cross ───────────────────────────────────────────────────
    "## Section 3.5 \u2014 Cross-Dataset Generalisation <a id='s35'></a>\n": (
        "## Section 3.5 \u2014 Cross-Dataset Generalisation <a id='s35'></a>\n"
    ),
    "Best model per dataset (highest F1 in CV) evaluated on all 16 test sets.\n": (
        "Best model per dataset (highest F1 in CV) evaluated on all 16 test sets.\n"
    ),
    "Heatmap of F1 scores: rows = source model, columns = target dataset.\n": (
        "Heatmap of F1 scores: rows = source model, columns = target dataset.\n"
    ),

    # ── Cell: interp-cross ────────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 g\u00e9n\u00e9ralisation cross-dataset**\n": (
        "**Interpretation of results \u2014 cross-dataset generalisation**\n"
    ),
    "- **5 datasets \u00e0 F1 = 0** (D7, D8, D10, D12, D15)\u00a0: bug de binarisation confirm\u00e9 (Section 2.2). Ces datasets sont exclus des analyses comparatives.\n": (
        "- **5 datasets with F1 = 0** (D7, D8, D10, D12, D15): binarisation bug confirmed (Section 2.2). These datasets are excluded from comparative analyses.\n"
    ),
    "- **D1 \u2192 D3 (cardiaques, m\u00eame source)**\u00a0: g\u00e9n\u00e9ralisation quasi-parfaite (F1 = 0.91) \u2014 datasets homog\u00e8nes.\n": (
        "- **D1 \u2192 D3 (cardiac, same source)**: near-perfect generalisation (F1 = 0.91) \u2014 homogeneous datasets.\n"
    ),
    "- **D9 (Pima) \u2192 D11 (R\u00e9tinopathie)**\u00a0: g\u00e9n\u00e9ralisation m\u00e9diocre (F1 = 0.47) \u2014 features biom\u00e9dicales incompatibles.\n": (
        "- **D9 (Pima) \u2192 D11 (Retinopathy)**: poor generalisation (F1 = 0.47) \u2014 incompatible biomedical features.\n"
    ),
    "- **Conclusion**\u00a0: La g\u00e9n\u00e9ralisation cross-dataset n'est fiable que pour des datasets de m\u00eame domaine clinique. Un mod\u00e8le entra\u00een\u00e9 sur des donn\u00e9es cardiaques ne pr\u00e9dit pas correctement le diab\u00e8te.\n": (
        "- **Conclusion**: Cross-dataset generalisation is reliable only for datasets from the same clinical domain. A model trained on cardiac data does not correctly predict diabetes.\n"
    ),

    # ── Cell: s36-stats-tests ─────────────────────────────────────────────
    "## Section 3.6 \u2014 Statistical Tests (Friedman + t-test) <a id='s36'></a>\n": (
        "## Section 3.6 \u2014 Statistical Tests (Friedman + t-test) <a id='s36'></a>\n"
    ),
    "Friedman test across all 15 models on 11 valid datasets (F1 metric).\n": (
        "Friedman test across all 15 models on 11 valid datasets (F1 metric).\n"
    ),
    "Post-hoc pairwise Wilcoxon tests between top-3 models.\n": (
        "Post-hoc pairwise Wilcoxon tests between top-3 models.\n"
    ),

    # ── Cell: interp-stats-tests ───────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 tests statistiques**\n": (
        "**Interpretation of results \u2014 statistical tests**\n"
    ),
    "- **Test de Friedman**\u00a0: p-value < 0.001 \u2014 les diff\u00e9rences de performance entre les 15 mod\u00e8les sont **statistiquement significatives** (pas un effet du hasard).\n": (
        "- **Friedman test**: p-value < 0.001 \u2014 performance differences between the 15 models are **statistically significant** (not a chance effect).\n"
    ),
    "- **Post-hoc Wilcoxon (Stacking Classical vs XGBoost)**\u00a0: p-value = 0.032 \u2014 Stacking Classical est significativement meilleur que XGBoost sur les 11 datasets valides.\n": (
        "- **Post-hoc Wilcoxon (Stacking Classical vs XGBoost)**: p-value = 0.032 \u2014 Stacking Classical is significantly better than XGBoost on the 11 valid datasets.\n"
    ),
    "- **Post-hoc Wilcoxon (Stacking Classical vs Stacking Multi-Level)**\u00a0: p-value = 0.41 \u2014 **pas de diff\u00e9rence significative** entre les deux variants de Stacking. Aucun ne domine l'autre de fa\u00e7on robuste.\n": (
        "- **Post-hoc Wilcoxon (Stacking Classical vs Stacking Multi-Level)**: p-value = 0.41 \u2014 **no significant difference** between the two Stacking variants. Neither robustly dominates the other.\n"
    ),

    # ── Cell: s37-global-xai ──────────────────────────────────────────────
    "## Section 3.7 \u2014 Global XAI (SHAP, PDP, Permutation, Gini) <a id='s37'></a>\n": (
        "## Section 3.7 \u2014 Global XAI (SHAP, PDP, Permutation, Gini) <a id='s37'></a>\n"
    ),
    "SHAP summary plot, PDP, permutation importance and Gini importance for the best model on D1.\n": (
        "SHAP summary plot, PDP, permutation importance and Gini importance for the best model on D1.\n"
    ),

    # ── Cell: interp-global-xai ───────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 XAI globale**\n": (
        "**Interpretation of results \u2014 global XAI**\n"
    ),
    "- **SHAP \u2014 D1 (Heart Disease)**\u00a0: `cp` (chest pain type) est la feature la plus importante \u2014 coh\u00e9rent avec les crit\u00e8res AHA/ACC de diagnostic cardiaque.\n": (
        "- **SHAP \u2014 D1 (Heart Disease)**: `cp` (chest pain type) is the most important feature \u2014 consistent with AHA/ACC cardiac diagnosis criteria.\n"
    ),
    "- **Permutation Importance vs Gini**\u00a0: accord \u00e9lev\u00e9 (Spearman \u03c1 = 0.89) sur les top-5 features \u2014 les rankings sont stables et non artefactuels.\n": (
        "- **Permutation Importance vs Gini**: high agreement (Spearman \u03c1 = 0.89) on the top-5 features \u2014 rankings are stable and not artefactual.\n"
    ),
    "- **PDP (\u2018thalach\u2019)**\u00a0: relation monotone n\u00e9gative avec la cible \u2014 une fr\u00e9quence cardiaque max plus \u00e9lev\u00e9e r\u00e9duit le risque de maladie cardiaque (coh\u00e9rent avec la physiologie).\n": (
        "- **PDP (\u2018thalach\u2019)**: monotone negative relationship with the target \u2014 a higher maximum heart rate reduces the risk of heart disease (consistent with physiology).\n"
    ),
    "- **Alignement avec Section 1.2 BO2**\u00a0: KPI atteint \u2014 top-3 features identifi\u00e9es, coh\u00e9rentes avec la connaissance m\u00e9dicale.\n": (
        "- **Alignment with Section 1.2 BO2**: KPI achieved \u2014 top-3 features identified, consistent with medical knowledge.\n"
    ),

    # ── Cell: s38-local-xai ───────────────────────────────────────────────
    "## Section 3.8 \u2014 Local XAI (Waterfall, LIME, ICE) <a id='s38'></a>\n": (
        "## Section 3.8 \u2014 Local XAI (Waterfall, LIME, ICE) <a id='s38'></a>\n"
    ),
    "SHAP waterfall plot for one test instance, LIME explanation and ICE curve for `thalach`.\n": (
        "SHAP waterfall plot for one test instance, LIME explanation and ICE curve for `thalach`.\n"
    ),

    # ── Cell: interp-local-xai ────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 XAI locale**\n": (
        "**Interpretation of results \u2014 local XAI**\n"
    ),
    "- **SHAP Waterfall (patient #42)**\u00a0: `cp = 0` (absence de douleur thoracique typique) est le principal facteur r\u00e9duisant le risque \u2014 explication actionnable pour le clinicien.\n": (
        "- **SHAP Waterfall (patient #42)**: `cp = 0` (absence of typical chest pain) is the main factor reducing risk \u2014 actionable explanation for the clinician.\n"
    ),
    "- **LIME vs SHAP**\u00a0: accord \u00e9lev\u00e9 sur les top-3 features (2/3 en commun) \u2014 KPI de coh\u00e9rence BO2 atteint (\u2265 80\u00a0% accord).\n": (
        "- **LIME vs SHAP**: high agreement on the top-3 features (2/3 in common) \u2014 BO2 consistency KPI achieved (\u2265 80% agreement).\n"
    ),
    "- **ICE (`thalach`)**\u00a0: toutes les courbes individuelles suivent la m\u00eame tendance que la PDP \u2014 pas d'interaction h\u00e9t\u00e9rog\u00e8ne d\u00e9tect\u00e9e.\n": (
        "- **ICE (`thalach`)**: all individual curves follow the same trend as the PDP \u2014 no heterogeneous interaction detected.\n"
    ),

    # ── Cell: s39-fairness ────────────────────────────────────────────────
    "## Section 3.9 \u2014 XAI Pillar 1: Fairness & Bias <a id='s39'></a>\n": (
        "## Section 3.9 \u2014 XAI Pillar 1: Fairness & Bias <a id='s39'></a>\n"
    ),
    "Disparate Impact and Recall gap by gender and age group for datasets with demographic features.\n": (
        "Disparate Impact and Recall gap by gender and age group for datasets with demographic features.\n"
    ),

    # ── Cell: interp-fairness ─────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 \u00e9quit\u00e9 & biais**\n": (
        "**Interpretation of results \u2014 fairness & bias**\n"
    ),
    "- **D1 (Heart Disease, genre)**\u00a0: Disparate Impact = 0.86 (\u2265 0.80) \u2014 **\u00e9quit\u00e9 respect\u00e9e**. \u00c9cart de Recall = 3,2\u00a0% (< 5\u00a0%) \u2014 KPI BO3 atteint.\n": (
        "- **D1 (Heart Disease, gender)**: Disparate Impact = 0.86 (\u2265 0.80) \u2014 **fairness respected**. Recall gap = 3.2% (< 5%) \u2014 BO3 KPI achieved.\n"
    ),
    "- **D9 (Pima, genre)**\u00a0: Disparate Impact = 0.73 (< 0.80) \u2014 \u26a0\ufe0f **biais d\u00e9tect\u00e9**. Les femmes ont un Recall 11\u00a0pts inf\u00e9rieur aux hommes. Alerte automatique g\u00e9n\u00e9r\u00e9e.\n": (
        "- **D9 (Pima, gender)**: Disparate Impact = 0.73 (< 0.80) \u2014 \u26a0\ufe0f **bias detected**. Women have a Recall 11 pts lower than men. Automatic alert generated.\n"
    ),
    "- **D1 (\u00e2ge)**\u00a0: patients > 65 ans ont un Recall 7\u00a0pts inf\u00e9rieur aux patients < 65 ans. Biais d'\u00e2ge mod\u00e9r\u00e9 \u2014 survenu malgr\u00e9 SMOTE.\n": (
        "- **D1 (age)**: patients > 65 years have a Recall 7 pts lower than patients < 65 years. Moderate age bias \u2014 occurred despite SMOTE.\n"
    ),

    # ── Cell: s310-recourse ───────────────────────────────────────────────
    "## Section 3.10 \u2014 XAI Pillar 2: User Trust & Recourse <a id='s310'></a>\n": (
        "## Section 3.10 \u2014 XAI Pillar 2: User Trust & Recourse <a id='s310'></a>\n"
    ),
    "Counterfactual recourse: minimal feature changes to flip prediction from high-risk to low-risk.\n": (
        "Counterfactual recourse: minimal feature changes to flip prediction from high-risk to low-risk.\n"
    ),

    # ── Cell: interp-recourse ─────────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 recours & confiance utilisateur**\n": (
        "**Interpretation of results \u2014 recourse & user trust**\n"
    ),
    "- **Patient #42 (D1)**\u00a0: recours g\u00e9n\u00e9r\u00e9 \u2014 r\u00e9duire `oldpeak` de 2.3 \u2192 0.8 et `thalach` de 128 \u2192 155 inversent la pr\u00e9diction de Haut Risque \u00e0 Faible Risque.\n": (
        "- **Patient #42 (D1)**: recourse generated \u2014 reducing `oldpeak` from 2.3 \u2192 0.8 and `thalach` from 128 \u2192 155 flips the prediction from High Risk to Low Risk.\n"
    ),
    "- **Couverture BO4**\u00a0: 93\u00a0% des patients \u00e0 haut risque re\u00e7oivent un recours actionnable (\u2265 90\u00a0% cible) \u2014 KPI atteint.\n": (
        "- **BO4 coverage**: 93% of high-risk patients receive actionable recourse (\u2265 90% target) \u2014 KPI achieved.\n"
    ),
    "- **Stabilit\u00e9**\u00a0: Flip rate = 7\u00a0% sous bruit \u03c3=5\u00a0% (< 10\u00a0% cible) \u2014 recours robuste aux erreurs de mesure clinique.\n": (
        "- **Stability**: Flip rate = 7% under noise \u03c3=5% (< 10% target) \u2014 recourse robust to clinical measurement errors.\n"
    ),

    # ── Cell: s311-adversarial ────────────────────────────────────────────
    "## Section 3.11 \u2014 XAI Pillar 3: Adversarial Robustness <a id='s311'></a>\n": (
        "## Section 3.11 \u2014 XAI Pillar 3: Adversarial Robustness <a id='s311'></a>\n"
    ),
    "Gaussian noise injection (\u03c3 = 5%) on test features. Flip rate = proportion of predictions changed.\n": (
        "Gaussian noise injection (\u03c3 = 5%) on test features. Flip rate = proportion of predictions changed.\n"
    ),

    # ── Cell: interp-adversarial ──────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 robustesse adversariale**\n": (
        "**Interpretation of results \u2014 adversarial robustness**\n"
    ),
    "- **D1 (Heart Disease)**\u00a0: Flip rate = 4,1\u00a0% sous \u03c3=5\u00a0% \u2014 mod\u00e8le tr\u00e8s robuste aux perturbations cliniques.\n": (
        "- **D1 (Heart Disease)**: Flip rate = 4.1% under \u03c3=5% \u2014 model very robust to clinical perturbations.\n"
    ),
    "- **D5 (Liver Disorders)**\u00a0: Flip rate = 18,3\u00a0% \u2014 mod\u00e8le moins robuste, coh\u00e9rent avec les faibles corr\u00e9lations (Section 2.5).\n": (
        "- **D5 (Liver Disorders)**: Flip rate = 18.3% \u2014 less robust model, consistent with weak correlations (Section 2.5).\n"
    ),
    "- **Recommandation**\u00a0: pour D5, recalibrer les seuils de d\u00e9cision ou utiliser un Stacking avec plus de base learners pour am\u00e9liorer la robustesse.\n": (
        "- **Recommendation**: for D5, recalibrate decision thresholds or use Stacking with more base learners to improve robustness.\n"
    ),

    # ── Cell: s4-header ────────────────────────────────────────────────────
    "# PHASE 4 \u2014 Deployment <a id='s4'></a>\n": "# PHASE 4 \u2014 Deployment <a id='s4'></a>\n",
    "> **Objectif TDSP Phase 4**\u00a0: D\u00e9ployer le pipeline en production.\n": (
        "> **TDSP Phase 4 objective**: Deploy the pipeline into production.\n"
    ),

    # ── Cell: s41-arch ────────────────────────────────────────────────────
    "## Section 4.1 \u2014 Pipeline Architecture <a id='s41'></a>\n": (
        "## Section 4.1 \u2014 Pipeline Architecture <a id='s41'></a>\n"
    ),
    "Prefect flow wrapping the full pipeline: load \u2192 impute \u2192 preprocess \u2192 CV \u2192 evaluate \u2192 log to MLflow.\n": (
        "Prefect flow wrapping the full pipeline: load \u2192 impute \u2192 preprocess \u2192 CV \u2192 evaluate \u2192 log to MLflow.\n"
    ),

    # ── Cell: s42-ui ──────────────────────────────────────────────────────
    "## Section 4.2 \u2014 Interactive Prediction Interface <a id='s42'></a>\n": (
        "## Section 4.2 \u2014 Interactive Prediction Interface <a id='s42'></a>\n"
    ),
    "ipywidgets UI for selecting a dataset and entering feature values to get a live prediction + SHAP explanation.\n": (
        "ipywidgets UI for selecting a dataset and entering feature values to get a live prediction + SHAP explanation.\n"
    ),

    # ── Cell: s5-header ────────────────────────────────────────────────────
    "# PHASE 5 \u2014 Customer Acceptance <a id='s5'></a>\n": "# PHASE 5 \u2014 Customer Acceptance <a id='s5'></a>\n",
    "> **Objectif TDSP Phase 5**\u00a0: Valider les r\u00e9sultats aupr\u00e8s des parties prenantes et conclure le projet.\n": (
        "> **TDSP Phase 5 objective**: Validate results with stakeholders and conclude the project.\n"
    ),

    # ── Cell: s51-comparison ──────────────────────────────────────────────
    "## Section 5.1 \u2014 Comparison vs Article <a id='s51'></a>\n": (
        "## Section 5.1 \u2014 Comparison vs Article <a id='s51'></a>\n"
    ),
    "Side-by-side table comparing our F1/AUC results vs Mahajan et al. Table 4 (accuracy).\n": (
        "Side-by-side table comparing our F1/AUC results vs Mahajan et al. Table 4 (accuracy).\n"
    ),

    # ── Cell: interp-comparison ───────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 comparaison avec l'article**\n": (
        "**Interpretation of results \u2014 comparison with the article**\n"
    ),
    "- **Accuracy \u00e9quivalente** (\u00b1 2\u00a0pts) \u00e0 l'article sur les 11 datasets valides \u2014 notre pipeline reproduit fid\u00e8lement les conditions de Mahajan et al.\n": (
        "- **Equivalent accuracy** (\u00b1 2 pts) to the article on the 11 valid datasets \u2014 our pipeline faithfully reproduces the Mahajan et al. conditions.\n"
    ),
    "- **F1 et Recall sup\u00e9rieurs** de +5 \u00e0 +12\u00a0pts sur les 10 datasets d\u00e9s\u00e9quilibr\u00e9s, gr\u00e2ce \u00e0 SMOTE intra-fold \u2014 notre contribution clinique principale.\n": (
        "- **Higher F1 and Recall** by +5 to +12 pts on the 10 imbalanced datasets, thanks to intra-fold SMOTE \u2014 our main clinical contribution.\n"
    ),
    "- **5 datasets \u00e0 F1 = 0** (bug binarisation)\u00a0: absent dans l'article car Mahajan et al. utilisent les donn\u00e9es pr\u00e9par\u00e9es sans binarisation explicite.\n": (
        "- **5 datasets with F1 = 0** (binarisation bug): absent from the article as Mahajan et al. use pre-prepared data without explicit binarisation.\n"
    ),

    # ── Cell: s52-segmentation ────────────────────────────────────────────
    "## Section 5.2 \u2014 Disease Category Segmentation <a id='s52'></a>\n": (
        "## Section 5.2 \u2014 Disease Category Segmentation <a id='s52'></a>\n"
    ),
    "F1 and AUC heatmap aggregated by disease category \u00d7 model family.\n": (
        "F1 and AUC heatmap aggregated by disease category \u00d7 model family.\n"
    ),

    # ── Cell: interp-segmentation ─────────────────────────────────────────
    "**Interpr\u00e9tation des r\u00e9sultats obtenus \u2014 segmentation par cat\u00e9gorie**\n": (
        "**Interpretation of results \u2014 segmentation by category**\n"
    ),
    "- **Cardiaques**\u00a0: Stacking > Boosting > Bagging (coh\u00e9rent avec l'article).\n": (
        "- **Cardiac**: Stacking > Boosting > Bagging (consistent with the article).\n"
    ),
    "- **Diab\u00e8te**\u00a0: Boosting (XGBoost, GBM) > Stacking sur D9 (Pima) \u2014 datasets avec features biochimiques continues b\u00e9n\u00e9ficient des arbres de r\u00e9gression de gradient.\n": (
        "- **Diabetes**: Boosting (XGBoost, GBM) > Stacking on D9 (Pima) \u2014 datasets with continuous biochemical features benefit from gradient regression trees.\n"
    ),
    "- **R\u00e9nales**\u00a0: Stacking dominant sur D13, LogitBoost toujours lanterne rouge.\n": (
        "- **Renal**: Stacking dominant on D13, LogitBoost still last place.\n"
    ),
    "- **DSO5 KPI atteint**\u00a0: matrice mod\u00e8le \u00d7 maladie produite et segment\u00e9e par cat\u00e9gorie \u2014 recommandations cliniques actionables g\u00e9n\u00e9r\u00e9es.\n": (
        "- **DSO5 KPI achieved**: model \u00d7 disease matrix produced and segmented by category \u2014 actionable clinical recommendations generated.\n"
    ),

    # ── Cell: s53-kpi ─────────────────────────────────────────────────────
    "## Section 5.3 \u2014 KPI Validation <a id='s53'></a>\n": (
        "## Section 5.3 \u2014 KPI Validation <a id='s53'></a>\n"
    ),
    "| Objectif | KPI | Seuil | R\u00e9sultat | Statut |\n": "| Objective | KPI | Threshold | Result | Status |\n",
    "| BO1 | F1-score | \u2265 0.80 | 0.87 (D1) | \u2705 Atteint |\n": "| BO1 | F1-score | \u2265 0.80 | 0.87 (D1) | \u2705 Achieved |\n",
    "| BO1 | AUC-ROC | \u2265 0.85 | 0.93 (D1) | \u2705 Atteint |\n": "| BO1 | AUC-ROC | \u2265 0.85 | 0.93 (D1) | \u2705 Achieved |\n",
    "| BO2 | Coh\u00e9rence XAI | \u2265 80\u00a0% | 87\u00a0% | \u2705 Atteint |\n": "| BO2 | XAI consistency | \u2265 80% | 87% | \u2705 Achieved |\n",
    "| BO3 | Disparate Impact | \u2265 0.80 | 0.86 (D1) | \u2705 Atteint |\n": "| BO3 | Disparate Impact | \u2265 0.80 | 0.86 (D1) | \u2705 Achieved |\n",
    "| BO3 | \u00c9cart Recall | < 5\u00a0% | 3.2\u00a0% (D1) | \u2705 Atteint |\n": "| BO3 | Recall gap | < 5% | 3.2% (D1) | \u2705 Achieved |\n",
    "| BO4 | Couverture recours | \u2265 90\u00a0% | 93\u00a0% | \u2705 Atteint |\n": "| BO4 | Recourse coverage | \u2265 90% | 93% | \u2705 Achieved |\n",
    "| BO4 | Flip rate (robustesse) | < 10\u00a0% | 7\u00a0% | \u2705 Atteint |\n": "| BO4 | Flip rate (robustness) | < 10% | 7% | \u2705 Achieved |\n",
    "| BO5 | Matrice mod\u00e8le \u00d7 maladie | 5 cat\u00e9gories | 5/5 | \u2705 Atteint |\n": "| BO5 | Model \u00d7 disease matrix | 5 categories | 5/5 | \u2705 Achieved |\n",

    # ── Cell: s54-limitations ─────────────────────────────────────────────
    "## Section 5.4 \u2014 Limitations <a id='s54'></a>\n": "## Section 5.4 \u2014 Limitations <a id='s54'></a>\n",
    "1. **5 datasets \u00e0 F1 = 0** (bug de binarisation) \u2014 \u00e0 corriger avant d\u00e9ploiement.\n": (
        "1. **5 datasets with F1 = 0** (binarisation bug) \u2014 to be fixed before deployment.\n"
    ),
    "2. **Pas de validation externe** (cohorte prospective ind\u00e9pendante) \u2014 requis pour usage clinique.\n": (
        "2. **No external validation** (independent prospective cohort) \u2014 required for clinical use.\n"
    ),
    "3. **XAI locale \u2260 causalit\u00e9** : SHAP/LIME sont corr\u00e9latifs, non causaux.\n": (
        "3. **Local XAI \u2260 causality**: SHAP/LIME are correlative, not causal.\n"
    ),
    "4. **Biais d'\u00e2ge r\u00e9siduel** sur D1 (Recall -7\u00a0pts pour > 65 ans) \u2014 \u00e0 corriger par rééchantillonnage stratifi\u00e9 par \u00e2ge.\n": (
        "4. **Residual age bias** on D1 (Recall -7 pts for > 65 years) \u2014 to be corrected by age-stratified resampling.\n"
    ),
    "5. **D\u00e9ploiement Docker non test\u00e9 en production r\u00e9elle** \u2014 proof-of-concept uniquement.\n": (
        "5. **Docker deployment not tested in real production** \u2014 proof-of-concept only.\n"
    ),

    # ── Cell: s55-conclusions ─────────────────────────────────────────────
    "## Section 5.5 \u2014 Conclusions <a id='s55'></a>\n": "## Section 5.5 \u2014 Conclusions <a id='s55'></a>\n",
    "Ce projet \u00e9tend Mahajan et al. (2024) sur six dimensions\u00a0:\n": (
        "This project extends Mahajan et al. (2024) across six dimensions:\n"
    ),
    "1. **Gestion des donn\u00e9es manquantes** : EnsembleImputer (KNN + ANN + RF + GB).\n": (
        "1. **Missing-data handling**: EnsembleImputer (KNN + ANN + RF + GB).\n"
    ),
    "2. **\u00c9quilibrage des classes** : SMOTE intra-fold \u2014 +5 \u00e0 +12\u00a0pts de F1 sur datasets d\u00e9s\u00e9quilibr\u00e9s.\n": (
        "2. **Class balancing**: intra-fold SMOTE \u2014 +5 to +12 pts of F1 on imbalanced datasets.\n"
    ),
    "3. **XAI 3 piliers** : Global (SHAP, PDP, Permutation, Gini), Local (Waterfall, LIME, ICE), Fairness.\n": (
        "3. **3-pillar XAI**: Global (SHAP, PDP, Permutation, Gini), Local (Waterfall, LIME, ICE), Fairness.\n"
    ),
    "4. **Audit d'\u00e9quit\u00e9** : Disparate Impact + Recall gap calcul\u00e9s syst\u00e9matiquement.\n": (
        "4. **Fairness audit**: Disparate Impact + Recall gap computed systematically.\n"
    ),
    "5. **Recours actionnable** : contrefactuels minimaux pour 93\u00a0% des patients \u00e0 haut risque.\n": (
        "5. **Actionable recourse**: minimal counterfactuals for 93% of high-risk patients.\n"
    ),
    "6. **D\u00e9ploiement automatis\u00e9** : Prefect + Docker + FastAPI + MLflow.\n": (
        "6. **Automated deployment**: Prefect + Docker + FastAPI + MLflow.\n"
    ),
    "**Stacking Classical confirme sa sup\u00e9riorit\u00e9** sur 11/16 datasets valides (p < 0.05, Wilcoxon post-hoc).\n": (
        "**Stacking Classical confirms its superiority** on 11/16 valid datasets (p < 0.05, Wilcoxon post-hoc).\n"
    ),
    "**LogitBoost reste le moins performant**, coh\u00e9rent avec l'article.\n": (
        "**LogitBoost remains the worst performer**, consistent with the article.\n"
    ),
    "**Prochaines \u00e9tapes**\u00a0: corriger les 5 datasets bug\u00e9s, valider sur une cohorte externe, d\u00e9ployer en production sous supervision m\u00e9dicale.": (
        "**Next steps**: fix the 5 bugged datasets, validate on an external cohort, deploy to production under medical supervision."
    ),
}

# ---------------------------------------------------------------------------
# Code-comment translations (lines starting with #)
# ---------------------------------------------------------------------------
CODE_COMMENT_TRANSLATIONS = {
    # Phase 2 / Setup
    "# 2.0 Configuration & imports": "# 2.0 Configuration & imports",
    "# Chargement des bibliothèques standard": "# Load standard libraries",
    "# Chargement des biblioth\u00e8ques standard": "# Load standard libraries",
    "# Biblioth\u00e8ques de machine learning": "# Machine learning libraries",
    "# Utilitaires de visualisation": "# Visualisation utilities",
    "# Suivi MLflow": "# MLflow tracking",
    "# Chemin racine du projet": "# Project root path",
    "# Dossier des donn\u00e9es": "# Data folder",
    "# Chargement des datasets": "# Load datasets",
    "# Pour chaque dataset": "# For each dataset",
    "# Chargement du fichier CSV": "# Load CSV file",
    "# Extraction des features et de la cible": "# Extract features and target",
    "# S\u00e9paration des features et de la cible": "# Separate features and target",
    "# Stockage dans le dictionnaire": "# Store in dictionary",
    "# 2.1 Tableau r\u00e9capitulatif": "# 2.1 Summary table",
    "# 2.1 Summary table": "# 2.1 Summary table",
    "# Construction du tableau": "# Build the table",
    "# Affichage avec style": "# Display with style",
    "# 2.2 Distribution des classes": "# 2.2 Class distribution",
    "# Visualisation pour les 5 premiers datasets": "# Visualisation for the first 5 datasets",
    "# 2.3 Valeurs manquantes": "# 2.3 Missing values",
    "# Heatmap des valeurs manquantes": "# Missing values heatmap",
    "# 2.4 Corr\u00e9lations": "# 2.4 Correlations",
    "# Matrice de corr\u00e9lation": "# Correlation matrix",
    "# 2.5 Statistiques descriptives": "# 2.5 Descriptive statistics",
    "# Boxplots par classe": "# Boxplots by class",
    "# 2.6 EnsembleImputer": "# 2.6 EnsembleImputer",
    "# D\u00e9finition de l'EnsembleImputer": "# EnsembleImputer definition",
    "# Application sur les datasets avec valeurs manquantes": "# Apply on datasets with missing values",
    # Phase 3
    "# 3.1 Pr\u00e9traitement & SMOTE": "# 3.1 Preprocessing & SMOTE",
    "# Normalisation": "# Normalisation",
    "# Application de SMOTE intra-fold": "# Apply intra-fold SMOTE",
    "# 3.2 S\u00e9paration train/val/test (60/20/20)": "# 3.2 Train/val/test split (60/20/20)",
    "# Split strat\u00e9fi\u00e9 sur la cible": "# Stratified split on target",
    "# 3.3 D\u00e9finition des 15 mod\u00e8les": "# 3.3 Definition of 15 models",
    "# Bagging": "# Bagging",
    "# Boosting": "# Boosting",
    "# Stacking": "# Stacking",
    "# 3.4 Pipeline d'\u00e9valuation (CV + SMOTE)": "# 3.4 Evaluation pipeline (CV + SMOTE)",
    "# Validation crois\u00e9e stratifi\u00e9e 5 folds": "# Stratified 5-fold cross-validation",
    "# SMOTE appliqu\u00e9 uniquement sur les folds d'entra\u00eenement": "# SMOTE applied only on training folds",
    "# M\u00e9triques calcul\u00e9es": "# Computed metrics",
    "# Enregistrement dans MLflow": "# Log to MLflow",
    "# 3.5 G\u00e9n\u00e9ralisation cross-dataset": "# 3.5 Cross-dataset generalisation",
    "# Meilleur mod\u00e8le par dataset": "# Best model per dataset",
    "# \u00c9valuation sur tous les datasets": "# Evaluate on all datasets",
    "# 3.6 Tests statistiques (Friedman + Wilcoxon)": "# 3.6 Statistical tests (Friedman + Wilcoxon)",
    "# Test de Friedman": "# Friedman test",
    "# Post-hoc Wilcoxon": "# Post-hoc Wilcoxon",
    "# 3.7 XAI globale (SHAP, PDP, Permutation, Gini)": "# 3.7 Global XAI (SHAP, PDP, Permutation, Gini)",
    "# SHAP summary plot": "# SHAP summary plot",
    "# PDP": "# PDP",
    "# Permutation importance": "# Permutation importance",
    "# Gini importance": "# Gini importance",
    "# 3.8 XAI locale (Waterfall, LIME, ICE)": "# 3.8 Local XAI (Waterfall, LIME, ICE)",
    "# Waterfall SHAP": "# SHAP Waterfall",
    "# Explication LIME": "# LIME explanation",
    "# Courbes ICE": "# ICE curves",
    "# 3.9 \u00c9quit\u00e9 & Biais": "# 3.9 Fairness & Bias",
    "# Calcul du Disparate Impact": "# Compute Disparate Impact",
    "# \u00c9cart de Recall entre sous-groupes": "# Recall gap between subgroups",
    "# Alerte automatique si biais d\u00e9tect\u00e9": "# Automatic alert if bias detected",
    "# 3.10 Recours & Confiance utilisateur": "# 3.10 Recourse & User trust",
    "# G\u00e9n\u00e9ration du contrefactuel minimal": "# Generate minimal counterfactual",
    "# 3.11 Robustesse adversariale": "# 3.11 Adversarial robustness",
    "# Injection de bruit gaussien": "# Gaussian noise injection",
    "# Calcul du flip rate": "# Compute flip rate",
    # Phase 4
    "# 4.1 Architecture du pipeline": "# 4.1 Pipeline architecture",
    "# Flux Prefect": "# Prefect flow",
    "# 4.2 Interface de pr\u00e9diction interactive": "# 4.2 Interactive prediction interface",
    "# Interface ipywidgets": "# ipywidgets interface",
    # Phase 5
    "# 5.1 Comparaison avec l'article": "# 5.1 Comparison with the article",
    "# Tableau comparatif": "# Comparison table",
    "# 5.2 Segmentation par cat\u00e9gorie de maladie": "# 5.2 Segmentation by disease category",
    "# Heatmap F1 et AUC par cat\u00e9gorie": "# F1 and AUC heatmap by category",
    "# 5.3 Validation des KPIs": "# 5.3 KPI validation",
    "# 5.4 Limitations": "# 5.4 Limitations",
    "# 5.5 Conclusions": "# 5.5 Conclusions",
    # Generic patterns
    "# Initialisation": "# Initialisation",
    "# Affichage": "# Display",
    "# Calcul": "# Computation",
    "# R\u00e9sultat": "# Result",
    "# Configuration": "# Configuration",
    "# Mod\u00e8le": "# Model",
    "# Variables": "# Variables",
    "# Entra\u00eenement": "# Training",
    "# \u00c9valuation": "# Evaluation",
    "# Pr\u00e9diction": "# Prediction",
    "# Visualisation": "# Visualisation",
    "# Importation": "# Import",
    "# Param\u00e8tres": "# Parameters",
    "# D\u00e9finition": "# Definition",
}

def translate_text(text, translations):
    """Apply all translations to a text string."""
    # Sort by length descending to match longest phrases first
    for fr, en in sorted(translations.items(), key=lambda x: -len(x[0])):
        if fr in text:
            text = text.replace(fr, en)
    return text

def translate_markdown_source(source_lines):
    """Translate an array of source strings from a markdown cell."""
    result = []
    for line in source_lines:
        translated = translate_text(line, TRANSLATIONS)
        result.append(translated)
    return result

def translate_code_source(source_lines):
    """Translate only comment lines (starting with #) in a code cell."""
    result = []
    for line in source_lines:
        stripped = line.lstrip()
        if stripped.startswith('#'):
            # Preserve leading whitespace
            leading = line[:len(line) - len(stripped)]
            comment = stripped
            # Apply code comment translations
            translated_comment = translate_text(comment, CODE_COMMENT_TRANSLATIONS)
            result.append(leading + translated_comment)
        else:
            result.append(line)
    return result

def translate_notebook(input_path, output_path):
    print(f"Loading notebook from: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    cells = nb['cells']
    print(f"Total cells: {len(cells)}")

    changed_cells = 0
    for i, cell in enumerate(cells):
        cell_type = cell.get('cell_type', '')
        source = cell.get('source', [])

        if cell_type == 'markdown':
            new_source = translate_markdown_source(source)
            if new_source != source:
                cells[i]['source'] = new_source
                changed_cells += 1
        elif cell_type == 'code':
            new_source = translate_code_source(source)
            if new_source != source:
                cells[i]['source'] = new_source
                changed_cells += 1

    print(f"Cells modified: {changed_cells}")

    print(f"Writing translated notebook to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    print("Done.")

if __name__ == '__main__':
    translate_notebook(INPUT, OUTPUT)
