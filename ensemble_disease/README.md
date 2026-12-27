# Ensemble Learning for Disease Prediction (AML – Project 2)

Reference article: Mahajan et al., *A comparative evaluation of machine learning
ensemble approaches for disease prediction using multiple datasets*,
Health Technol. 14, 597–613 (2024). https://doi.org/10.1007/s12553-024-00835-w

## Install (Windows / macOS / Linux, Python >= 3.9)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
jupyter notebook notebooks/
```

## Data
The project covers the **16 datasets of Table 2** of the reference article (Mahajan et al., 2024).
UCI datasets are downloaded automatically on first use (`ucimlrepo`, internet needed) and cached in `data/raw/`.
Kaggle datasets must be downloaded by hand (free account) and saved in `data/raw/` **with exactly these names**.
The positive class (y = 1) is always the disease class; the rule of each dataset is in `REGISTRY` (`src/ensemble_disease/data.py`).

| ID | Dataset | Source | Rows | File to create in `data/raw/` |
|---|---|---|---|---|
| D1 | Heart Disease Dataset (Comprehensive) | Kaggle | 1190 | `D1_heart_comprehensive.csv` |
| D2 | Heart disease (Cleveland) | UCI 45 (auto) | 303 | - |
| D3 | Heart Disease Dataset (johnsmith88) | Kaggle | 1025 | `D3_heart_disease.csv` |
| D4 | Heart Failure Prediction | Kaggle | 299 | `D4_heart_failure.csv` |
| D5 | Liver Disorders (BUPA) | UCI 60 (auto) | 345 | - |
| D6 | Indian Liver Patient (ILPD) | UCI 225 (auto) | 583 | - |
| D7 | COVID-19 effect on liver cancer prediction (fedesoriano) | Kaggle | 450 | `D7_covid_liver_cancer.csv` |
| D8 | Early-stage diabetes risk | UCI 529 (auto) | 520 | - |
| D9 | Diabetes prediction, KNN (abdallamahgoub, Pima) | Kaggle | 768 | `D9_diabetes_pima.csv` |
| D10 | Diabetes Dataset 2019 (tigganeha4) | Kaggle | 952 | `D10_diabetes_2019.csv` |
| D11 | Diabetic Retinopathy Debrecen | UCI 329 (auto) | 1151 | - |
| D12 | Chronic Kidney Disease | UCI 336 (auto; Kaggle `mansoordaku/ckdisease` has the same patients) | 400 | - |
| D13 | Chronic Kidney Disease (abhia1999) | Kaggle | 400 | `D13_ckd_kaggle.csv` |
| D14 | Kidney Stone (harshghadiya) | Kaggle | 90 | `D14_kidney_stone.csv` |
| D15 | Skin Cancer MNIST HAM10000 (metadata CSV, multiclass) | Kaggle `kmader/skin-cancer-mnist-ham10000` | 10015 | `D15_ham10000.csv` (= `HAM10000_metadata.csv`) |
| D16 | Dermatology (6 classes; binarised for the binary protocol) | UCI 33 (auto) | 366 | - |

If a Kaggle file has a different target column than expected, the loader error lists the real column names; adjust `REGISTRY`.
D15 and the original six-class D16 need multiclass metrics (planned); the binary pipeline skips D15.

## Structure
```
configs/config.yaml     seed, CV settings
src/ensemble_disease/   cart.py (CART from scratch), data.py, eda.py, models.py, protocol.py, config.py, toy_data.py
tests/                  unit tests (CART vs course annexes and scikit-learn)
notebooks/              00_complete_pipeline_XAI_rempli (2).ipynb  ← main notebook (full TDSP pipeline + XAI)
results/                outputs (figures, tables)
```

## API and role-based web interface
The API and English web interface are a local, experimental demonstration; their
predictions are not diagnoses or calibrated medical probabilities. Patient data
is submitted only for the current prediction and is not stored by this app.
The interface intentionally does not request names, contact details, or other
direct identifiers.

Configure three distinct accounts before starting the server:

```powershell
$env:DOCTOR_USERNAME = "doctor"
$env:DOCTOR_PASSWORD = "<secret>"
$env:CLINICIAN_USERNAME = "clinician"
$env:CLINICIAN_PASSWORD = "<secret>"
$env:ML_EXPERT_USERNAME = "expert"
$env:ML_EXPERT_PASSWORD = "<secret>"
uvicorn ensemble_disease.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The clinician view provides a guided form and a
plain-language result; the doctor view presents a clinical interpretation and
patient-information review. Neither clinical role sees model details, scores,
or machine-learning metrics. The server selects a fixed recommendation for
these roles internally. The ML-expert view compares all 15 notebook models,
shows their validation metrics, and allows manual selection. Its leaderboard is
precomputed and packaged with the application, so opening the page does not
retrain the models. Regenerate the artifact after changing the application
datasets, model definitions, or evaluation protocol:

```powershell
python -m ensemble_disease.precompute_benchmarks
```

Commit the updated `src/ensemble_disease/benchmark_results.json` with those
changes. The API checks the artifact against the current data, model code,
protocol, and dependency versions and returns an explicit error if it is stale.
The JSON API uses bearer tokens returned by `POST /api/login` and offers
`GET /api/categories` and `GET /api/categories/{category}/schema` for all roles.
`GET /api/categories/{category}/benchmark` is restricted to ML experts; all
roles can submit predictions with `POST /api/predict`. Tokens are held in
server memory and expire after eight hours. Configure TLS, managed identity/SSO,
secure secret storage, and a privacy/compliance review before any deployment
beyond a trusted local demo.
The login page's “Remember me” option saves only the username locally; bearer
tokens remain in tab-scoped session storage and server session handling is unchanged.
Predictions are computed server-side using the configured local data. Model
comparison does not establish clinical validity.

The dashboard uses the user-provided Tooplate Health Template 2098 base. Its
original template credit is retained in the interface. The login page uses a
responsive split-screen layout for professional access. The optional image at
`src/ensemble_disease/static/images/medical/hero-healthcare.png` is used on the
login screen and dashboard banner (recommended: landscape 16:9, with no embedded
text). If it is absent, both fall back to bundled Health Center imagery.
Category and result icons use the existing Font Awesome assets; no additional
medical illustrations are required.

Currently available prediction categories are heart, liver, diabetes, and kidney
disease. Cancer is intentionally not exposed: the local cancer dataset's target
column does not match the registry and its candidate features include post-diagnosis
information, so it is not suitable for this prediction workflow without review.
