<div align="center">

# 🩺 Health Center

**Disease prediction with ensemble machine learning, from raw data to a role-based web application**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Prefect](https://img.shields.io/badge/Prefect-070E10?logo=prefect&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

### [🌐 Open the live demo](https://esprit-projetmla-4das-i15-2627-intelos.onrender.com)

</div>

---

## Contents

- [About](#about)
- [Key features](#key-features)
- [Our design choices](#our-design-choices)
- [Pipeline](#pipeline)
- [Results](#results)
- [Quick start](#quick-start)
- [Screenshots](#screenshots)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team](#team)

## About

A late diagnosis means higher costs and a poorer prognosis. **Health Center** explores how ensemble learning can support earlier screening, with predictions that can be explained and checked for fairness.

The project extends Mahajan et al. (2024), *Health and Technology* 14:597–613 ([paper](https://doi.org/10.1007/s12553-024-00835-w)). We reuse its 16 public datasets and 15 ensemble variants, then add what a real use case needs: imputation, class balancing, statistical validation, explainability and deployment.

> ⚠️ Academic demonstration only. It is not clinically validated and does not provide a diagnosis.

## Key features

- **16 datasets** covering heart, liver, diabetes, kidney and skin diseases.
- **15 ensemble models**: bagging, boosting and stacking.
- **Explainability**: SHAP, LIME, PDP, ICE and permutation importance.
- **Trust**: fairness audit, counterfactual recourse and noise robustness tests.
- **Three roles** in the web app: doctor, clinician and ML expert.
- **Four categories** in the web app: heart, liver, diabetes and kidney.

## Our design choices

| Choice | Why |
|---|---|
| **TDSP methodology** | It links each business objective to a measurable KPI. |
| **EnsembleImputer** (KNN, ANN, Random Forest, Gradient Boosting) | A predicted value is accepted only when the four models agree; otherwise we use the median or mode. |
| **SMOTE inside training folds only** | Balances the classes without leaking synthetic data into evaluation. |
| **Cross-validation and a held-out test on D9** | One split alone can be misleading, especially on small data. |
| **F1, Recall, AUC and AUPRC, not only accuracy** | Missing a sick patient matters in healthcare. |
| **Friedman, Nemenyi and t-tests** | Checks whether differences between models could be due to chance. |
| **Role-based interface** | Care staff see a clear result; only the ML expert sees scores and picks models. |
| **Precomputed model ranking** | Pages load without retraining; it is recomputed when data, model code or libraries change. |

## Pipeline

```mermaid
flowchart LR
    A[16 datasets] --> B[EDA and cleaning]
    B --> C[EnsembleImputer]
    C --> D[SMOTE in training folds]
    D --> E[15 ensemble models]
    E --> F[Statistical tests and XAI]
    F --> G[FastAPI web app]
```

Experiments are tracked with **MLflow**, flows are orchestrated with **Prefect**, and both run with **Docker Compose**.

## Results

- **F1 ≥ 0.80 on 9 of 16 datasets.**
- **Against the paper on D9:** AUC +6.0 points and AUPRC +9.1 points on average. Accuracy is almost the same, and F1 is on par when defined the same way.
- **Best single model on D9:** CatBoost (AUC 0.831).
- **Consistent explanations:** Glucose, BMI and Age are the top three variables across methods.
- **Actionable recourse:** found for all 58 high-risk test patients.

| Category | Model used by the app | F1 | AUC |
|---|---|---|---|
| Heart | Two-Level Stacking | 0.808 | 0.908 |
| Liver | LogitBoost | 0.826 | 0.685 |
| Diabetes | Classical Stacking | 0.955 | 0.977 |
| Kidney | Classical Stacking | 0.994 | 1.000 |

*5-fold cross-validation on the application data, without SMOTE.*

## Quick start

Requirements: Git, Python 3.9+ and Docker (for MLflow and Prefect).

```bat
git clone https://github.com/aziz-mokni/ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos.git
cd ESPRIT-ProjetMLA-4DAS_I15-2627-Intelos\ensemble_disease
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

Set the three accounts (Windows CMD), then start the app:

```bat
set "DOCTOR_USERNAME=doctor"
set "DOCTOR_PASSWORD=<password>"
set "CLINICIAN_USERNAME=clinician"
set "CLINICIAN_PASSWORD=<password>"
set "ML_EXPERT_USERNAME=expert"
set "ML_EXPERT_PASSWORD=<password>"
.venv\Scripts\python -m uvicorn ensemble_disease.api:app --port 8000
```

To start MLflow and Prefect:

```bat
docker compose up --build
```

| Interface | Address |
|---|---|
| Application | http://localhost:8000 |
| Prefect | http://localhost:4200 |
| MLflow | http://localhost:5000 |

## Screenshots

### Application

| Login | Doctor |
|---|---|
| ![Login](docs/images/app-login.png) | ![Doctor view](docs/images/app-doctor.png) |
| **Clinician** | **ML expert** |
| ![Clinician view](docs/images/app-clinician.png) | ![ML expert view](docs/images/app-expert.png) |

### MLflow

![MLflow runs](docs/images/mlflow-runs.png)

### Prefect

![Prefect flows](docs/images/prefect-flows.png)

## Limitations and next steps

- Sick women are detected less often on D1 (15.2-point recall gap).
- The liver model has a low AUC (0.685) and is not ready for deployment in real care.
- The F1 target is not reached on every dataset.
- Next: clinical validation with doctors and more variables for D9, such as HbA1c.

## Team

**Les Intelos**, class 4DASI15, academic year 2026–2027

- Imen Hammami
- NourEl Houda Nasfi
- Tasnime Kaabachi
- Sahar Raach
- Aziz Mokni
