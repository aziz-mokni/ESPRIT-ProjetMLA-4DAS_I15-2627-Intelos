# =============================================================
# Dockerfile — Ensemble Disease Prediction Pipeline
# =============================================================
# Build : docker build -t ensemble-disease .
# Run   : docker compose up
# =============================================================

FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies (layer-cached) ───────────────────────
COPY requirements.txt .
COPY pyproject.toml .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        # core requirements
        numpy>=1.26 \
        pandas>=2.2 \
        scikit-learn>=1.4 \
        scipy>=1.13 \
        matplotlib>=3.8 \
        pyyaml>=6.0 \
        ucimlrepo>=0.0.7 \
        xgboost>=2.0 \
        # pipeline orchestration
        prefect>=3.0 \
        # experiment tracking
        mlflow>=2.14 \
        # class balancing
        imbalanced-learn>=0.12 \
        # notebook execution
        papermill>=2.6 \
        jupyter>=1.0 \
        nbformat>=5.10 \
        ipykernel>=6.0 \
        # optional extras
        shap>=0.45 \
        catboost>=1.2 \
        lightgbm>=4.0

# ── Application source code ───────────────────────────────────
COPY src/ ./src/
COPY pipeline_flow.py .
COPY run_pipeline.py  .
COPY configs/         ./configs/
COPY notebooks/       ./notebooks/

# Install the ensemble_disease package in editable mode
RUN pip install --no-cache-dir -e .

# ── Runtime directories ───────────────────────────────────────
RUN mkdir -p data/raw results/executed_notebooks

# ── Environment ───────────────────────────────────────────────
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Default: run the Prefect worker
# Override with: docker run ... python pipeline_flow.py --dataset D9_diabetes_pima
CMD ["prefect", "worker", "start", "--pool", "docker-pool"]
