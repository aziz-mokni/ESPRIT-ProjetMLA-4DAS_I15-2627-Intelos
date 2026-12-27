"""FastAPI service and web entry point for the clinical decision-support demo."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hmac
import logging
import os
from pathlib import Path
import secrets
from threading import Lock
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import inference

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
SESSION_TTL = timedelta(hours=8)
_sessions: dict[str, tuple[str, datetime]] = {}
_sessions_lock = Lock()

app = FastAPI(
    title="Ensemble Disease — Experimental Decision Support",
    description="Demonstration API for experimental, non-diagnostic predictions.",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
bearer_scheme = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    username: str
    password: str


class PredictionRequest(BaseModel):
    category: str
    values: dict[str, Any]
    model: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    role: str
    expires_in: int


def _configured_users() -> dict[str, tuple[str, str]]:
    users = {}
    for role in ("doctor", "clinician", "ml_expert"):
        username = os.getenv(f"{role.upper()}_USERNAME")
        password = os.getenv(f"{role.upper()}_PASSWORD")
        if not username or not password:
            raise HTTPException(
                status_code=503,
                detail="Access accounts are not configured on the server.",
            )
        if username in users:
            raise HTTPException(
                status_code=503,
                detail="Access account usernames must be unique.",
            )
        users[username] = (password, role)
    return users


def _role_for_token(token: str) -> str | None:
    now = datetime.now(timezone.utc)
    with _sessions_lock:
        expired = [key for key, (_, expires_at) in _sessions.items() if expires_at <= now]
        for key in expired:
            del _sessions[key]
        session = _sessions.get(token)
        return session[0] if session else None


def current_role(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    role = _role_for_token(credentials.credentials) if credentials else None
    if role is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication is required or the session has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return role


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/login")
def login(request: LoginRequest) -> TokenResponse:
    users = _configured_users()
    account = users.get(request.username)
    if account is None or not hmac.compare_digest(account[0], request.password):
        raise HTTPException(status_code=401, detail="Incorrect username or password.")

    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + SESSION_TTL
    with _sessions_lock:
        _sessions[token] = (account[1], expires_at)
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        role=account[1],
        expires_in=int(SESSION_TTL.total_seconds()),
    )


@app.post("/api/logout", status_code=204)
def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    _: str = Depends(current_role),
) -> None:
    if credentials:
        with _sessions_lock:
            _sessions.pop(credentials.credentials, None)


@app.get("/api/me")
def me(role: str = Depends(current_role)) -> dict[str, str]:
    return {"role": role}


@app.get("/api/categories")
def categories(role: str = Depends(current_role)) -> dict[str, Any]:
    return {"categories": inference.category_list(), "role": role}


@app.get("/api/categories/{category}/schema")
def category_schema(
    category: str,
    role: str = Depends(current_role),
) -> dict[str, Any]:
    try:
        schema = inference.feature_schema(category)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.error("Dataset unavailable for category %s: %s", category, exc)
        raise HTTPException(
            status_code=503,
            detail="The required dataset is unavailable on the server.",
        ) from exc

    if role == "ml_expert":
        schema["model_options"] = [
            {"id": name, "label": label}
            for name, label in inference.MODEL_OPTIONS.items()
        ]
    return schema


@app.get("/api/categories/{category}/benchmark")
def category_benchmark(
    category: str,
    role: str = Depends(current_role),
) -> dict[str, Any]:
    if role != "ml_expert":
        raise HTTPException(
            status_code=403,
            detail="Model evaluation data is available only to the ML expert role.",
        )

    try:
        leaderboard = inference.benchmark_models(category)
    except inference.BenchmarkArtifactError as exc:
        logger.error("Precomputed benchmark unavailable for category %s: %s", category, exc)
        raise HTTPException(
            status_code=503,
            detail="The precomputed model ranking is unavailable or stale. Regenerate it before serving requests.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.error("Dataset unavailable for benchmark category %s: %s", category, exc)
        raise HTTPException(
            status_code=503,
            detail="The required dataset is unavailable on the server.",
        ) from exc

    response = {
        "category": category,
        "selection_metric": "f1",
        "cv_folds": inference.CV_FOLDS,
        "recommended_model": leaderboard[0],
    }
    response["models"] = leaderboard
    return response


@app.post("/api/predict")
def create_prediction(
    request: PredictionRequest,
    role: str = Depends(current_role),
) -> dict[str, Any]:
    if role == "ml_expert":
        if request.model is None:
            raise HTTPException(status_code=422, detail="The ML expert must select a model.")
        if request.model not in inference.MODEL_OPTIONS:
            raise HTTPException(status_code=422, detail="Unsupported model.")
        model_name = request.model
    else:
        if request.model is not None:
            raise HTTPException(status_code=403, detail="Manual model selection is restricted to the ML expert role.")
        model_name = None

    try:
        if role == "ml_expert":
            leaderboard = inference.benchmark_models(request.category)
            if not leaderboard:
                raise HTTPException(status_code=503, detail="The model ranking is empty.")
            selected_metrics = next(
                (item for item in leaderboard if item["model"] == model_name),
                None,
            )
            if selected_metrics is None:
                raise HTTPException(
                    status_code=503,
                    detail="The ranking does not contain the selected model.",
                )
        else:
            selected_metrics = inference.recommended_model(request.category)
            model_name = selected_metrics["model"]
        result = inference.predict(request.category, request.values, model_name)
    except inference.BenchmarkArtifactError as exc:
        logger.error(
            "Precomputed benchmark unavailable for category %s: %s",
            request.category,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="The precomputed model ranking is unavailable or stale. Regenerate it before serving requests.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error(
            "Fixed recommendation missing for prediction category %s: %s",
            request.category,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail="The fixed recommendation for this category is not configured.",
        ) from exc
    except FileNotFoundError as exc:
        logger.error("Dataset unavailable for prediction category %s: %s", request.category, exc)
        raise HTTPException(
            status_code=503,
            detail="The required dataset is unavailable on the server.",
        ) from exc

    if role == "ml_expert":
        result["model_performance"] = selected_metrics
        result["selection_method"] = "expert"
    else:
        for field in ("technical", "positive_score", "prediction_label"):
            result.pop(field, None)
        result["disclaimer"] = (
            "Experimental clinical decision-support result; not clinically validated and not a diagnosis. "
            "It does not replace assessment by a healthcare professional."
        )
    return result
