import pytest
from fastapi.testclient import TestClient

from ensemble_disease import inference
from ensemble_disease.api import app, _sessions, _sessions_lock


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DOCTOR_USERNAME", "doctor")
    monkeypatch.setenv("DOCTOR_PASSWORD", "doctor-secret")
    monkeypatch.setenv("CLINICIAN_USERNAME", "clinician")
    monkeypatch.setenv("CLINICIAN_PASSWORD", "clinician-secret")
    monkeypatch.setenv("ML_EXPERT_USERNAME", "ml-expert")
    monkeypatch.setenv("ML_EXPERT_PASSWORD", "expert-secret")
    with _sessions_lock:
        _sessions.clear()
    return TestClient(app)


def _login(client, username, password):
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_api_requires_login_and_rejects_incorrect_password(client):
    assert client.get("/api/categories").status_code == 401
    response = client.post(
        "/api/login",
        json={"username": "clinician", "password": "wrong"},
    )
    assert response.status_code == 401


def test_web_interface_and_assets_are_served(client):
    page = client.get("/").text
    assert '<html lang="en">' in page
    assert "Welcome Back" in page
    assert "Remember me" in page
    assert "forgot-password-link" in page
    assert "hero-healthcare.png" in client.get("/static/app.css").text
    image = client.get("/static/images/medical/hero-healthcare.png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert client.get("/static/app.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/health_center/css/tooplate-style.css").status_code == 200
    assert client.get("/static/health_center/images/slider1.jpg").status_code == 200


def test_expert_receives_full_model_list_and_other_roles_do_not(client, monkeypatch):
    monkeypatch.setattr(
        inference,
        "feature_schema",
        lambda category: {"category": category, "fields": []},
    )
    expert = _login(client, "ml-expert", "expert-secret")
    doctor = _login(client, "doctor", "doctor-secret")
    clinician = _login(client, "clinician", "clinician-secret")

    expert_schema = client.get("/api/categories/liver/schema", headers=expert).json()
    doctor_schema = client.get("/api/categories/liver/schema", headers=doctor).json()
    clinician_schema = client.get("/api/categories/liver/schema", headers=clinician).json()
    assert len(expert_schema["model_options"]) == 15
    assert "model_options" not in doctor_schema
    assert "model_options" not in clinician_schema


@pytest.mark.parametrize(
    ("username", "password"),
    [("doctor", "doctor-secret"), ("clinician", "clinician-secret")],
)
def test_standard_role_benchmark_returns_configured_recommendation(
    client,
    username,
    password,
):
    headers = _login(client, username, password)

    response = client.get("/api/categories/heart/benchmark", headers=headers)

    assert response.status_code == 200
    assert response.json()["recommended_model"] == inference.FIXED_RECOMMENDATIONS["heart"]
    assert "models" not in response.json()


def test_benchmark_endpoint_uses_fixed_recommendation_except_for_expert(client, monkeypatch):
    recommendation = {"model": "CatBoost", "f1": 0.81, "roc_auc": 0.86, "cv_folds": 5}
    leaderboard = [recommendation, {"model": "Random_Forest", "f1": 0.75}]
    benchmark_calls = []
    recommendation_calls = []

    def fake_benchmark(category):
        benchmark_calls.append(category)
        return leaderboard

    def fake_recommendation(category):
        recommendation_calls.append(category)
        return recommendation

    monkeypatch.setattr(inference, "benchmark_models", fake_benchmark)
    monkeypatch.setattr(inference, "recommended_model", fake_recommendation)
    doctor = _login(client, "doctor", "doctor-secret")
    clinician = _login(client, "clinician", "clinician-secret")
    expert = _login(client, "ml-expert", "expert-secret")

    doctor_result = client.get("/api/categories/liver/benchmark", headers=doctor)
    clinician_result = client.get("/api/categories/liver/benchmark", headers=clinician)
    expert_result = client.get("/api/categories/liver/benchmark", headers=expert)

    assert doctor_result.status_code == 200
    assert doctor_result.json()["recommended_model"] == recommendation
    assert "models" not in doctor_result.json()
    assert clinician_result.status_code == 200
    assert clinician_result.json()["recommended_model"] == recommendation
    assert "models" not in clinician_result.json()
    assert expert_result.status_code == 200
    assert expert_result.json()["models"] == leaderboard
    assert benchmark_calls == ["liver"]
    assert recommendation_calls == ["liver", "liver"]


def test_expert_chooses_model_and_other_roles_use_fixed_recommendation(client, monkeypatch):
    leaderboard = [
        {"model": "CatBoost", "f1": 0.81, "roc_auc": 0.86, "cv_folds": 5},
        {"model": "Random_Forest", "f1": 0.75, "roc_auc": 0.82, "cv_folds": 5},
    ]
    benchmark_calls = []
    recommendation_calls = []

    def fake_benchmark(category):
        benchmark_calls.append(category)
        return leaderboard

    def fake_recommendation(category):
        recommendation_calls.append(category)
        return leaderboard[0]

    monkeypatch.setattr(inference, "benchmark_models", fake_benchmark)
    monkeypatch.setattr(inference, "recommended_model", fake_recommendation)
    selected_models = []

    def fake_predict(category, values, model_name):
        selected_models.append(model_name)
        return {
            "category": category,
            "positive_score": 0.7,
            "technical": {"model": model_name},
        }

    monkeypatch.setattr(
        inference,
        "predict",
        fake_predict,
    )
    doctor = _login(client, "doctor", "doctor-secret")
    clinician = _login(client, "clinician", "clinician-secret")
    expert = _login(client, "ml-expert", "expert-secret")

    clinician_override = client.post(
        "/api/predict",
        headers=clinician,
        json={"category": "liver", "values": {}, "model": "Decision_Tree"},
    )
    assert clinician_override.status_code == 403

    doctor_override = client.post(
        "/api/predict",
        headers=doctor,
        json={"category": "liver", "values": {}, "model": "Decision_Tree"},
    )
    assert doctor_override.status_code == 403

    expert_result = client.post(
        "/api/predict",
        headers=expert,
        json={"category": "liver", "values": {}, "model": "Random_Forest"},
    )
    assert expert_result.status_code == 200
    assert expert_result.json()["technical"]["model"] == "Random_Forest"
    assert expert_result.json()["selection_method"] == "expert"

    missing_model_result = client.post(
        "/api/predict",
        headers=expert,
        json={"category": "liver", "values": {}, "model": "Decision_Tree"},
    )
    assert missing_model_result.status_code == 503
    assert missing_model_result.json()["detail"] == (
        "The ranking does not contain the selected model."
    )

    simple_result = client.post(
        "/api/predict",
        headers=clinician,
        json={"category": "liver", "values": {}},
    )
    doctor_result = client.post(
        "/api/predict",
        headers=doctor,
        json={"category": "liver", "values": {}},
    )
    assert doctor_result.status_code == 200
    assert doctor_result.json()["technical"]["model"] == "CatBoost"
    assert doctor_result.json()["model_performance"]["f1"] == 0.81
    assert simple_result.status_code == 200
    assert "technical" not in simple_result.json()
    assert "positive_score" not in simple_result.json()
    assert selected_models == ["Random_Forest", "CatBoost", "CatBoost"]
    assert benchmark_calls == ["liver", "liver"]
    assert recommendation_calls == ["liver", "liver"]
