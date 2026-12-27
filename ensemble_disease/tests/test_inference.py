import pandas as pd
import pytest

from ensemble_disease import inference


@pytest.fixture
def sample_dataset(monkeypatch):
    X = pd.DataFrame({
        "age": [25, 34, 45, 54, 65, 72],
        "gender": ["F", "M", "F", "M", "F", "M"],
    })
    y = pd.Series([0, 0, 0, 1, 1, 1])
    monkeypatch.setattr(inference, "load_dataset", lambda _: (X, y))
    inference.clear_model_cache()
    yield X, y
    inference.clear_model_cache()


def test_schema_and_prediction_use_dataset_features(sample_dataset):
    schema = inference.feature_schema("liver")
    assert [field["name"] for field in schema["fields"]] == ["age", "gender"]

    result = inference.predict("liver", {"age": 61, "gender": "F"})
    assert result["prediction"] in (0, 1)
    assert 0 <= result["positive_score"] <= 1
    assert result["technical"]["feature_count"] == 2
    assert "not a diagnosis" in result["disclaimer"]


def test_each_category_has_a_supported_fixed_recommendation():
    assert set(inference.FIXED_RECOMMENDATIONS) == set(inference.CATEGORIES)

    for category in inference.CATEGORIES:
        recommendation = inference.recommended_model(category)
        assert recommendation["model"] in inference.MODEL_OPTIONS
        assert recommendation["cv_folds"] == inference.CV_FOLDS
        assert 0 <= recommendation["f1"] <= 1
        assert 0 <= recommendation["roc_auc"] <= 1


def test_benchmark_ranks_all_models_by_f1_then_auc(sample_dataset, monkeypatch):
    scores = iter([
        (0.8, 0.78),
        (0.8, 0.91),
        *[(0.5, 0.6)] * 13,
    ])

    def fake_evaluate(*args, **kwargs):
        f1, auc = next(scores)
        return pd.DataFrame({"f1": [f1], "roc_auc": [auc]})

    monkeypatch.setattr(inference, "evaluate", fake_evaluate)
    leaderboard = inference._model_benchmark("liver")

    assert len(leaderboard) == 15
    assert leaderboard[0]["model"] == "Decision_Tree"
    assert leaderboard[0]["roc_auc"] == 0.91


def test_benchmark_models_loads_persisted_result_without_evaluation(sample_dataset, monkeypatch):
    expected = [{"model": model, "f1": 0.5} for model in inference.MODEL_OPTIONS]
    monkeypatch.setattr(
        inference,
        "get_models",
        lambda: {model: object() for model in inference.MODEL_OPTIONS},
    )
    monkeypatch.setattr(inference, "benchmark_fingerprint", lambda *args: "current")
    monkeypatch.setattr(inference, "load_benchmark", lambda *args: expected)
    monkeypatch.setattr(
        inference,
        "_model_benchmark",
        lambda *args, **kwargs: pytest.fail("benchmark should not be recalculated"),
    )

    assert inference.benchmark_models("liver") == expected


def test_stale_benchmark_artifact_is_reported(sample_dataset, monkeypatch):
    monkeypatch.setattr(inference, "benchmark_fingerprint", lambda *args: "current")

    def stale_artifact(*args):
        raise inference.BenchmarkArtifactError("stale benchmark")

    monkeypatch.setattr(inference, "load_benchmark", stale_artifact)
    with pytest.raises(inference.BenchmarkArtifactError, match="stale benchmark"):
        inference.benchmark_models("liver")


@pytest.mark.parametrize("values", [
    {"age": 60},
    {"age": 60, "gender": "X"},
    {"age": float("inf"), "gender": "F"},
    {"age": True, "gender": "F"},
    {"age": 60, "gender": "F", "unexpected": 1},
])
def test_rejects_invalid_patient_inputs(sample_dataset, values):
    with pytest.raises(ValueError):
        inference.predict("liver", values)
