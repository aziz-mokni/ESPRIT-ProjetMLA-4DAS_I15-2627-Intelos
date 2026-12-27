import pytest

from ensemble_disease import benchmark_store


def test_persisted_benchmark_is_loaded_and_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_store, "ARTIFACT_PATH", tmp_path / "benchmarks.json")
    models = [{"model": "First"}, {"model": "Second"}]
    benchmark_store.write({
        "heart": {"fingerprint": "current", "models": models},
    })

    assert benchmark_store.load("heart", "current", ["First", "Second"]) == models
    with pytest.raises(benchmark_store.BenchmarkArtifactError, match="missing or stale"):
        benchmark_store.load("heart", "changed", ["First", "Second"])


def test_invalid_model_list_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_store, "ARTIFACT_PATH", tmp_path / "benchmarks.json")
    benchmark_store.write({
        "heart": {"fingerprint": "current", "models": [{"model": "First"}, None]},
    })

    with pytest.raises(benchmark_store.BenchmarkArtifactError, match="all configured models"):
        benchmark_store.load("heart", "current", ["First", "Second"])
