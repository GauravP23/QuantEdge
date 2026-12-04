from pathlib import Path

import numpy as np
import pytest

from quantedge.model import evaluate_onnx


def test_models_exist_and_are_accurate(trained):
    metadata = trained["metadata"]
    models = trained["workspace"] / "models"
    assert (models / "quantedge_fp32.onnx").exists()
    assert (models / "quantedge_int8.onnx").exists()
    assert (models / "metadata.json").exists()
    fp32 = metadata["test_fp32"]
    int8 = metadata["test_int8"]
    assert fp32["accuracy"] > 0.60
    assert fp32["auc"] > 0.60
    assert fp32["f1"] > 0.55
    assert abs(fp32["accuracy"] - int8["accuracy"]) < 0.01
    assert metadata["fp32_int8_agreement"] > 0.95
    assert metadata["test_rows"] > 1_000


def test_onnx_matches_sklearn_metrics(trained):
    metadata = trained["metadata"]
    assert metadata["test_fp32"]["accuracy"] == pytest.approx(
        metadata["test_sklearn"]["accuracy"], abs=1e-6
    )
    assert metadata["test_fp32"]["f1"] == pytest.approx(
        metadata["test_sklearn"]["f1"], abs=1e-6
    )


def test_evaluate_cli_function(trained):
    data_dir = trained["data_dir"]
    model = trained["workspace"] / "models" / "quantedge_fp32.onnx"
    metrics = evaluate_onnx(model, data_dir / "market.csv")
    assert metrics["rows"] == trained["metadata"]["test_rows"]
    assert metrics["accuracy"] == pytest.approx(
        trained["metadata"]["test_fp32"]["accuracy"], abs=1e-6
    )
    probabilities = metrics["signal_rate"]
    assert 0.0 <= probabilities["long"] <= 1.0
    assert 0.0 <= probabilities["short"] <= 1.0
