import pytest

from quantedge.benchmark import benchmark_python


def test_python_benchmark_fields(trained):
    model = trained["workspace"] / "models" / "quantedge_fp32.onnx"
    result = benchmark_python(
        model,
        trained["data_dir"] / "market.csv",
        iterations=200,
        warmup=20,
    )
    assert result["engine"] == "python"
    assert result["iterations"] == 200
    latency = result["latency_ns"]
    for key in ("p50_ns", "p95_ns", "p99_ns", "mean_ns"):
        assert latency[key] > 0
    assert result["throughput_events_per_sec"] > 0
    assert result["accuracy"] == pytest.approx(
        trained["metadata"]["test_fp32"]["accuracy"], abs=1e-6
    )
    assert result["model_size_bytes"] > 0
    assert "batch_throughput" in result
