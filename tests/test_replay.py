import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_native_replay_end_to_end(trained, tmp_path):
    binary = ROOT / "build" / "quantedge_replay"
    if not binary.exists():
        pytest.skip("native replay binary not built")
    model = trained["workspace"] / "models" / "quantedge_fp32.onnx"
    data = trained["data_dir"] / "test.csv"
    output = tmp_path / "cpp.json"
    predictions = tmp_path / "predictions.csv"
    subprocess.run(
        [
            str(binary),
            "--data",
            str(data),
            "--model",
            str(model),
            "--eval-start",
            "20",
            "--runs",
            "1",
            "--warmup-runs",
            "0",
            "--min-hold",
            "20",
            "--out",
            str(output),
            "--predictions-out",
            str(predictions),
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads(output.read_text())
    assert result["engine"] == "cpp"
    assert result["evaluated_events"] > 1_000
    assert result["latency_ns"]["total"]["p50_ns"] > 0
    assert result["throughput_events_per_sec"] > 0
    assert result["accuracy"] == pytest.approx(
        trained["metadata"]["test_fp32"]["accuracy"], abs=1e-4
    )
    assert result["accuracy"] > 0.60
    assert result["pnl"]["trades"] > 0
    assert "max_drawdown" in result["pnl"]
    execution = result["execution"]
    assert 0.0 < execution["fill_rate"] <= 1.0
    assert execution["requested_units"] >= execution["volume"]
    assert execution["avg_slippage_bps"] >= 0.0
    assert execution["max_slippage_bps"] >= execution["avg_slippage_bps"]
    assert result["cpu"]["peak_rss_mb"] > 0
    assert result["onnxruntime_version"]

    frame = pd.read_csv(predictions)
    assert list(frame.columns) == [
        "timestamp_ns",
        "mid",
        "p_up",
        "target_state",
        "target_units",
        "position",
        "equity",
        "fill_units",
        "fill_price",
        "label",
    ]
    assert ((frame["p_up"] >= 0) & (frame["p_up"] <= 1)).all()
    assert frame["target_state"].isin([-1, 0, 1]).all()
    assert frame["position"].between(-500, 500).all()
    assert (frame["equity"] > 0).all()


def test_int8_replay(trained, tmp_path):
    binary = ROOT / "build" / "quantedge_replay"
    if not binary.exists():
        pytest.skip("native replay binary not built")
    model = trained["workspace"] / "models" / "quantedge_int8.onnx"
    data = trained["data_dir"] / "test.csv"
    output = tmp_path / "cpp_int8.json"
    subprocess.run(
        [
            str(binary),
            "--data",
            str(data),
            "--model",
            str(model),
            "--eval-start",
            "20",
            "--runs",
            "1",
            "--warmup-runs",
            "0",
            "--out",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    result = json.loads(output.read_text())
    assert result["accuracy"] == pytest.approx(
        trained["metadata"]["test_int8"]["accuracy"], abs=1e-4
    )
