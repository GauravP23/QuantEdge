import json
import shutil
from pathlib import Path

import pandas as pd

from quantedge.reporting import generate_report


def _latency(p50=3000.0):
    return {
        "count": 1000,
        "mean_ns": p50 * 1.1,
        "min_ns": p50 * 0.8,
        "p50_ns": p50,
        "p90_ns": p50 * 1.2,
        "p95_ns": p50 * 1.3,
        "p99_ns": p50 * 1.5,
        "p999_ns": p50 * 2,
        "max_ns": p50 * 3,
    }


def test_report_generation(trained, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    shutil.copy(
        trained["workspace"] / "results" / "train_metrics.json",
        results / "train_metrics.json",
    )
    accuracy = trained["metadata"]["test_fp32"]["accuracy"]
    for key in ("python_fp32", "python_int8"):
        (results / f"{key}.json").write_text(
            json.dumps(
                {
                    "engine": "python",
                    "latency_ns": _latency(6000.0),
                    "throughput_events_per_sec": 150000,
                    "accuracy": accuracy,
                    "f1": trained["metadata"]["test_fp32"]["f1"],
                }
            )
        )
    for key in ("cpp_fp32", "cpp_int8"):
        (results / f"{key}.json").write_text(
            json.dumps(
                {
                    "engine": "cpp",
                    "latency_ns": {
                        "feature": _latency(80.0),
                        "inference": _latency(2800.0),
                        "signal": _latency(40.0),
                        "total": _latency(3000.0),
                    },
                    "throughput_events_per_sec": 330000,
                    "accuracy": accuracy,
                    "f1": trained["metadata"]["test_fp32"]["f1"],
                    "pnl": {
                        "total_return": 0.05,
                        "buy_hold_return": -0.02,
                        "max_drawdown": -0.01,
                        "win_rate": 0.5,
                        "closed_trades": 100,
                        "trades": 200,
                        "final_equity": 105000.0,
                    },
                }
            )
        )
    predictions = pd.DataFrame(
        {
            "timestamp_ns": range(200),
            "mid": [100 + i * 0.01 for i in range(200)],
            "p_up": [0.5] * 200,
            "signal": [1] * 200,
            "label": [1] * 200,
            "equity": [100000 + i * 5 for i in range(200)],
        }
    )
    predictions.to_csv(results / "predictions_fp32.csv", index=False)

    result = generate_report(results, trained["workspace"] / "models", tmp_path / "reports" / "report.html")
    html = Path(result["report"]).read_text()
    assert "QuantEdge" in html
    assert "Latency by pipeline" in html
    assert "Prediction quality" in html
    assert "Simulated trading" in html
    assert "<svg" in html
    assert "2.00×" in html or "2.1" in html
    assert Path(result["summary"]).exists()
    assert "cpp_fp32" in Path(result["summary"]).read_text()
