"""Python-side ONNX Runtime benchmarking and evaluation."""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from .data import load_market_data
from .features import build_dataset
from .model import classification_metrics, onnx_predictions


def _stats(values: list[int]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean_ns": float(array.mean()),
        "min_ns": float(array.min()),
        "p50_ns": float(np.percentile(array, 50)),
        "p90_ns": float(np.percentile(array, 90)),
        "p95_ns": float(np.percentile(array, 95)),
        "p99_ns": float(np.percentile(array, 99)),
        "p999_ns": float(np.percentile(array, 99.9)),
        "max_ns": float(array.max()),
    }


def _session(model_path: str | Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def benchmark_python(
    model_path: str | Path = "models/quantedge_fp32.onnx",
    data_path: str | Path = "data/market.csv",
    *,
    iterations: int = 5_000,
    warmup: int = 300,
    out: str | Path | None = None,
    train_fraction: float = 0.7,
) -> dict[str, Any]:
    frame = load_market_data(data_path)
    dataset = build_dataset(frame)
    split = int(len(frame) * train_fraction)
    test_mask = dataset["valid"] & (np.arange(len(frame)) >= split)
    test_features = np.ascontiguousarray(dataset["features"][test_mask], dtype=np.float32)
    labels = dataset["labels"][test_mask]
    if len(test_features) == 0:
        raise ValueError("no test features available")

    load_start = time.perf_counter()
    session = _session(model_path)
    session_load_ms = (time.perf_counter() - load_start) * 1_000.0
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]

    # Full-test predictions for accuracy / F1 parity with the C++ run.
    probabilities = onnx_predictions(model_path, test_features)
    metrics = classification_metrics(labels, probabilities)

    iterations = min(iterations, len(test_features))
    sample = test_features[:iterations]
    single_feed = {input_name: sample[0:1].copy()}
    for _ in range(warmup):
        session.run(None, single_feed)

    latencies: list[int] = []
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.perf_counter()
    for i in range(iterations):
        start = time.perf_counter_ns()
        single_feed[input_name] = sample[i : i + 1].copy()
        session.run(None, single_feed)
        latencies.append(time.perf_counter_ns() - start)
    wall_seconds = time.perf_counter() - wall_start
    cpu_end = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = (
        (cpu_end.ru_utime - cpu_start.ru_utime)
        + (cpu_end.ru_stime - cpu_start.ru_stime)
    )

    batch_results: dict[str, Any] = {}
    for batch_size in (8, 64, 256):
        if batch_size > len(test_features):
            continue
        feed = {input_name: test_features[:batch_size].copy()}
        for _ in range(20):
            session.run(None, feed)
        repetitions = max(50, 2_000 // batch_size)
        start_all = time.perf_counter_ns()
        for _ in range(repetitions):
            session.run(None, feed)
        elapsed = time.perf_counter_ns() - start_all
        per_event = elapsed / repetitions / batch_size
        batch_results[str(batch_size)] = {
            "batch_size": batch_size,
            "per_event_ns": per_event,
            "events_per_sec": 1e9 / per_event,
        }

    result: dict[str, Any] = {
        "engine": "python",
        "model": str(model_path),
        "data": str(data_path),
        "model_size_bytes": os.path.getsize(model_path),
        "rows": int(len(test_features)),
        "iterations": int(iterations),
        "warmup_iterations": int(warmup),
        "session_load_ms": session_load_ms,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "auc": metrics["auc"],
        "labelled_events": metrics["rows"],
        "latency_ns": _stats(latencies),
        "throughput_events_per_sec": iterations / wall_seconds if wall_seconds > 0 else 0.0,
        "batch_throughput": batch_results,
        "cpu": {
            "wall_seconds": wall_seconds,
            "cpu_seconds": cpu_seconds,
            "utilization_percent": 100.0 * cpu_seconds / wall_seconds if wall_seconds else 0.0,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        },
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "onnxruntime_version": ort.__version__,
    }
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
    return result
