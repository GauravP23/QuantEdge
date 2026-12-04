"""Model training, ONNX export, quantization and inference helpers."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from .data import load_market_data
from .features import FEATURE_NAMES, HORIZON, WARMUP, build_dataset

logging.getLogger("onnxruntime.quantization").setLevel(logging.ERROR)

DEFAULT_LONG_THRESHOLD = 0.60
DEFAULT_SHORT_THRESHOLD = 0.40
DEFAULT_COMMISSION_BPS = 0.5


def _make_pipeline(model_type: str, seed: int, C: float) -> Pipeline:
    if model_type == "logistic":
        estimator = LogisticRegression(max_iter=2_000, C=C, random_state=seed)
    elif model_type == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=60,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown model type {model_type!r}")
    return make_pipeline(StandardScaler(), estimator)


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _probability_output(outputs: list[np.ndarray], names: list[str]) -> np.ndarray:
    """Extract P(class=1) from ONNX outputs (zipmap disabled)."""
    for name, value in zip(names, outputs):
        array = np.asarray(value)
        if array.ndim == 2 and array.shape[1] >= 2:
            return array[:, 1].astype(np.float64)
        if "prob" in name.lower() and array.ndim == 2 and array.shape[1] == 1:
            return array[:, 0].astype(np.float64)
    for value in outputs:
        array = np.asarray(value)
        if array.ndim == 2 and array.shape[1] == 1:
            return array[:, 0].astype(np.float64)
    raise RuntimeError("could not locate probability output in ONNX model")


def export_onnx(pipeline: Pipeline, path: str | Path, n_features: int = len(FEATURE_NAMES)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=[("float_input", FloatTensorType([None, n_features]))],
        options={id(pipeline): {"zipmap": False}},
        target_opset=17,
    )
    # skl2onnx can emit duplicate default-domain opset imports; ONNX Runtime's
    # quantizer rejects duplicates, so collapse them deterministically.
    seen: set[tuple[str, int]] = set()
    unique = []
    for opset in onnx_model.opset_import:
        key = (opset.domain, opset.version)
        if key not in seen:
            seen.add(key)
            unique.append(opset)
    del onnx_model.opset_import[:]
    onnx_model.opset_import.extend(unique)
    onnx_model.producer_name = "QuantEdge"
    onnx.save(onnx_model, path)
    return path


def quantize_model(fp32_path: str | Path, int8_path: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    return int8_path


def onnx_predictions(
    model_path: str | Path,
    features: np.ndarray,
    *,
    batch_size: int = 4_096,
) -> np.ndarray:
    session = ort.InferenceSession(
        str(model_path), sess_options=_session_options(), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]
    probabilities: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = np.ascontiguousarray(features[start : start + batch_size], dtype=np.float32)
        outputs = session.run(output_names, {input_name: batch})
        probabilities.append(_probability_output(outputs, output_names))
    return np.concatenate(probabilities) if probabilities else np.zeros(0)


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
    long_threshold: float = DEFAULT_LONG_THRESHOLD,
    short_threshold: float = DEFAULT_SHORT_THRESHOLD,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    signals = {
        "long": int(np.sum(probabilities >= long_threshold)),
        "short": int(np.sum(probabilities <= short_threshold)),
        "flat": int(
            np.sum((probabilities > short_threshold) & (probabilities < long_threshold))
        ),
    }
    total = max(len(probabilities), 1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "baseline_accuracy": float(max(labels.mean(), 1 - labels.mean())),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "signal_counts": signals,
        "signal_rate": {key: value / total for key, value in signals.items()},
        "rows": int(len(labels)),
        "mean_probability": float(probabilities.mean()),
    }


def train_model(
    data_path: str | Path = "data/market.csv",
    *,
    out_dir: str | Path = "models",
    results_dir: str | Path = "results",
    model_type: str = "logistic",
    train_fraction: float = 0.7,
    horizon: int = HORIZON,
    warmup: int = WARMUP,
    C: float = 0.03,
    seed: int = 42,
    long_threshold: float = DEFAULT_LONG_THRESHOLD,
    short_threshold: float = DEFAULT_SHORT_THRESHOLD,
) -> dict[str, Any]:
    frame = load_market_data(data_path)
    dataset = build_dataset(frame, horizon=horizon, warmup=warmup)
    features = dataset["features"]
    labels = dataset["labels"]
    valid = dataset["valid"]
    split = int(len(frame) * train_fraction)
    row_index = np.arange(len(frame))
    train_mask = valid & (row_index < split)
    test_mask = valid & (row_index >= split)
    if train_mask.sum() < 500 or test_mask.sum() < 100:
        raise ValueError("not enough valid rows for train/test split")

    pipeline = _make_pipeline(model_type, seed, C)
    pipeline.fit(features[train_mask], labels[train_mask])
    train_probs = pipeline.predict_proba(features[train_mask])[:, 1]
    test_probs = pipeline.predict_proba(features[test_mask])[:, 1]

    out_dir = Path(out_dir)
    fp32_path = export_onnx(pipeline, out_dir / "quantedge_fp32.onnx")
    int8_path = quantize_model(fp32_path, out_dir / "quantedge_int8.onnx")
    fp32_onnx_probs = onnx_predictions(fp32_path, features[test_mask])
    int8_onnx_probs = onnx_predictions(int8_path, features[test_mask])
    agreement = float(np.mean((fp32_onnx_probs >= 0.5) == (int8_onnx_probs >= 0.5)))

    metrics = {
        "model_type": model_type,
        "features": list(FEATURE_NAMES),
        "horizon": horizon,
        "warmup": warmup,
        "seed": seed,
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "split_index": split,
        "thresholds": {"long": long_threshold, "short": short_threshold},
        "train": classification_metrics(
            labels[train_mask],
            train_probs,
            long_threshold=long_threshold,
            short_threshold=short_threshold,
        ),
        "test_sklearn": classification_metrics(
            labels[test_mask],
            test_probs,
            long_threshold=long_threshold,
            short_threshold=short_threshold,
        ),
        "test_fp32": classification_metrics(
            labels[test_mask],
            fp32_onnx_probs,
            long_threshold=long_threshold,
            short_threshold=short_threshold,
        ),
        "test_int8": classification_metrics(
            labels[test_mask],
            int8_onnx_probs,
            long_threshold=long_threshold,
            short_threshold=short_threshold,
        ),
        "fp32_int8_agreement": agreement,
        "model_sizes_bytes": {
            "fp32": os.path.getsize(fp32_path),
            "int8": os.path.getsize(int8_path),
        },
        "data_hash": None,
    }
    # Hash the exact training CSV for provenance.
    from .data import data_hash

    metrics["data_hash"] = data_hash(frame)
    if model_type == "logistic":
        coefficients = pipeline.named_steps["logisticregression"].coef_[0].tolist()
        metrics["coefficients"] = dict(zip(FEATURE_NAMES, [float(c) for c in coefficients]))
    metadata = {
        **metrics,
        "artifacts": {
            "fp32": str(fp32_path),
            "int8": str(int8_path),
            "data": str(data_path),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    (results_path / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metadata


def evaluate_onnx(
    model_path: str | Path,
    data_path: str | Path = "data/market.csv",
    *,
    train_fraction: float = 0.7,
) -> dict[str, Any]:
    frame = load_market_data(data_path)
    dataset = build_dataset(frame)
    split = int(len(frame) * train_fraction)
    test_mask = dataset["valid"] & (np.arange(len(frame)) >= split)
    probabilities = onnx_predictions(model_path, dataset["features"][test_mask])
    return classification_metrics(dataset["labels"][test_mask], probabilities)
