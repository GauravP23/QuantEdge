"""Optional Streamlit dashboard: streamlit run dashboard/streamlit_app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="QuantEdge", page_icon="⚡", layout="wide")
st.title("⚡ QuantEdge — Low-Latency AI Trading Engine")
st.caption("Event replay → microstructure features → ONNX Runtime → risk-aware signal")

training = json.loads((RESULTS / "train_metrics.json").read_text()) if (RESULTS / "train_metrics.json").exists() else {}

columns = st.columns(4)
for column, key in zip(columns, ("python_fp32", "python_int8", "cpp_fp32", "cpp_int8")):
    path = RESULTS / f"{key}.json"
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    latency = data.get("latency_ns", {})
    column.metric(key.replace("_", " ").upper() + " p50", f"{latency.get('p50_ns', 0) / 1000:.2f} µs")
    column.metric("Accuracy", f"{data.get('accuracy', 0) * 100:.2f}%")
    column.metric("Throughput", f"{data.get('throughput_events_per_sec', 0):,.0f}/s")

st.header("Latency")
rows = []
for key in ("python_fp32", "python_int8", "cpp_fp32", "cpp_int8"):
    path = RESULTS / f"{key}.json"
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    latency = data.get("latency_ns", {})
    rows.append(
        {
            "pipeline": key,
            "p50_us": latency.get("p50_ns", 0) / 1000,
            "p95_us": latency.get("p95_ns", 0) / 1000,
            "p99_us": latency.get("p99_ns", 0) / 1000,
            "events_per_sec": data.get("throughput_events_per_sec", 0),
            "accuracy": data.get("accuracy", 0),
        }
    )
if rows:
    frame = pd.DataFrame(rows).set_index("pipeline")
    st.dataframe(frame.style.format({"p50_us": "{:.2f}", "p95_us": "{:.2f}", "p99_us": "{:.2f}", "events_per_sec": "{:,.0f}", "accuracy": "{:.2%}"}))
    st.bar_chart(frame[["p50_us", "p95_us", "p99_us"]])

st.header("Predictions")
predictions = RESULTS / "predictions_fp32.csv"
if predictions.exists():
    frame = pd.read_csv(predictions)
    st.line_chart(frame.set_index("timestamp_ns")[["equity", "mid"]].reset_index(drop=True))
    st.caption("Simulated equity and mid price over the held-out test replay.")

st.header("Model card")
if training:
    left, right = st.columns(2)
    with left:
        st.metric("FP32 accuracy", f"{training.get('test_fp32', {}).get('accuracy', 0) * 100:.2f}%")
        st.metric("FP32 F1", f"{training.get('test_fp32', {}).get('f1', 0):.3f}")
    with right:
        st.metric("INT8 accuracy", f"{training.get('test_int8', {}).get('accuracy', 0) * 100:.2f}%")
        st.metric("FP32/INT8 agreement", f"{training.get('fp32_int8_agreement', 0) * 100:.1f}%")
    st.json({k: training.get(k) for k in ("model_type", "horizon", "train_rows", "test_rows", "features")})

st.info("Run `bash scripts/run_all.sh` to regenerate every artifact on this machine.")
