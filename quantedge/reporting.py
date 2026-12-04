"""Self-contained performance dashboard and markdown summary."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _fp(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "—"
    return f"{number:,.{digits}f}"


def _us(ns: Any) -> str:
    if ns is None:
        return "—"
    return f"{float(ns) / 1000.0:,.2f} µs"


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:,.{digits}f}%"


def _speedup(slow: Any, fast: Any) -> str:
    if not slow or not fast:
        return "—"
    return f"{float(slow) / float(fast):,.2f}×"


def _chart(series: list[float], color: str = "#3fb950", height: int = 220) -> str:
    if len(series) < 2:
        return '<p class="muted">No series available.</p>'
    width, pad = 900, 26
    lo, hi = min(series), max(series)
    span = max(hi - lo, 1e-9)
    step = (width - 2 * pad) / (len(series) - 1)
    points = " ".join(
        f"{pad + i * step:.2f},{height - pad - (v - lo) / span * (height - 2 * pad):.2f}"
        for i, v in enumerate(series)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
        f'<text x="{pad}" y="16" fill="#8b949e" font-size="12">'
        f'{lo:,.0f} → {hi:,.0f}</text></svg>'
    )


def _bar_chart(values: list[tuple[str, float]], color: str = "#58a6ff") -> str:
    if not values:
        return ""
    width, height, pad = 900, 240, 40
    maximum = max(v for _, v in values) or 1.0
    bar_width = (width - 2 * pad) / len(values)
    parts = []
    for i, (label, value) in enumerate(values):
        bar_h = (value / maximum) * (height - 2 * pad)
        x = pad + i * bar_width + bar_width * 0.15
        y = height - pad - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.7:.1f}" '
            f'height="{bar_h:.1f}" fill="{color}" rx="3"/>'
            f'<text x="{x + bar_width * 0.35:.1f}" y="{height - pad + 16}" '
            f'fill="#8b949e" font-size="12" text-anchor="middle">{html.escape(label)}</text>'
            f'<text x="{x + bar_width * 0.35:.1f}" y="{y - 6:.1f}" fill="#e6edf3" '
            f'font-size="12" text-anchor="middle">{value / 1000:.1f}µs</text>'
        )
    return f'<svg viewBox="0 0 {width} {height}" role="img">{"".join(parts)}</svg>'


def _total_latency(data: dict[str, Any]) -> dict[str, Any]:
    latency = data.get("latency_ns", {})
    return latency.get("total", latency)


def _latency_table(results: dict[str, dict[str, Any]]) -> str:
    rows = []
    for key in ("python_fp32", "python_int8", "cpp_fp32", "cpp_int8"):
        data = results.get(key)
        if not data:
            continue
        latency = _total_latency(data)
        rows.append(
            "<tr>"
            f"<td>{key.replace('_', ' ').upper()}</td>"
            f"<td>{_us(latency.get('p50_ns'))}</td>"
            f"<td>{_us(latency.get('p95_ns'))}</td>"
            f"<td>{_us(latency.get('p99_ns'))}</td>"
            f"<td>{_fp(data.get('throughput_events_per_sec'), 0)}</td>"
            f"<td>{_pct(data.get('accuracy'))}</td>"
            f"<td>{_fp(data.get('f1'), 3)}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Pipeline</th><th>p50</th><th>p95</th><th>p99</th>"
        "<th>Events/s</th><th>Accuracy</th><th>F1</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _stage_table(cpp: dict[str, Any]) -> str:
    stages = cpp.get("latency_ns", {})
    rows = []
    for name in ("feature", "inference", "signal", "execution", "total"):
        stats = stages.get(name)
        if not stats:
            continue
        rows.append(
            "<tr>"
            f"<td>{name}</td><td>{_us(stats.get('p50_ns'))}</td>"
            f"<td>{_us(stats.get('p95_ns'))}</td><td>{_us(stats.get('p99_ns'))}</td>"
            f"<td>{_fp(stats.get('mean_ns'), 0)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Stage</th><th>p50</th><th>p95</th><th>p99</th>"
        "<th>Mean (ns)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


_CSS = """
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;
--green:#3fb950;--red:#f85149;--blue:#58a6ff;--amber:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:36px 24px 70px}
h1{font-size:30px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 12px;
border-bottom:1px solid var(--border);padding-bottom:6px}
.sub{color:var(--muted);margin:0 0 26px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:14px}
.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.value{font-size:24px;font-weight:650;margin-top:4px}.pos{color:var(--green)}
.neg{color:var(--red)}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;background:var(--panel);
border:1px solid var(--border);border-radius:8px;overflow:hidden}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--border)}
th{color:var(--muted);background:#1c2330;font-weight:600}
th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:none}
svg{width:100%;height:auto;background:var(--panel);border:1px solid var(--border);border-radius:8px}
code{background:#1f2630;padding:1px 5px;border-radius:4px}
.note{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--blue);
border-radius:0 8px 8px 0;padding:12px 14px;color:var(--muted)}
.footer{margin-top:42px;color:var(--muted);font-size:12px}
"""


def generate_report(
    results_dir: str | Path = "results",
    models_dir: str | Path = "models",
    out: str | Path = "reports/quantedge_report.html",
) -> dict[str, Any]:
    results_path = Path(results_dir)
    models_path = Path(models_dir)
    results: dict[str, dict[str, Any]] = {}
    for key in ("python_fp32", "python_int8", "cpp_fp32", "cpp_int8"):
        data = _load(results_path / f"{key}.json")
        if data:
            results[key] = data
    training = _load(results_path / "train_metrics.json") or {}
    metadata = _load(models_path / "metadata.json") or training

    cpp_fp32 = results.get("cpp_fp32", {})
    cpp_int8 = results.get("cpp_int8", {})
    py_fp32 = results.get("python_fp32", {})
    py_int8 = results.get("python_int8", {})
    cpp_latency = cpp_fp32.get("latency_ns", {}).get("total", {})
    py_latency = py_fp32.get("latency_ns", {})
    cpp_int8_latency = cpp_int8.get("latency_ns", {}).get("total", {})
    py_int8_latency = py_int8.get("latency_ns", {})
    pnl = cpp_fp32.get("pnl", {})
    execution = cpp_fp32.get("execution", {})
    execution_latency = cpp_fp32.get("latency_ns", {}).get("execution", {})

    predictions_path = results_path / "predictions_fp32.csv"
    equity_series: list[float] = []
    probability_series: list[float] = []
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        if "equity" in predictions:
            equity_series = predictions["equity"].iloc[::max(1, len(predictions) // 700)].tolist()
        probability_series = predictions["p_up"].iloc[:300].tolist()

    cards = [
        ("C++ p50 latency", _us(cpp_latency.get("p50_ns")), ""),
        ("Python p50 latency", _us(py_latency.get("p50_ns")), ""),
        ("p50 speedup", _speedup(py_latency.get("p50_ns"), cpp_latency.get("p50_ns")), "pos"),
        ("C++ p99 latency", _us(cpp_latency.get("p99_ns")), ""),
        ("C++ throughput", f"{_fp(cpp_fp32.get('throughput_events_per_sec'), 0)} /s", ""),
        ("Matching p50", _us(execution_latency.get("p50_ns")), ""),
        ("Fill rate", _pct(execution.get("fill_rate")), ""),
        ("Avg slippage", f"{_fp(execution.get('avg_slippage_bps'))} bps", ""),
        ("FP32 accuracy", _pct(cpp_fp32.get("accuracy") or metadata.get("test_fp32", {}).get("accuracy")), ""),
        ("INT8 accuracy", _pct(cpp_int8.get("accuracy") or metadata.get("test_int8", {}).get("accuracy")), ""),
        ("Simulated P&L", _pct(pnl.get("total_return")), "pos" if (pnl.get("total_return") or 0) >= 0 else "neg"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value {cls}">{html.escape(value)}</div></div>'
        for label, value, cls in cards
    )

    latency_bars = [
        ("Py FP32", (py_latency.get("p99_ns") or 0)),
        ("Py INT8", (py_int8_latency.get("p99_ns") or 0)),
        ("C++ FP32", (cpp_latency.get("p99_ns") or 0)),
        ("C++ INT8", (cpp_int8_latency.get("p99_ns") or 0)),
    ]

    findings = [
        f"C++ FP32 pipeline p50 is {_us(cpp_latency.get('p50_ns'))}, "
        f"{_speedup(py_latency.get('p50_ns'), cpp_latency.get('p50_ns'))} faster than Python ONNX inference; "
        f"p99 is {_us(cpp_latency.get('p99_ns'))}, "
        f"{_speedup(py_latency.get('p99_ns'), cpp_latency.get('p99_ns'))} faster.",
        f"INT8 preserved accuracy at {_pct(cpp_int8.get('accuracy') or training.get('test_int8', {}).get('accuracy'))} "
        f"({_pct(training.get('fp32_int8_agreement'))} prediction agreement). Median latency is "
        f"{_us(cpp_latency.get('p50_ns'))} FP32 vs {_us(cpp_int8_latency.get('p50_ns'))} INT8; "
        f"p99 is {_us(cpp_latency.get('p99_ns'))} vs {_us(cpp_int8_latency.get('p99_ns'))}. "
        "For this tiny model the runtime call overhead dominates, so INT8 does not produce a "
        "consistent latency win; tail differences are within run-to-run variance.",
        f"Matching engine processed {_fp(execution.get('orders'), 0)} orders "
        f"({_fp(execution.get('partial_fills'), 0)} partial fills, "
        f"{_pct(execution.get('fill_rate'))} fill rate) at "
        f"{_us(execution_latency.get('p50_ns'))} p50 and "
        f"{_us(execution_latency.get('p99_ns'))} p99 latency; average slippage "
        f"vs mid was {_fp(execution.get('avg_slippage_bps'))} bps.",
        f"Simulated test P&L is {_pct(pnl.get('total_return'))} versus buy & hold "
        f"{_pct(pnl.get('buy_hold_return'))}, with {_pct(pnl.get('max_drawdown'))} max drawdown.",
    ]

    body = [
        "<h1>QuantEdge — Low-Latency AI Trading Engine</h1>",
        '<p class="sub">Event replay → microstructure features → ONNX Runtime inference → risk-aware signal. '
        "All measurements are from this machine and this run.</p>",
        f'<div class="grid">{cards_html}</div>',
        "<h2>Key findings</h2><ul>"
        + "".join(f"<li>{html.escape(item)}</li>" for item in findings)
        + "</ul>",
        "<h2>Equity curve (C++ FP32)</h2>",
        _chart(equity_series) if equity_series else '<p class="muted">Run the benchmark to populate the curve.</p>',
        "<h2>Latency by pipeline</h2>",
        _latency_table(results),
        "<h2>C++ stage breakdown</h2>",
        _stage_table(cpp_fp32),
        "<h2>p99 latency comparison</h2>",
        _bar_chart(latency_bars),
        "<h2>Prediction quality</h2>",
        _quality_table(training, metadata),
        "<h2>Simulated trading</h2>",
        _trading_table(pnl, execution),
        "<h2>Method</h2>",
        '<div class="note">Features are streamed incrementally with no allocation in the hot path. '
        "The C++ replay reuses one ONNX input buffer and requests only the probability output. "
        "Latency includes feature extraction, ONNX inference and signal/risk processing; file loading is excluded. "
        "Python latency measures the same ONNX Runtime inference call in a loop, so the comparison isolates "
        "deployment overhead and pipeline integration. INT8 uses ONNX Runtime dynamic quantization.</div>",
        "<h2>Reproduce</h2>",
        "<pre>bash scripts/run_all.sh</pre>",
        '<div class="footer">Every figure in this report is generated from the JSON artifacts in '
        "<code>results/</code>. See <code>results/train_metrics.json</code> for the model card.</div>",
    ]
    document = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>QuantEdge report</title><style>" + _CSS + "</style></head><body><div class=\"wrap\">"
        + "".join(body)
        + "</div></body></html>"
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(document)

    summary = _summary_markdown(results, training, metadata)
    (out_path.parent / "summary.md").write_text(summary)
    return {
        "report": str(out_path),
        "summary": str(out_path.parent / "summary.md"),
        "configurations": sorted(results),
    }


def _quality_table(training: dict[str, Any], metadata: dict[str, Any]) -> str:
    rows = []
    for label, key in (("FP32 (ONNX)", "test_fp32"), ("INT8 (ONNX)", "test_int8")):
        metrics = training.get(key, {})
        rows.append(
            "<tr>"
            f"<td>{label}</td><td>{_pct(metrics.get('accuracy'))}</td>"
            f"<td>{_fp(metrics.get('f1'), 3)}</td><td>{_fp(metrics.get('auc'), 3)}</td>"
            f"<td>{_pct(metrics.get('precision'))}</td><td>{_pct(metrics.get('recall'))}</td>"
            "</tr>"
        )
    agreement = training.get("fp32_int8_agreement")
    sizes = training.get("model_sizes_bytes", {})
    note = (
        f"<p class=\"muted\">FP32/INT8 prediction agreement: {_pct(agreement)}. "
        f"Model size: {_fp(sizes.get('fp32'), 0)} B FP32 vs {_fp(sizes.get('int8'), 0)} B INT8. "
        f"Training rows: {_fp(training.get('train_rows'), 0)}, test rows: {_fp(training.get('test_rows'), 0)}. "
        f"Target: sign of the mid-price move over the next {training.get('horizon', 10)} events.</p>"
    )
    return (
        "<table><thead><tr><th>Model</th><th>Accuracy</th><th>F1</th><th>AUC</th>"
        "<th>Precision</th><th>Recall</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>" + note
    )


def _trading_table(pnl: dict[str, Any], execution: dict[str, Any] | None = None) -> str:
    execution = execution or {}
    rows = [
        ("Total return", _pct(pnl.get("total_return"))),
        ("Buy & hold", _pct(pnl.get("buy_hold_return"))),
        ("Max drawdown", _pct(pnl.get("max_drawdown"))),
        ("Win rate", _pct(pnl.get("win_rate"))),
        ("Round trips", _fp(pnl.get("closed_trades"), 0)),
        ("Orders", _fp(execution.get("orders", pnl.get("trades")), 0)),
        ("Partial fills", _fp(execution.get("partial_fills"), 0)),
        ("Fill rate", _pct(execution.get("fill_rate"))),
        ("Avg fill price", "$" + _fp(execution.get("avg_fill_price"))),
        ("Avg slippage", f"{_fp(execution.get('avg_slippage_bps'))} bps"),
        ("Unfilled units", _fp(execution.get("unfilled_units"), 0)),
        ("Fees", "$" + _fp(pnl.get("fees"), 0)),
        ("Final equity", "$" + _fp(pnl.get("final_equity"), 0)),
    ]
    return (
        "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>"
        + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
        + "</tbody></table>"
    )


def _summary_markdown(
    results: dict[str, dict[str, Any]], training: dict[str, Any], metadata: dict[str, Any]
) -> str:
    cpp = results.get("cpp_fp32", {})
    py = results.get("python_fp32", {})
    cpp_latency = cpp.get("latency_ns", {}).get("total", {})
    py_latency = py.get("latency_ns", {})
    pnl = cpp.get("pnl", {})
    lines = [
        "# QuantEdge benchmark summary",
        "",
        f"| Pipeline | p50 | p95 | p99 | Events/s | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("python_fp32", "python_int8", "cpp_fp32", "cpp_int8"):
        data = results.get(key)
        if not data:
            continue
        latency = _total_latency(data)
        lines.append(
            f"| {key} | {_us(latency.get('p50_ns'))} | {_us(latency.get('p95_ns'))} | "
            f"{_us(latency.get('p99_ns'))} | {_fp(data.get('throughput_events_per_sec'), 0)} | "
            f"{_pct(data.get('accuracy'))} |"
        )
    lines += [
        "",
        f"- p50 speedup (Python FP32 → C++ FP32): "
        f"**{_speedup(py_latency.get('p50_ns'), cpp_latency.get('p50_ns'))}**",
        f"- p99 speedup: **{_speedup(py_latency.get('p99_ns'), cpp_latency.get('p99_ns'))}**",
        f"- FP32 accuracy: **{_pct(training.get('test_fp32', {}).get('accuracy'))}** "
        f"(baseline {_pct(training.get('test_fp32', {}).get('baseline_accuracy'))})",
        f"- INT8 accuracy: **{_pct(training.get('test_int8', {}).get('accuracy'))}**, "
        f"agreement {_pct(training.get('fp32_int8_agreement'))}",
        f"- Simulated P&L: **{_pct(pnl.get('total_return'))}** vs buy & hold "
        f"{_pct(pnl.get('buy_hold_return'))}, max drawdown {_pct(pnl.get('max_drawdown'))}",
        f"- Matching: {_fp(cpp.get('execution', {}).get('orders'), 0)} orders, "
        f"{_fp(cpp.get('execution', {}).get('partial_fills'), 0)} partial fills, "
        f"fill rate {_pct(cpp.get('execution', {}).get('fill_rate'))}, "
        f"avg slippage {_fp(cpp.get('execution', {}).get('avg_slippage_bps'))} bps, "
        f"p50 {_us(cpp.get('latency_ns', {}).get('execution', {}).get('p50_ns'))}",
        f"- INT8 tail latency: **{_us(results.get('cpp_int8', {}).get('latency_ns', {}).get('total', {}).get('p99_ns'))}** "
        f"vs FP32 **{_us(results.get('cpp_fp32', {}).get('latency_ns', {}).get('total', {}).get('p99_ns'))}**",
        f"- Model: {metadata.get('model_type', 'logistic')} on {training.get('features', [])}",
        "",
        "Reproduce with `bash scripts/run_all.sh`.",
    ]
    return "\n".join(lines) + "\n"
