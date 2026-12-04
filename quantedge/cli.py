"""QuantEdge command line interface."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .benchmark import benchmark_python
from .data import generate_market_data, save_market_data
from .model import evaluate_onnx, train_model
from .reporting import generate_report

ROOT = Path(__file__).resolve().parent.parent


def _print_metrics(metrics: dict[str, Any], title: str) -> None:
    print(f"\n{title}")
    print(f"  accuracy:  {metrics.get('accuracy', 0):.4f}")
    print(f"  F1:        {metrics.get('f1', 0):.4f}")
    print(f"  AUC:       {metrics.get('auc', 0):.4f}")
    print(f"  precision: {metrics.get('precision', 0):.4f}")
    print(f"  recall:    {metrics.get('recall', 0):.4f}")
    print(f"  rows:      {metrics.get('rows', 0):,}")


def cmd_generate(args: argparse.Namespace) -> int:
    frame = generate_market_data(rows=args.rows, seed=args.seed)
    summary = save_market_data(
        frame,
        data_dir=args.data_dir,
        train_fraction=args.train_fraction,
        horizon=args.horizon,
        warmup=args.warmup,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    metadata = train_model(
        args.data,
        out_dir=args.models_dir,
        results_dir=args.results_dir,
        model_type=args.model,
        train_fraction=args.train_fraction,
        C=args.C,
        seed=args.seed,
        long_threshold=args.long_threshold,
        short_threshold=args.short_threshold,
    )
    _print_metrics(metadata["test_fp32"], "FP32 test metrics")
    _print_metrics(metadata["test_int8"], "INT8 test metrics")
    print(f"\nFP32/INT8 agreement: {metadata['fp32_int8_agreement']:.4f}")
    print(f"FP32 model: {metadata['artifacts']['fp32']}")
    print(f"INT8 model: {metadata['artifacts']['int8']}")
    print(f"Metadata:   {Path(args.models_dir) / 'metadata.json'}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    metrics = evaluate_onnx(args.model, args.data, train_fraction=args.train_fraction)
    _print_metrics(metrics, f"Evaluation · {args.model}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    result = benchmark_python(
        args.model,
        args.data,
        iterations=args.iterations,
        warmup=args.warmup,
        out=args.out,
        train_fraction=args.train_fraction,
    )
    latency = result["latency_ns"]
    print(f"\nPython ONNX inference · {args.model}")
    print(f"  p50:        {latency['p50_ns'] / 1000:.2f} µs")
    print(f"  p95:        {latency['p95_ns'] / 1000:.2f} µs")
    print(f"  p99:        {latency['p99_ns'] / 1000:.2f} µs")
    print(f"  throughput: {result['throughput_events_per_sec']:,.0f} events/s")
    print(f"  accuracy:   {result['accuracy']:.4f}")
    if args.out:
        print(f"  result:     {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    result = generate_report(args.results_dir, args.models_dir, args.out)
    print(f"Report:  {Path(result['report']).resolve()}")
    print(f"Summary: {Path(result['summary']).resolve()}")
    print(f"Configurations: {', '.join(result['configurations'])}")
    return 0


def _run_cpp_benchmark(
    model: str, out: str, runs: int, predictions: str | None = None
) -> None:
    binary = ROOT / "build" / "quantedge_replay"
    if not binary.exists():
        raise SystemExit(
            "C++ binary not found. Build it with: bash scripts/build.sh"
        )
    command = [
        str(binary),
        "--data",
        "data/test.csv",
        "--model",
        model,
        "--eval-start",
        "20",
        "--runs",
        str(runs),
        "--warmup-runs",
        "2",
        "--min-hold",
        "20",
        "--lot-size",
        "500",
        "--max-position",
        "500",
        "--liquidity-fraction",
        "10",
        "--out",
        out,
    ]
    if predictions:
        command += ["--predictions-out", predictions]
    print(f"Running {' '.join(command)}")
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        raise SystemExit(f"C++ benchmark failed with exit code {completed.returncode}")


def cmd_pipeline(args: argparse.Namespace) -> int:
    print(f"Generating {args.rows:,} events...")
    frame = generate_market_data(rows=args.rows, seed=args.seed)
    summary = save_market_data(frame, data_dir=args.data_dir)
    print(f"  data hash: {summary.hash[:16]}...  test rows: {summary.test_rows:,}")

    print("Training model and exporting ONNX...")
    metadata = train_model(
        str(Path(args.data_dir) / "market.csv"),
        out_dir=args.models_dir,
        results_dir=args.results_dir,
        seed=args.seed,
    )
    print(
        f"  accuracy {metadata['test_fp32']['accuracy']:.4f}, "
        f"AUC {metadata['test_fp32']['auc']:.4f}, "
        f"INT8 agreement {metadata['fp32_int8_agreement']:.2f}"
    )

    for name in ("fp32", "int8"):
        model = str(Path(args.models_dir) / f"quantedge_{name}.onnx")
        predictions = (
            str(Path(args.results_dir) / "predictions_fp32.csv") if name == "fp32" else None
        )
        _run_cpp_benchmark(
            model,
            str(Path(args.results_dir) / f"cpp_{name}.json"),
            args.runs,
            predictions,
        )
        result = benchmark_python(
            model,
            str(Path(args.data_dir) / "market.csv"),
            iterations=args.iterations,
            out=str(Path(args.results_dir) / f"python_{name}.json"),
        )
        print(
            f"  {name.upper()}: C++ p50 "
            f"{_cpp_p50(Path(args.results_dir) / f'cpp_{name}.json'):.2f} µs · "
            f"Python p50 {result['latency_ns']['p50_ns'] / 1000:.2f} µs"
        )

    result = generate_report(args.results_dir, args.models_dir, args.out)
    print(f"\nReport: {Path(result['report']).resolve()}")
    print(f"Summary: {Path(result['summary']).resolve()}")
    return 0


def _cpp_p50(path: Path) -> float:
    try:
        data = json.loads(path.read_text())
        return data["latency_ns"]["total"]["p50_ns"] / 1000.0
    except Exception:
        return 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantedge", description="Low-latency AI trading engine with matching execution")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate deterministic LOB event data")
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--warmup", type=int, default=20)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train and export FP32/INT8 ONNX models")
    p.add_argument("--data", default="data/market.csv")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--model", default="logistic", choices=["logistic", "mlp"])
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--C", type=float, default=0.03)
    p.add_argument("--long-threshold", type=float, default=0.60)
    p.add_argument("--short-threshold", type=float, default=0.40)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="evaluate an ONNX model on the test split")
    p.add_argument("--model", default="models/quantedge_fp32.onnx")
    p.add_argument("--data", default="data/market.csv")
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("benchmark-python", help="measure Python ONNX Runtime latency")
    p.add_argument("--model", default="models/quantedge_fp32.onnx")
    p.add_argument("--data", default="data/market.csv")
    p.add_argument("--iterations", type=int, default=5_000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("report", help="build the HTML dashboard from result JSON")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--out", default="reports/quantedge_report.html")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("pipeline", help="generate → train → C++/Python benchmarks → report")
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--iterations", type=int, default=5_000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default="reports/quantedge_report.html")
    p.set_defaults(func=cmd_pipeline)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
