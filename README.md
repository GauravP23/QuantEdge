# QuantEdge — Low-Latency AI Trading Engine

[![CI](https://github.com/GauravP23/QuantEdge/actions/workflows/ci.yml/badge.svg)](https://github.com/GauravP23/QuantEdge/actions/workflows/ci.yml)

A unified C++/Python system that replays market data, extracts microstructure
features, runs an ONNX model, converts predictions into risk-checked orders, and
executes them through a price-time-priority matching engine.

**C++20 · Python · ONNX Runtime · scikit-learn · CMake · GoogleTest · Catch2**

```text
Market data → Features → AI inference → Signal/risk → Matching engine → Fills/P&L
```

The project has two clearly separated modules:

- **AI inference:** feature extraction, ONNX Runtime, signal and risk.
- **Matching engine:** limit/market orders, price-time priority, partial fills,
  cancellation and modification.

---

## What it demonstrates

- **C++ systems programming:** order book, matching engine, execution simulator.
- **AI model deployment:** Python-trained model exported to ONNX, run from C++.
- **Low-latency inference:** incremental features, preallocated buffers,
  single-threaded runtime, per-stage timing.
- **Trading mechanics:** price-time priority, passive fills, partial fills,
  order cancellation, transaction costs.
- **Risk management:** spread filter, holding period, lot sizing, position cap,
  order validation.
- **Quantitative evaluation:** accuracy/F1/AUC, simulated P&L, drawdown,
  win rate, p50/p95/p99 latency, throughput, CPU and RSS.
- **Benchmarking:** Python vs C++, FP32 vs INT8, inference vs matching vs
  end-to-end latency.
- **Dashboard:** self-contained HTML report plus optional Streamlit app.

---

## Quick start

```bash
cd quantedge

# 1. Python dependencies
python3 -m pip install --user -r requirements.txt

# 2. ONNX Runtime C++ package
bash scripts/setup_onnxruntime.sh

# 3. Data → model → build/tests → benchmarks → report
bash scripts/run_all.sh

# Open the result
xdg-open reports/quantedge_report.html
```

Useful overrides:

```bash
ROWS=200000 RUNS=10 ITERATIONS=10000 bash scripts/run_all.sh
```

Manual run:

```bash
python3 -m quantedge generate --rows 100000 --seed 42
python3 -m quantedge train
bash scripts/build.sh

ctest --test-dir build --output-on-failure   # 43 C++ tests
python3 -m pytest                            # 14 Python tests

./build/quantedge_replay --data data/test.csv \
  --model models/quantedge_fp32.onnx \
  --eval-start 20 --runs 5 --warmup-runs 2 \
  --min-hold 20 --lot-size 500 --max-position 500 \
  --out results/cpp_fp32.json \
  --predictions-out results/predictions_fp32.csv

python3 -m quantedge benchmark-python \
  --model models/quantedge_fp32.onnx --iterations 5000 \
  --out results/python_fp32.json

python3 -m quantedge report
```

Optional Streamlit dashboard:

```bash
pip install streamlit
streamlit run dashboard/streamlit_app.py
```

---

## Measured results

100,000 synthetic events, 30,000 out-of-sample events, single-threaded ONNX
Runtime, Linux x86-64. C++ latency includes features, inference, signal/risk and
matching; Python latency measures ONNX inference.

| Pipeline | p50 | p95 | p99 | Events/s | Accuracy |
|---|---:|---:|---:|---:|---:|
| Python ONNX FP32 | 7.39 µs | 8.14 µs | 14.79 µs | 128,589 | 67.33% |
| Python ONNX INT8 | 7.29 µs | 8.04 µs | 14.64 µs | 130,638 | 67.33% |
| **C++ ONNX FP32** | **2.87 µs** | **3.13 µs** | **3.95 µs** | **335,084** | **67.33%** |
| **C++ ONNX INT8** | **2.88 µs** | **3.13 µs** | **4.91 µs** | **333,443** | **67.33%** |

**Pipeline speedup (FP32):** 2.58× at p50, 3.75× at p99, 2.61× throughput.

**Signal and matching latency (C++ FP32):**

| Stage | p50 | p99 |
|---|---:|---:|
| Feature extraction | 0.07 µs | 0.33 µs |
| ONNX inference | 2.77 µs | 3.65 µs |
| Signal + risk | 0.03 µs | 0.04 µs |
| Matching execution | 0.21 µs | 0.39 µs |
| **Total event-to-execution** | **2.87 µs** | **3.95 µs** |

**Model quality:** 67.33% accuracy vs 51.72% majority baseline, F1 0.658, AUC 0.726.
FP32 and INT8 predictions agree on 100% of test events.

**Matching engine:** 2,514 orders processed, 679 partial fills, 1.11M units
matched. Fill rate was **85.0%**; unfilled units were retried on the next event.
Average execution slippage versus mid was **0.60 bps** (max 1.56 bps), and the
position cap/lot sizing prevented oversized orders.

**Simulated trading:** +2.31% vs buy-and-hold −3.50%, max drawdown −0.68%,
1,291 closed round trips. Illustrative, not investment advice.

**INT8 finding:** accuracy is unchanged. Median latency is similar or slightly
better in C++; tail latency varies between runs. For this tiny model, ONNX
Runtime call overhead dominates, so quantization is not a consistent latency
win. Model size grows slightly (618 → 670 B) because quantization adds nodes.

> Numbers vary by machine; run `bash scripts/run_all.sh` for your own.

---

## Architecture

```text
data/market.csv
      │
      ▼
┌──────────────────────────────┐
│ FeatureExtractor (C++)       │  spread, imbalance, returns,
│ incremental ring buffers     │  volatility, volume ratio, depth
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ ONNX Runtime (C++)           │  logistic model, FP32 or INT8,
│ reusable input buffer        │  probability output only
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ SignalEngine + risk          │  thresholds, spread filter,
│ target units, holding period │  lot size, position cap
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ ExecutionSimulator           │  validate order, insert simulated
│ calls Order_Book             │  top-of-book liquidity, submit order
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Matching engine              │  price-time priority, limit/market,
│ Order_Book + orders          │  cancel, modify, partial fills
└──────────────┬───────────────┘
               ▼
       fills, cash, P&L, latency, dashboard
```

### Matching engine

The matching engine is adapted from the standalone Matching Engine project:

- bid levels sorted highest-first; ask levels lowest-first
- FIFO queue inside each price level
- trades execute at the resting order's price
- limit and market orders
- partial fills
- O(1) cancellation using stored list iterators
- modify decreases in place, increases re-queue at the back
- original 23-case Catch2 suite is preserved

### Execution simulator

For each strategy order:

1. Insert synthetic top-of-book liquidity as a resting limit order.
2. Submit a market order through `Order_Book`.
3. Record fills at the passive price.
4. Cancel any remaining simulated liquidity.

Displayed size is scaled by `liquidity_fraction` (default 10×) to represent
multi-participant/hidden depth. A market order larger than available liquidity
partially fills; the remainder is cancelled by the matching engine. This is what
produces the partial-fill count in the report.

### Risk and order flow

- Long if `P(up) ≥ 0.60`, short if `P(up) ≤ 0.40`, otherwise flat.
- Reject signal when spread exceeds 6 bps.
- Minimum 20-event holding period.
- Lot size 500 units; maximum position 500 units.
- Execution clamps oversized deltas to the position limit.
- Commission is charged on filled notional.
- P&L marks to mid; fills happen at bid/ask, so spread costs are included.

### Data and model

`quantedge/data.py` generates a reproducible synthetic LOB stream with
predictable order-flow structure. Labels are the sign of the mid move over the
next 10 events. The 70/30 split is chronological; the test CSV includes 20
warm-up rows so C++ and Python evaluate the same out-of-sample events.

Features: `spread_bps`, `imbalance`, `ret_1_bps`, `ret_5_bps`, `ret_20_bps`,
`vol_20_bps`, `volume_ratio`, `depth_log`.

Model: StandardScaler + logistic regression, exported with `skl2onnx`, then
dynamically quantized for INT8. An MLP option is available with `--model mlp`.

---

## Low-latency choices

- Incremental, allocation-free feature extraction.
- Fixed-size ring buffers and running sums.
- Reusable ONNX input buffer, no per-event tensor allocation.
- Only the probability output is requested.
- Single-threaded ORT sessions to avoid scheduler jitter.
- Warm-up runs excluded from measured percentiles.
- Per-stage timing: feature, inference, signal, execution, total.
- CPU/RSS tracking via `getrusage` and `/proc/self/status`.
- Matching engine stores iterators for O(1) cancellation.
- Read-only BBO/depth snapshots and a debug-only invariant validator for the book.

The remaining bottleneck is ONNX Runtime call overhead (~3 µs). Matching adds
only ~0.2 µs. A native logistic kernel would remove most runtime overhead, but
the project intentionally uses ONNX Runtime to demonstrate production deployment.

---

## CLI

| Command | Purpose |
|---|---|
| `python3 -m quantedge generate` | Generate synthetic LOB CSV splits |
| `python3 -m quantedge train` | Train, export FP32/INT8 ONNX, evaluate |
| `python3 -m quantedge eval` | Evaluate an ONNX model on the test split |
| `python3 -m quantedge benchmark-python` | Measure Python ONNX latency |
| `python3 -m quantedge report` | Build HTML dashboard + summary |
| `python3 -m quantedge pipeline` | End-to-end after the binary is built |

Native binaries:

- `build/quantedge_replay` — features → inference → signal → matching → JSON
- `build/quantedge_features` — dump features for Python/C++ parity checks
- `build/quantedge_tests` — GoogleTest: features, signal, execution, ONNX
- `build/quantedge_matching_tests` — original matching-engine Catch2 suite

---

## Project layout

```text
quantedge/
├── quantedge/                 # Python training, evaluation, reporting
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── benchmark.py
│   ├── reporting.py
│   └── cli.py
├── cpp/
│   ├── include/quantedge/
│   │   ├── matching/          # Order_Book, Order, Trade, Price, ...
│   │   ├── features.hpp
│   │   ├── signal.hpp
│   │   ├── execution.hpp      # risk + matching-engine integration
│   │   └── onnx_model.hpp
│   ├── src/
│   └── tests/                 # GoogleTest + Catch2
├── dashboard/streamlit_app.py
├── scripts/
│   ├── setup_onnxruntime.sh
│   ├── build.sh
│   └── run_all.sh
├── .github/workflows/ci.yml   # GitHub Actions build + tests
├── CMakePresets.json          # release / debug / ASan presets
├── tests/                     # 14 Python tests
├── CMakeLists.txt
└── requirements.txt
```

Generated `data/`, `models/`, `results/`, `reports/`, `build/` and
`third_party/` are gitignored and recreated by `run_all.sh`.

---

## Tests

```bash
ctest --test-dir build --output-on-failure   # 43 tests
python3 -m pytest                            # 14 tests
```

The GitHub Actions workflow runs the same setup on every push: install ONNX
Runtime C++, generate a small dataset, train the model, build the C++ binary,
then run both test suites.


C++ coverage:

- 27 matching-engine cases (price-time priority, partial fills, cancel, modify, snapshots, invariants)
- feature warm-up and formulas
- signal thresholds, spread filter and minimum holding period
- execution fills at bid/ask, partial fills, risk clipping, P&L, commissions
- ONNX model load/inference
- BBO/depth snapshots and book-invariant validation
- fill rate, VWAP fill price and slippage tracking
- latency percentile calculations

Python coverage:

- deterministic data and label correctness
- feature parity between C++ and Python
- ONNX export, quantization and accuracy agreement
- native replay accuracy matching Python
- prediction/P&L artifact structure
- report generation

---

## Limitations / next steps

- Synthetic market data; real conclusions need recorded LOB/tick data.
- Simulated liquidity is top-of-book depth, not a full reconstruction of every
  market participant; queue position is not modelled across events.
- Execution uses market orders; the engine supports limit orders but the
  strategy layer currently does not rest them.
- No live exchange connection.
- Next steps: limit-order signals, order-book replay from individual messages,
  native inference kernel, and multi-symbol books.
