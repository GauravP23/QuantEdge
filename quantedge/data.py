"""Deterministic synthetic limit-order-book data generation.

The generator creates an event stream with autocorrelated order flow that has a
small, realistic predictive relationship with future mid-price moves. This lets
the pipeline demonstrate learning without hiding behind a trivial target.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MARKET_COLUMNS = [
    "timestamp_ns",
    "bid_price",
    "ask_price",
    "bid_size",
    "ask_size",
    "last_price",
    "volume",
    "label",
]
HORIZON = 10
WARMUP = 20
TICK_SIZE = 0.01


@dataclass(frozen=True)
class DataSummary:
    rows: int
    train_rows: int
    test_rows: int
    split_index: int
    horizon: int
    warmup: int
    hash: str
    path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "split_index": self.split_index,
            "horizon": self.horizon,
            "warmup": self.warmup,
            "hash": self.hash,
            "path": self.path,
        }


def generate_market_data(
    rows: int = 100_000,
    seed: int = 42,
    start_price: float = 100.0,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Generate a reproducible synthetic LOB event stream."""
    if rows < 1_000:
        raise ValueError("rows must be >= 1000")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    rng = np.random.default_rng(seed)

    # Persistent signed order flow: the core source of short-horizon signal.
    innovations = rng.standard_normal(rows)
    flow = np.empty(rows)
    flow[0] = 0.5 * innovations[0]
    for i in range(1, rows):
        flow[i] = 0.94 * flow[i - 1] + 0.45 * innovations[i]
    flow = np.tanh(flow / 1.35)

    vol_state = np.empty(rows)
    vol_state[0] = 0.0
    for i in range(1, rows):
        vol_state[i] = 0.98 * vol_state[i - 1] + 0.02 * rng.standard_normal()
    sigma = 0.00008 * np.exp(0.35 * vol_state)

    noise = rng.standard_normal(rows)
    mid_returns = np.empty(rows)
    mid_returns[0] = 0.0
    for i in range(1, rows):
        mid_returns[i] = 0.00003 * flow[i - 1] + sigma[i] * noise[i]

    mid = start_price * np.exp(np.cumsum(mid_returns))

    spread_ticks = 1.0 + (rng.random(rows) < 0.15) + (rng.random(rows) < 0.03)
    half_spread = spread_ticks * TICK_SIZE / 2.0
    bid_price = np.round(mid - half_spread, 4)
    ask_price = np.round(mid + half_spread, 4)
    # Rounding can collapse a one-tick spread on low-priced moves; enforce it.
    ask_price = np.maximum(ask_price, bid_price + TICK_SIZE)
    mid = (bid_price + ask_price) / 2.0

    base_size = np.exp(rng.normal(4.6, 0.35, rows))
    size_noise = rng.standard_normal(rows)
    bid_share = 1.0 / (1.0 + np.exp(-(1.35 * flow + 0.25 * size_noise)))
    bid_size = np.round(base_size * 2.0 * bid_share, 2)
    ask_size = np.round(base_size * 2.0 * (1.0 - bid_share), 2)
    bid_size = np.maximum(bid_size, 0.01)
    ask_size = np.maximum(ask_size, 0.01)

    activity = rng.lognormal(6.3, 0.5, rows)
    volume = np.maximum(np.round(activity * (0.8 + 0.6 * np.abs(flow))), 1)
    last_price = np.where(flow >= 0.0, ask_price, bid_price)

    increments = 50_000 + rng.exponential(250_000, rows).astype(np.int64)
    timestamps = 1_700_000_000_000_000_000 + np.cumsum(increments)
    labels = np.full(rows, -1, dtype=np.int64)
    labels[: rows - horizon] = (mid[horizon:] > mid[: rows - horizon]).astype(np.int64)

    frame = pd.DataFrame(
        {
            "timestamp_ns": timestamps,
            "bid_price": bid_price,
            "ask_price": ask_price,
            "bid_size": bid_size,
            "ask_size": ask_size,
            "last_price": last_price,
            "volume": volume.astype(np.int64),
            "label": labels,
        }
    )
    return validate_market_data(frame)


def validate_market_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(MARKET_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    out = frame.loc[:, MARKET_COLUMNS].copy()
    for col in ("bid_price", "ask_price", "bid_size", "ask_size", "last_price", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["timestamp_ns"] = pd.to_numeric(out["timestamp_ns"], errors="coerce").astype("int64")
    out["label"] = pd.to_numeric(out["label"], errors="coerce").fillna(-1).astype("int64")
    out = out.dropna().reset_index(drop=True)
    bad = (
        (out["bid_price"] <= 0)
        | (out["ask_price"] <= out["bid_price"])
        | (out["bid_size"] <= 0)
        | (out["ask_size"] <= 0)
        | (out["volume"] < 0)
    )
    if bad.any():
        raise ValueError(f"invalid rows at indices {np.flatnonzero(bad)[:5].tolist()}")
    if len(out) > 1 and not out["timestamp_ns"].is_monotonic_increasing:
        raise ValueError("timestamps must be increasing")
    return out


def data_hash(frame: pd.DataFrame) -> str:
    raw = frame.loc[:, MARKET_COLUMNS].to_csv(index=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_market_data(
    frame: pd.DataFrame,
    data_dir: str | Path = "data",
    train_fraction: float = 0.7,
    horizon: int = HORIZON,
    warmup: int = WARMUP,
) -> DataSummary:
    """Write full, train and test CSVs.

    The test CSV includes ``warmup`` rows from before the split so the C++
    feature extractor can warm up without seeing test labels. Evaluation starts
    at local row ``warmup``.
    """
    if not 0.3 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be in [0.3, 0.9]")
    frame = validate_market_data(frame)
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = int(len(frame) * train_fraction)
    if split - warmup < 0 or split >= len(frame):
        raise ValueError("dataset too small for the requested split")
    train = frame.iloc[:split].reset_index(drop=True)
    test = frame.iloc[split - warmup :].reset_index(drop=True)
    frame.to_csv(out_dir / "market.csv", index=False)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    summary = DataSummary(
        rows=len(frame),
        train_rows=len(train),
        test_rows=len(test),
        split_index=split,
        horizon=horizon,
        warmup=warmup,
        hash=data_hash(frame),
        path=str(out_dir),
    )
    (out_dir / "metadata.json").write_text(json.dumps(summary.to_dict(), indent=2))
    return summary


def load_market_data(path: str | Path) -> pd.DataFrame:
    return validate_market_data(pd.read_csv(path))
