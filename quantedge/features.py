"""Market microstructure feature engineering.

The formulas here are mirrored exactly by ``cpp/src/features.cpp``. Features use
only trailing information; the label is the sign of the mid-price move over the
next ``horizon`` events.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "spread_bps",
    "imbalance",
    "ret_1_bps",
    "ret_5_bps",
    "ret_20_bps",
    "vol_20_bps",
    "volume_ratio",
    "depth_log",
]
WARMUP = 20
HORIZON = 10


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    if len(values) < window:
        return out
    cumulative = np.cumsum(values)
    out[window - 1 :] = (
        cumulative[window - 1 :] - np.concatenate(([0.0], cumulative[:-window]))
    ) / window
    return out


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    mean = _rolling_mean(values, window)
    mean_sq = _rolling_mean(values * values, window)
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(variance)


def compute_features(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(features, valid_mask)`` where features is float32 [n, 8]."""
    bid = frame["bid_price"].to_numpy(dtype=np.float64)
    ask = frame["ask_price"].to_numpy(dtype=np.float64)
    bid_size = frame["bid_size"].to_numpy(dtype=np.float64)
    ask_size = frame["ask_size"].to_numpy(dtype=np.float64)
    volume = frame["volume"].to_numpy(dtype=np.float64)
    mid = (bid + ask) / 2.0
    n = len(frame)

    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return out, np.zeros(0, dtype=bool)

    spread_bps = (ask - bid) / np.maximum(mid, 1e-12) * 10_000.0
    imbalance = (bid_size - ask_size) / np.maximum(bid_size + ask_size, 1e-12)

    ret1_bps = np.zeros(n)
    ret1_bps[1:] = (mid[1:] / mid[:-1] - 1.0) * 10_000.0
    ret5_bps = np.zeros(n)
    ret5_bps[5:] = (mid[5:] / mid[:-5] - 1.0) * 10_000.0
    ret20_bps = np.zeros(n)
    ret20_bps[20:] = (mid[20:] / mid[:-20] - 1.0) * 10_000.0

    vol20 = _rolling_std(ret1_bps, 20)
    volume_mean = _rolling_mean(volume, 20)
    volume_ratio = np.log1p(volume / np.maximum(volume_mean, 1e-12))
    depth_log = np.log1p(bid_size + ask_size)

    out[:, 0] = spread_bps
    out[:, 1] = imbalance
    out[:, 2] = ret1_bps
    out[:, 3] = ret5_bps
    out[:, 4] = ret20_bps
    out[:, 5] = vol20
    out[:, 6] = volume_ratio
    out[:, 7] = depth_log

    valid = np.isfinite(out).all(axis=1)
    valid[:WARMUP] = False
    return out, valid


def build_dataset(
    frame: pd.DataFrame,
    horizon: int = HORIZON,
    warmup: int = WARMUP,
) -> dict[str, Any]:
    """Build feature matrix, labels and validity mask for training/evaluation."""
    features, valid = compute_features(frame)
    labels = frame["label"].to_numpy(dtype=np.int64)
    labelled = labels >= 0
    valid = valid & labelled
    valid[:warmup] = False
    return {
        "features": features,
        "labels": labels,
        "valid": valid,
        "mid": (frame["bid_price"].to_numpy() + frame["ask_price"].to_numpy()) / 2.0,
        "feature_names": list(FEATURE_NAMES),
        "horizon": horizon,
        "warmup": warmup,
    }
