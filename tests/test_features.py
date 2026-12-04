import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantedge.data import load_market_data
from quantedge.features import FEATURE_NAMES, compute_features

ROOT = Path(__file__).resolve().parent.parent


def test_warmup_and_constant_features(constants_frame):
    features, valid = compute_features(constants_frame)
    assert not valid[:20].any()
    assert valid[20:].all()
    row = features[20]
    assert row[0] == pytest.approx(1.0, abs=1e-5)      # spread bps
    assert row[1] == pytest.approx(0.0, abs=1e-6)      # imbalance
    assert row[2] == pytest.approx(0.0, abs=1e-5)      # ret 1
    assert row[5] == pytest.approx(0.0, abs=1e-5)      # volatility
    assert row[6] == pytest.approx(np.log(2.0), abs=1e-5)
    assert row[7] == pytest.approx(np.log1p(100.0), abs=1e-5)


def test_features_have_no_lookahead():
    from quantedge.data import generate_market_data

    frame = generate_market_data(rows=1_000, seed=5)
    base, base_valid = compute_features(frame)
    perturbed = frame.copy()
    cutoff = 600
    for column in ("bid_price", "ask_price", "bid_size", "ask_size", "volume"):
        perturbed[column] = perturbed[column].astype(float)
        perturbed.loc[cutoff:, column] *= 1.5
    altered, altered_valid = compute_features(perturbed)
    np.testing.assert_array_equal(base_valid[:cutoff], altered_valid[:cutoff])
    np.testing.assert_allclose(base[:cutoff], altered[:cutoff], rtol=0, atol=0)


def test_cpp_python_feature_parity(data_dir, tmp_path):
    binary = ROOT / "build" / "quantedge_features"
    if not binary.exists():
        pytest.skip("native feature binary not built")
    source = data_dir / "test.csv"
    output = tmp_path / "cpp_features.csv"
    subprocess.run(
        [str(binary), "--data", str(source), "--out", str(output), "--limit", "400"],
        check=True,
    )
    cpp = pd.read_csv(output)
    raw = load_market_data(source).iloc[:400].reset_index(drop=True)
    python, valid = compute_features(raw)
    python = python[valid]
    assert len(cpp) == len(python)
    np.testing.assert_allclose(
        cpp[FEATURE_NAMES].to_numpy(dtype=np.float64),
        python.astype(np.float64),
        rtol=2e-4,
        atol=2e-4,
    )
