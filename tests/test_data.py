import numpy as np
import pandas as pd

from quantedge.data import (
    generate_market_data,
    load_market_data,
    validate_market_data,
)


def test_generation_is_deterministic():
    a = generate_market_data(rows=3_000, seed=42)
    b = generate_market_data(rows=3_000, seed=42)
    c = generate_market_data(rows=3_000, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert not a["bid_price"].equals(c["bid_price"])


def test_order_book_and_label_invariants():
    frame = generate_market_data(rows=5_000, seed=11)
    assert (frame["ask_price"] > frame["bid_price"]).all()
    assert (frame["bid_size"] > 0).all() and (frame["ask_size"] > 0).all()
    assert (frame["volume"] > 0).all()
    assert frame["label"].isin([-1, 0, 1]).all()
    assert (frame["label"].iloc[-10:] == -1).all()
    mid = (frame["bid_price"] + frame["ask_price"]) / 2
    for i in (25, 100, 500, len(frame) - 15):
        expected = int(mid.iloc[i + 10] > mid.iloc[i])
        assert frame["label"].iloc[i] == expected


def test_split_keeps_warmup_rows(data_dir):
    market = load_market_data(data_dir / "market.csv")
    train = load_market_data(data_dir / "train.csv")
    test = load_market_data(data_dir / "test.csv")
    assert len(train) == int(len(market) * 0.7)
    assert len(test) == len(market) - len(train) + 20
    # Local row 20 in the test CSV is the first true out-of-sample row.
    assert test["timestamp_ns"].iloc[20] == market["timestamp_ns"].iloc[len(train)]
    assert test["timestamp_ns"].iloc[:20].tolist() == market["timestamp_ns"].iloc[len(train) - 20 : len(train)].tolist()


def test_validation_rejects_crossed_book():
    frame = generate_market_data(rows=2_000, seed=3)
    frame.loc[10, "ask_price"] = frame.loc[10, "bid_price"] - 1.0
    try:
        validate_market_data(frame)
    except ValueError:
        pass
    else:
        raise AssertionError("crossed book should be rejected")
