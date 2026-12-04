from pathlib import Path

import pytest

from quantedge.data import generate_market_data, save_market_data
from quantedge.model import train_model


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("quantedge")


@pytest.fixture(scope="session")
def data_dir(workspace):
    frame = generate_market_data(rows=20_000, seed=7)
    save_market_data(frame, workspace / "data")
    return workspace / "data"


@pytest.fixture(scope="session")
def trained(workspace, data_dir):
    metadata = train_model(
        data_dir / "market.csv",
        out_dir=workspace / "models",
        results_dir=workspace / "results",
        C=0.03,
        seed=7,
    )
    return {"workspace": workspace, "data_dir": data_dir, "metadata": metadata}


@pytest.fixture(scope="session")
def constants_frame():
    import pandas as pd

    rows = 60
    return pd.DataFrame(
        {
            "timestamp_ns": range(rows),
            "bid_price": [99.995] * rows,
            "ask_price": [100.005] * rows,
            "bid_size": [50.0] * rows,
            "ask_size": [50.0] * rows,
            "last_price": [100.0] * rows,
            "volume": [100] * rows,
            "label": [0] * rows,
        }
    )
