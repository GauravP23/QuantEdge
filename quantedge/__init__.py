"""QuantEdge — low-latency AI trading engine with ONNX inference and matching-engine execution."""

__version__ = "1.0.0"

from .data import generate_market_data, load_market_data, save_market_data
from .features import FEATURE_NAMES, build_dataset, compute_features
from .model import evaluate_onnx, onnx_predictions, train_model

__all__ = [
    "__version__",
    "generate_market_data",
    "load_market_data",
    "save_market_data",
    "FEATURE_NAMES",
    "compute_features",
    "build_dataset",
    "train_model",
    "evaluate_onnx",
    "onnx_predictions",
]
