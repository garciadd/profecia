"""Model-family registry with parameter validation before search."""
import copy
from profecia.training.config import MODELS, NEURAL, positive_int

COMMON = {"epochs", "batch_size", "learning_rate", "weight_decay", "patience", "device", "threads", "monitor_rows", "monitor", "scheduler", "lr_schedule"}
ARCH = {"MLP": {"hidden_layer_sizes", "activation", "dropout"},
        "CNN1D": {"hidden_size", "dropout"},
        "CNN2D": {"hidden_size", "dropout", "num_layers", "kernel_size"},
        "LSTM": {"hidden_size", "num_layers", "dropout"},
        "CONVLSTM": {"hidden_size", "dropout", "num_layers"}}


def decode(value):
    if isinstance(value, str) and value == "None":
        return None
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [decode(v) for v in value]
    return value


def options(model, params):
    p = decode(copy.deepcopy(params))
    if model not in MODELS:
        raise ValueError("Modelo desconocido")
    if model not in NEURAL:
        from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
        allowed = (RandomForestRegressor if model == "RF" else HistGradientBoostingRegressor)().get_params()
        unknown = set(p) - set(allowed)
        if unknown:
            raise ValueError(f"Parameters {model} unknown: {unknown}")
        if "random_state" in p:
            raise ValueError("Set the random seed in model.seed")
        positive_int(p.get("n_estimators", 200) if model == "RF" else p.get("max_iter", 200),
                     "n_estimators" if model == "RF" else "max_iter")
        if p.get("early_stopping", False):
            raise ValueError("HGB requires explicit validation/CV for early stopping")
        return p
    temporal = {"sequence_length"} if model in ["CNN1D", "LSTM", "CONVLSTM"] else set()
    spatial = {"patch_size"} if model in ["CNN2D", "CONVLSTM"] else set()
    if set(p) - (COMMON | ARCH[model] | temporal | spatial):
        raise ValueError(f"Unknown parameters for {model}: {set(p) - (COMMON | ARCH[model] | temporal | spatial)}")
    defaults = {"MLP": dict(hidden_layer_sizes=[64, 32], activation="relu", dropout=0.),
                "CNN1D": dict(hidden_size=32, dropout=0.),
                "CNN2D": dict(hidden_size=32, num_layers=2, kernel_size=3, dropout=0.),
                "LSTM": dict(hidden_size=32, num_layers=1, dropout=0.),
                "CONVLSTM": dict(hidden_size=32, dropout=0.)}
    p = {**defaults[model], **p}
    for name, default in [("epochs", 80), ("batch_size", 256), ("patience", 12), ("threads", 4), ("monitor_rows", 2048)]:
        p.setdefault(name, default)
        positive_int(p[name], name)
    for key in temporal | spatial:
        p.setdefault(key, 3)
        positive_int(p[key], key)
    if "patch_size" in p and p["patch_size"] % 2 != 1:
        raise ValueError("patch_size must be odd")
    p.setdefault("learning_rate", .001)
    p.setdefault("weight_decay", 0.)
    p.setdefault("device", "auto")
    if p["learning_rate"] <= 0 or p["weight_decay"] < 0:
        raise ValueError("learning_rate positive; weight_decay nonnegative")
    if p["device"] not in ["auto", "cpu", "cuda"]:
        raise ValueError("device: auto/cpu/cuda")
    if model == "CONVLSTM" and "num_layers" in p:
        positive_int(p["num_layers"], "num_layers")
    from profecia.training.scheduling import validate_policy
    validate_policy(p)
    return p


def build(model, n_features, params, seed):
    if model == "RF":
        from .rf import build_rf
        return build_rf(**{**params, "random_state": seed})
    if model == "HGB":
        from .hgb import build_hgb
        return build_hgb(**{**params, "random_state": seed, "early_stopping": False})
    import torch
    torch.manual_seed(seed)
    from . import mlp, cnn1d, cnn2d, lstm, convlstm
    factories = {"MLP": mlp.build_mlp, "CNN1D": cnn1d.build_cnn1d, "CNN2D": cnn2d.build_cnn2d,
                 "LSTM": lstm.build_lstm, "CONVLSTM": convlstm.build_convlstm}
    return factories[model](n_features, params)
