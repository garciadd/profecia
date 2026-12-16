"""Validate dataset, partition, model and search configuration."""
from pathlib import Path
import json
import tomllib

from profecia.configuration import resolve_reference as _absolute, load_paths_config

MODES = ("random_observation", "s-gap", "coordinates", "continents", "t-gap", "t-forward")
MODELS = ("RF", "HGB", "MLP", "CNN1D", "CNN2D", "LSTM", "CONVLSTM")
NEURAL = MODELS[2:]


def positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name}: integer >= {minimum}")
    return value


def load_train_config(path="config/train.toml", *, model_name=None, stage=None):
    """Read TOML; optionally select another model with its own manual parameters.

    The override is in memory only. It never rewrites the TOML or reuses the
    currently selected model's parameters for another model.
    """
    path = Path(path).expanduser().resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(raw) - {"dataset", "split", "model", "validation", "cv", "output", "training", "display"}:
        raise ValueError("Allowed sections: dataset, split, model, validation, cv, output, training, display")
    dataset = raw.get("dataset", {})
    catalog_path = _absolute(dataset.get("paths_config", "paths.toml"), path.parent)
    catalog = load_paths_config(catalog_path)
    roots = catalog["paths"]
    master = _absolute(dataset.get("master_dir", "master_annual_real"), Path(roots["processed_base_dir"]))
    stage_key = "training" if stage == "training" else "cv"
    stage_opts = raw.get(stage_key, {})
    split_name = stage_opts.get("split_name", raw.get("split", {}).get("name", raw.get("output", {}).get("name", "experiment_v1"))) if stage in ["cv", "training"] else raw.get("split", {}).get("name", raw.get("output", {}).get("name", "experiment_v1"))
    split_path = master / "splits" / split_name
    support = dict(complete_pixels=dataset.get("complete_pixels", True))
    if stage in ["cv", "training"]:
        if not (split_path/"metadata.json").is_file():
            raise FileNotFoundError(f"Create/review partitions in notebook 02 first: {split_path}")
        saved = json.loads((split_path/"metadata.json").read_text())
        split = normalize_split(saved["definition"]["split"])
        support = saved["definition"]["support"]
    else:
        split = normalize_split(raw.get("split", {}))
    model = dict(raw.get("model", {}))
    if stage in ["cv","training"] and (not isinstance(stage_opts.get("models",[model.get("name","RF")]),list) or not stage_opts.get("models",[model.get("name","RF")])):
        raise ValueError(f"{stage_key}.models must be a non-empty list")
    selected = (stage_opts.get("models", [model.get("name", "RF")])[0] if stage in ["cv", "training"] else model.get("name", "RF")) if model_name is None else model_name
    if not isinstance(selected, str):
        raise ValueError("Select one model name; use MODELS_TO_RUN in notebook 03 for a batch")
    model["name"] = selected.upper()
    if model["name"] not in MODELS:
        raise ValueError(f"model.name: {MODELS}")
    model.setdefault("scaler", "auto")
    if model["scaler"] not in ["auto", "none", "standard", "robust"]:
        raise ValueError("scaler: auto | none | standard | robust")
    model.setdefault("seed", 2026)
    model.setdefault("params", {})
    named_params = model["params"] and set(model["params"]) <= set(MODELS) and all(isinstance(v, dict) for v in model["params"].values())
    if model_name is not None and model["params"] and not named_params and model["name"] != str(raw.get("model", {}).get("name", "RF")).upper():
        raise ValueError("Batch model overrides require [model.params.MODEL] tables; flat parameters belong only to the TOML-selected model")
    if model["params"] and set(model["params"]) <= set(MODELS) and all(isinstance(v, dict) for v in model["params"].values()):
        model["params"] = model["params"].get(model["name"], {})
    validation = dict(raw.get("validation", {}))
    validation.setdefault("fraction", .1)
    # Accept old configuration files, but the final model always uses full TRAIN.
    validation.pop("refit_full_train", None)
    legacy_block = validation.pop("block_size_pixels", 10)
    validation.setdefault("spatial", {}).setdefault("block_side_pixels", legacy_block)
    if not 0 <= validation["fraction"] < 1:
        raise ValueError("validation.fraction must be a fraction in [0,1)")
    positive_int(validation["spatial"]["block_side_pixels"], "validation.spatial.block_side_pixels")
    cv = dict(raw.get("cv", {}))
    cv.setdefault("enabled", False)
    cv.setdefault("n_splits", 3)
    cv.setdefault("n_iter", 20)
    cv.setdefault("scoring", "mae")
    cv.setdefault("n_jobs", 1)
    cv.setdefault("verbose", 1)
    cv.setdefault("train_fraction", 1.)
    cv.setdefault("gap_fraction", .1)
    cv.setdefault("search_space", {})
    for key in ["n_iter", "n_jobs"]:
        positive_int(cv[key], "cv." + key)
    positive_int(cv["n_splits"], "n_splits", 2)
    if not 0 < cv["train_fraction"] <= 1 or not 0 < cv["gap_fraction"] < 1:
        raise ValueError("cv.train_fraction must lie in (0,1]; cv.gap_fraction in (0,1)")
    if cv["scoring"] not in ["mae", "rmse", "mse", "r2"]:
        raise ValueError("scoring: mae | rmse | mse | r2")
    if stage not in ["split", "training"] and cv["enabled"] and not cv["search_space"].get(model["name"], {}):
        raise ValueError("Missing search space for the selected model")
    name = split_name if stage is not None or raw.get("split", {}).get("name") else raw.get("output", {}).get("name", "experiment_v1")
    if not isinstance(name, str) or not name or Path(name).name != name or name in [".", ".."]:
        raise ValueError("output.name must be a simple folder name")
    from profecia.storage.workspace import storage_options
    training = dict(raw.get("training", {}))
    training.setdefault("parameter_source", "manual")
    if training["parameter_source"] not in ["manual", "cv"]:
        raise ValueError("training.parameter_source: manual | cv")
    training["cv_selections"] = {key: str(_absolute(value,path.parent)) for key,value in training.get("cv_selections",{}).items()}
    result = dict(config_path=str(path), master_dir=str(master), dataset=support, split=split,
                model=model, validation=validation, cv=cv, output_name=name,
                storage=storage_options(roots), display=raw.get("display", {"save_figures":False}))
    if "training" in raw: result["training"] = training
    if stage is not None:
        models = stage_opts.get("models",[model["name"]])
        if not isinstance(models,list) or not models or any(m not in MODELS for m in models):
            raise ValueError(f"{stage_key}.models must contain model names from {MODELS}")
        result["stage"] = stage
        result["stage_models"] = list(dict.fromkeys(models))
        cases = stage_opts.get("cases", []) if stage in ["cv","training"] else []
        result["stage_cases"] = cases
        result["split_directory"] = str(split_path)
    return result


def digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sizes(value, field):
    """Return sorted unique positive sizes; an integer and a singleton list agree."""
    values = value if isinstance(value, list) else [value]
    if not values:
        raise ValueError(f"{field}: provide an integer or a non-empty list")
    return sorted(set(positive_int(v, field) for v in values))


def normalize_split(value):
    """Normalize active options, including names used by existing TOML files."""
    import copy
    split = copy.deepcopy(value)
    mode = split.get("mode", "s-gap")
    mode = "s-gap" if mode == "spatial_gap" else mode
    if mode not in MODES:
        raise ValueError(f"split.mode: {MODES}")
    aliases = {"s-gap": "spatial_gap", "t-gap": "t_gap", "t-forward": "t_forward"}
    canonical, old = split.get(mode), split.get(aliases.get(mode, mode))
    if canonical is not None and old is not None and canonical != old:
        raise ValueError(f"Conflicting split tables for {mode}")
    opts = dict(canonical if canonical is not None else old or {})
    seed = positive_int(split.get("seed", 2026), "split.seed", 0)
    spatial = mode in ["s-gap", "coordinates", "continents"]
    buffer = opts.get("buffer_pixels", split.get("buffer_pixels", 2 if spatial else 0))
    positive_int(buffer, "buffer_pixels", 0)
    if not spatial and buffer:
        raise ValueError("This mode does not use a spatial buffer")
    if spatial:
        opts["buffer_pixels"] = buffer
    if mode == "s-gap":
        positive_int(opts.get("n_gaps"), "n_gaps")
        values = sizes(opts.get("pixels_per_gap"), "pixels_per_gap")
        opts["pixels_per_gap"] = values if len(values) > 1 else values[0]
    elif mode == "t-gap":
        positive_int(opts.get("start_year"), "start_year")
        values = sizes(opts.get("years"), "years")
        opts["years"] = values if len(values) > 1 else values[0]
    elif mode == "t-forward":
        positive_int(opts.get("train_end_year"), "train_end_year")
        values = sizes(opts.get("test_years"), "test_years")
        opts["test_years"] = values if len(values) > 1 else values[0]
    elif mode == "random_observation":
        if not 0 < opts.get("test_fraction", .2) < 1:
            raise ValueError("test_fraction must be between 0 and 1")
    elif mode == "coordinates":
        b = opts.get("bounds", [])
        if len(b) != 4 or not (-180 <= b[0] <= 180 and -180 <= b[1] <= 180 and -90 <= b[2] < b[3] <= 90):
            raise ValueError("bounds=[west,east,south,north]; antimeridian supported")
    return dict(mode=mode, seed=seed, **{mode: opts})


def split_buffer(split):
    split = normalize_split(split)
    return split[split["mode"]].get("buffer_pixels", 0)


def stage_configs(path, stage):
    """Explicit stage selection; notebook code contains no experiment choices."""
    base = load_train_config(path, stage=stage)
    return {name:load_train_config(path,model_name=name,stage=stage) for name in base['stage_models']}


def selected_cases(config, root):
    from profecia.splitting.dataset import training_cases, training_case
    requested=config.get('stage_cases')
    if not requested:return training_cases(root)
    if not isinstance(requested,list):raise ValueError('cases must be a list; [] means all')
    return list(dict.fromkeys(training_case(root,case) for case in requested))
