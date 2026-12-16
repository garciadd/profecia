"""Read and validate dataset configuration without loading NetCDF arrays."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import tomllib
from profecia.configuration import load_paths_config, resolve_reference
from .io import ANNUAL_AGGREGATION_RULES, _parse_variable_request

DTYPE = "float32"
VALUE_TYPES = ("real", "anomaly", "trend")
RESERVED = {"pixel_id", "sample_id", "time", "year", "month", "latitude", "longitude",
            "landcover", "macroclimate", "landcover_name", "macroclimate_name",
            "valid_x", "valid_target", "eligible"}


def resolve_classes(values, classes, field):
    """Normalize registered class labels or codes to sorted exclusion codes."""
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list of labels or codes")
    labels = {str(label).casefold(): int(code) for code, label in classes.items()}
    if len(labels) != len(classes):
        raise ValueError(f"{field}: duplicate catalog labels")
    result = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{field}: booleans are not class codes")
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            code = int(value)
            if code not in classes:
                raise ValueError(f"{field}: unknown code {code}")
        elif isinstance(value, str) and value.casefold() in labels:
            code = labels[value.casefold()]
        else:
            raise ValueError(f"{field}: unknown class {value!r}; available: {classes}")
        if code not in result:
            result.append(code)
    return sorted(result)


@dataclass(frozen=True)
class DataConfig:
    config_path: Path
    paths_path: Path
    output_dir: Path
    processed_base_dir: Path
    raw_dir: Path
    variables: tuple[str, ...]
    target: str
    start_year: int
    end_year: int
    resolution: str
    value_type: str
    roi: dict
    variable_files: dict
    annual_rules: dict
    mask_files: dict
    exclude_binary: tuple[str, ...]
    excluded_classes: dict
    classes: dict
    data_toml: dict
    paths_toml: dict
    storage: dict

    @property
    def predictors(self):
        return tuple(v for v in self.variables if v != self.target)

    def selection(self):
        selected = dict(variables=list(self.variables), target=self.target,
                    years=[self.start_year, self.end_year], resolution=self.resolution,
                    value_type=self.value_type, roi=self.roi, dtype=DTYPE,
                    land_mask="always_include", exclude_binary=list(self.exclude_binary),
                    excluded_classes=self.excluded_classes, classes=self.classes,
                    annual_rules=self.annual_rules)
        # Distinguish scientifically different transformations; real datasets retain their identity.
        if self.value_type == "anomaly":
            selected["anomaly_reference"] = "selected_period_mean"
        elif self.value_type == "trend":
            selected["trend_definition"] = "change_from_period_start"
        return selected


def load_config(path="config/data.toml"):
    path = Path(path).expanduser().resolve()
    return _parse_config(tomllib.loads(path.read_text(encoding="utf-8")), path)


def _parse_config(raw, path):
    if set(raw) - {"data", "masks", "aggregation"}:
        raise ValueError("data.toml accepts data, masks and aggregation tables")
    data = raw.get("data", {})
    allowed = {"paths_config", "output_dir", "predictor_names", "target_name", "start_year",
               "end_year_inclusive", "temporal_resolution", "data_value_type", "roi"}
    if set(data) - allowed:
        raise ValueError(f"Unknown data fields: {sorted(set(data) - allowed)}; use profecia migrate-config for older configurations")
    paths_path = resolve_reference(data.get("paths_config", "paths.toml"), path.parent)
    catalog = load_paths_config(paths_path)
    roots = catalog["paths"]
    processed = Path(roots["processed_base_dir"])
    name = data.get("output_dir", "master_table")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("data.output_dir must be a simple experiment directory name")
    target = data.get("target_name", "LAI")
    predictors = data.get("predictor_names", [])
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target_name must be a non-empty variable identifier")
    if not isinstance(predictors, list) or not predictors or not all(isinstance(v, str) and v.strip() for v in predictors):
        raise ValueError("predictor_names must be a non-empty list of identifiers")
    target = target.strip().upper()
    predictors = tuple(v.strip().upper() for v in predictors)
    if target in predictors or len(set(predictors)) != len(predictors):
        raise ValueError("Predictor identifiers must be unique and separate from target_name")
    variables = (target, *predictors)
    if set(variables) & {k.upper() for k in RESERVED}:
        raise ValueError("Scientific variables use reserved table column names")
    start, end = data.get("start_year", 1982), data.get("end_year_inclusive", 2022)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in [start, end]) or not 1 <= start <= end <= 9999:
        raise ValueError("Study years must be increasing inclusive integers")
    resolution = data.get("temporal_resolution", "annual")
    value_type = data.get("data_value_type", "real")
    if resolution not in ["annual", "monthly"] or value_type not in VALUE_TYPES:
        raise ValueError(f"Resolution: annual/monthly; data values: {VALUE_TYPES}")
    roi = data.get("roi", dict(lat_min=-90., lat_max=90., lon_min=-180., lon_max=180.))
    if set(roi) != {"lat_min", "lat_max", "lon_min", "lon_max"}:
        raise ValueError("ROI requires lat_min, lat_max, lon_min and lon_max")
    if not (-90 <= roi["lat_min"] < roi["lat_max"] <= 90 and -180 <= roi["lon_min"] < roi["lon_max"] <= 180):
        raise ValueError("Invalid rectangular geographic bounds")
    files = {}
    for group, members in catalog.get("files", {}).items():
        if group == "masks":
            continue
        for key, filename in members.items():
            if key.upper() in files:
                raise ValueError(f"Duplicate catalog variable: {key}")
            files[key.upper()] = filename
    aggregation = raw.get("aggregation", {})
    if set(aggregation) - {"annual"}:
        raise ValueError("aggregation accepts the annual table")
    rules = {k.upper(): v for k, v in aggregation.get("annual", {}).items()}
    if any(rule not in ["mean", "sum"] for rule in rules.values()):
        raise ValueError("Annual aggregation rules must be mean or sum")
    chosen_rules = {}
    for variable in variables:
        base = _parse_variable_request(variable)["base_name"]
        if base not in files:
            raise ValueError(f"Variable missing from paths.toml: {base}")
        rule = rules.get(base, ANNUAL_AGGREGATION_RULES.get(base))
        if rule not in ["mean", "sum"]:
            raise ValueError(f"Define mean/sum in data.toml [aggregation.annual] for {base}")
        chosen_rules[variable] = rule
    mask_cfg = raw.get("masks", {})
    if set(mask_cfg) - {"exclude_binary", "exclude_climate", "exclude_landcover"}:
        raise ValueError("Mask selection accepts exclude_binary, exclude_climate and exclude_landcover")
    binary = mask_cfg.get("exclude_binary", [])
    if not isinstance(binary, list) or set(binary) - {"bs", "ebf"} or len(binary) != len(set(binary)):
        raise ValueError("exclude_binary accepts unique bs/ebf entries")
    mask_files = catalog.get("files", {}).get("masks", {})
    mask_files = {**mask_files.get("binary", {}), **mask_files.get("categorical", {})}
    for key in ["land_mask", "climate", "landcover", *binary]:
        if key not in mask_files:
            raise ValueError(f"Missing mask in paths.toml: {key}")
    classes, excluded = {}, {}
    for key in ["climate", "landcover"]:
        classes[key] = {int(k): str(v) for k, v in catalog.get("masks", {}).get(key, {}).get("classes", {}).items()}
        if not classes[key]:
            raise ValueError(f"Missing masks.{key}.classes labels")
        excluded[key] = resolve_classes(mask_cfg.get("exclude_" + key, []), classes[key], key)
    from profecia.storage.workspace import storage_options
    return DataConfig(config_path=path, paths_path=paths_path, output_dir=processed/name,
                      processed_base_dir=processed, raw_dir=Path(roots["data_dir"]),
                      variables=variables, target=target, start_year=start, end_year=end,
                      resolution=resolution, value_type=value_type, roi=roi, variable_files=files,
                      annual_rules=chosen_rules, mask_files=mask_files, exclude_binary=tuple(binary),
                      excluded_classes=excluded, classes=classes, data_toml=raw, paths_toml=catalog,
                      storage=storage_options(roots))


def describe_config(config):
    import pandas as pd
    return pd.DataFrame([dict(variable=v, target=v == config.target,
                              source=str(config.raw_dir / config.variable_files[_parse_variable_request(v)["base_name"]]),
                              annual_rule=config.annual_rules[v], value_type=config.value_type)
                         for v in config.variables])


def write_data_config(document, path, *, overwrite=False):
    """Validate and write a data.toml dictionary without reading NetCDF files.

    Relative paths_config resolves from the destination TOML directory.
    Existing files require explicit overwrite=True.
    """
    from collections.abc import Mapping
    import os
    import tempfile

    if not isinstance(document, Mapping):
        raise TypeError("document must contain data and masks tables")
    destination = Path(path).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Configuration exists: {destination}. Use overwrite=True explicitly.")

    from profecia.configuration import dump_toml
    content = dump_toml(document)
    _parse_config(tomllib.loads(content), destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=".data-", suffix=".toml", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)  # Atomic, never replaces an existing file.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
