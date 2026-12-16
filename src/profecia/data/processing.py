"""Read, subset and aggregate one scientific variable at a time."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

from . import io, preprocess


def read_variable(config, variable):
    da, meta = io.load_netcdf(config.raw_dir, variable, config.variable_files,
                              roi=config.roi, start_year=config.start_year,
                              end_year_inclusive=config.end_year, dtype="float32")
    if not da.sizes.get("time"):
        raise ValueError(f"No timestamps for {variable}")
    dates = pd.DatetimeIndex(da.time.values)
    # Annual aggregation requires distinct calendar months.
    if dates.duplicated().any() or dates.to_period("M").duplicated().any():
        raise ValueError(f"Duplicate timestamps or calendar months in {variable}")
    native = io._infer_temporal_resolution(da)
    expected_years = set(range(config.start_year, config.end_year + 1))
    if set(dates.year) != expected_years:
        raise ValueError(f"{variable}: missing complete years in the requested period")
    meta["native_temporal_resolution"] = native
    return da, meta


def process_variable(config, variable, reference, keep, destination, loaded=None):
    """Return preparation metadata and temporary array products."""
    raw, load_meta = loaded if loaded is not None else read_variable(config, variable)
    for coord in ["latitude", "longitude"]:
        if not np.array_equal(raw[coord].values, reference[coord].values):
            raise ValueError(f"{variable}: {coord} differs from the target grid; align inputs before processing")
    if "class" in raw.dims and variable == config.target:
        raise ValueError("Target requires a single series per pixel")
    lag = io._parse_variable_request(variable)["lag_steps"]
    native = load_meta["native_temporal_resolution"]
    before = config.resolution == "annual" and native == "monthly"
    da = io._apply_lagged_shift(raw, lag, "monthly") if before else raw
    da = io.aggregate_time(da, variable, config.resolution, config.annual_rules[variable])
    if lag and not before:
        da = io._apply_lagged_shift(da, lag, config.resolution)
    # Canonical year/month timestamp preserves values and temporal order.
    dates = pd.DatetimeIndex(da.time.values)
    canonical = pd.to_datetime([f"{v.year}-{v.month if config.resolution == 'monthly' else 1:02d}-01" for v in dates])
    expected = pd.date_range(f"{config.start_year}-01-01", f"{config.end_year}-12-01" if config.resolution == "monthly" else f"{config.end_year}-01-01",
                             freq="MS" if config.resolution == "monthly" else "YS")
    if not np.array_equal(canonical.values, expected.values):
        raise ValueError(f"Eje temporal incompleto/no regular en {variable}")
    da = da.assign_coords(time=canonical)
    outputs = {}
    pieces = [(variable, da)] if "class" not in da.dims else [
        (f"{variable}_CLASS_{str(value)}", da.isel({"class": i}, drop=True))
        for i, value in enumerate(da["class"].values)]
    for name, part in pieces:
        masked = io.apply_filter_mask(part, keep)
        result = preprocess.apply_preprocessing(masked, config.resolution, config.value_type)
        values = result.data.values.astype("float32")
        products = io.save_preprocess_products(destination, name, result.products)
        arrays = Path(destination) / "_work"
        arrays.mkdir(exist_ok=True)
        # Physical output filename independent of NetCDF class codes and names.
        import hashlib
        file = arrays / (hashlib.sha256(name.encode()).hexdigest() + ".npy")
        np.save(file, values, allow_pickle=False)
        outputs[name] = dict(array_path=str(file), load=load_meta,
                             processing={**result.metadata, "preprocess_products": products,
                               "annual_rule": da.attrs.get("annual_aggregation_rule"),
                               "temporal_conversion": da.attrs.get("temporal_conversion"),
                               "lag_steps": lag,
                               "lag_apply_stage": "pre_aggregation" if before and lag else "post_aggregation" if lag else None,
                               "reference_years": [config.start_year, config.end_year]},
                             grid=io._grid_metadata(part), temporal_grid=io._temporal_metadata(part, config.resolution),
                             dtype="float32", shape=list(values.shape), units=str(part.attrs.get("units", "")),
                             time=[str(v) for v in expected])
    return outputs
