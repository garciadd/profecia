from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import theilslopes
import xarray as xr


@dataclass
class PreprocessResult:
    data: xr.DataArray
    products: dict[str, xr.DataArray | dict[str, xr.DataArray]]
    metadata: dict[str, Any]


def normalize_data_value_type(data_value_type: str) -> str:
    value = str(data_value_type).lower().strip()
    if value not in {"real", "anomaly", "trend"}:
        raise ValueError(
            "data_value_type must be 'real', 'anomaly' or 'trend'."
        )
    return value


def validate_preprocess_options(
    data_value_type: str = "real",
    detrend_theil_sen: bool = False,
) -> dict[str, Any]:
    """Validate transformation options.

    Historical detrend arguments remain readable; new calls select a value type.
    """
    if detrend_theil_sen:
        raise ValueError(
            "Select the trend value type. "
            "Use data_value_type='trend'."
        )
    return {"data_value_type": normalize_data_value_type(data_value_type)}


def calculate_period_mean(da: xr.DataArray) -> xr.DataArray:
    """Mean of each spatial series over its selected dates, ignoring missing values."""
    mean = da.mean(dim="time", skipna=True).rename("mean")
    mean.attrs = {**dict(da.attrs), "preprocess_product": "mean",
                  "anomaly_reference": "selected_period_mean"}
    return mean


def calculate_anomaly(da: xr.DataArray, mean: xr.DataArray,
                      temporal_resolution: str) -> xr.DataArray:
    """Subtract the selected-period mean at each pixel at either time resolution."""
    if temporal_resolution not in {"monthly", "annual"}:
        raise ValueError("temporal_resolution must be monthly or annual")
    anomaly = (da - mean).rename("anomaly")
    anomaly.attrs = {**dict(da.attrs), "data_value_type": "anomaly",
                     "preprocess_product": "anomaly", "anomaly_reference": "selected_period_mean"}
    return anomaly


def time_in_years_from_base(da: xr.DataArray) -> xr.DataArray:
    """
    Elapsed years from the first selected timestamp.

    Annual January timestamps increment by whole years. Monthly timestamps
    include elapsed-year fractions using the appropriate leap-year length.
    """
    time = pd.DatetimeIndex(pd.to_datetime(da["time"].values))

    if len(time) == 0:
        raise ValueError("The time series is empty.")

    base_year = int(time.year[0])

    years = (
        np.asarray(time.year, dtype=np.float64)
        - base_year
    )

    days_per_year = np.where(
        np.asarray(time.is_leap_year),
        366.0,
        365.0,
    )

    years += (
        np.asarray(time.dayofyear, dtype=np.float64) - 1.0
    ) / days_per_year

    years -= years[0]
    out = xr.DataArray(
        years,
        coords={"time": da["time"]},
        dims=("time",),
        name="trend_time_years_since_base",
    )

    out.attrs = {
        "preprocess_product": "trend_time_years_since_base",
        "time_unit": "years_since_base",
        "reference_year": base_year,
        "reference_time": time[0].isoformat(),
    }

    return out


def _theil_sen_slope_1d(y: np.ndarray, x: np.ndarray) -> np.float64:
    valid = np.isfinite(y) & np.isfinite(x)
    if int(valid.sum()) < 2:
        return np.float64(np.nan)
    return np.float64(theilslopes(np.asarray(y[valid], float), np.asarray(x[valid], float)).slope)


def calculate_theil_sen_trend_components(da: xr.DataArray) -> dict[str, xr.DataArray]:
    """Fit the robust slope using elapsed years from the selected period start."""
    time_years = time_in_years_from_base(da)
    slope = xr.apply_ufunc(_theil_sen_slope_1d, da, time_years,
        input_core_dims=[["time"], ["time"]], output_core_dims=[[]], vectorize=True,
        dask="parallelized", output_dtypes=[np.float64])
    units = str(da.attrs.get("units", ""))
    slope = slope.rename("trend_slope")
    slope.attrs = dict(units=f"{units}/year" if units else "per year",
        preprocess_product="trend_slope", trend_method="theil_sen",
        trend_reference_year=int(time_years.attrs["reference_year"]))
    return {"slope": slope, "time_years_since_base": time_years}


def reconstruct_trend(components: dict[str, xr.DataArray], dims: tuple[str, ...]) -> xr.DataArray:
    """Express fitted change from zero at the selected period start."""
    trend = (components["slope"] * components["time_years_since_base"]).transpose(*dims).rename("trend")
    slope_units = components["slope"].attrs.get("units", "")
    trend.attrs = dict(units=slope_units.removesuffix("/year") if slope_units != "per year" else "",
        data_value_type="trend", preprocess_product="trend", trend_method="theil_sen",
        trend_definition="change_from_period_start", trend_storage="slope_and_time",
        trend_reference_year=int(components["time_years_since_base"].attrs["reference_year"]),
        trend_reference_time=components["time_years_since_base"].attrs["reference_time"])
    return trend


def apply_preprocessing(
    da: xr.DataArray,
    temporal_resolution: str,
    data_value_type: str = "real",
    detrend_theil_sen: bool = False,
) -> PreprocessResult:
    options = validate_preprocess_options(
        data_value_type=data_value_type,
        detrend_theil_sen=detrend_theil_sen,
    )
    value_type = options["data_value_type"]
    products: dict[str, xr.DataArray | dict[str, xr.DataArray]] = {}

    if value_type == "real":
        out = da.copy()
        steps: list[str] = []
        anomaly_reference = None
        trend_method = None

    elif value_type == "anomaly":
        mean = calculate_period_mean(da)
        out = calculate_anomaly(da, mean, temporal_resolution)
        products["mean"] = mean
        steps = ["period_mean", "anomaly"]
        anomaly_reference = out.attrs["anomaly_reference"]
        trend_method = None

    else:
        components = calculate_theil_sen_trend_components(da)
        out = reconstruct_trend(components, tuple(da.dims))
        products["trend"] = components
        steps = ["theil_sen_trend"]
        anomaly_reference = None
        trend_method = "theil_sen"

    out = out.astype(da.dtype)
    out.attrs = {
        **dict(out.attrs),
        "data_value_type": value_type,
    }

    metadata = {
        "data_value_type": value_type,
        "preprocessing_applied": bool(steps),
        "preprocessing_steps": steps,
        "anomaly_applied": value_type == "anomaly",
        "anomaly_reference": anomaly_reference,
        "trend_applied": value_type == "trend",
        "trend_method": trend_method,
        "trend_time_unit": (
        "years_since_base" if value_type == "trend" else None
    ),
    "trend_storage": (
        "slope_and_time" if value_type == "trend" else None
    ),
    "trend_reference_year": (
        int(
            components["time_years_since_base"]
            .attrs["reference_year"]
        )
        if value_type == "trend" else None
    ),
    "trend_intercept_method": (
        None
    ),
    "trend_definition": (
        "change_from_period_start" if value_type == "trend" else None
    ),
        "reconstruction_order": _reconstruction_order(value_type),
    }
    return PreprocessResult(data=out, products=products, metadata=metadata)


def _reconstruction_order(data_value_type: str) -> list[str]:
    if data_value_type == "anomaly":
        return ["add_period_mean"]
    return []


def _load_metadata(metadata_path: str | Path) -> dict[str, Any]:
    with open(metadata_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _time_coord(spec: dict[str, Any]) -> pd.DatetimeIndex:
    frequency = spec["frequency"]
    if frequency == "MS":
        return pd.date_range(spec["time_min"], spec["time_max"], freq="MS")
    if frequency == "YS":
        return pd.date_range(spec["time_min"], spec["time_max"], freq="YS")
    raise ValueError(
        f"Unsupported reconstruction time frequency: {frequency}"
    )


def _spatial_coord(start: float, size: int, resolution: float) -> np.ndarray:
    return start + np.arange(size, dtype=np.float64) * resolution


def _coords_for_dims(
    variable_meta: dict[str, Any],
    dims: tuple[str, ...],
) -> dict[str, Any]:
    grid = variable_meta["grid"]
    temporal = variable_meta["temporal_grid"]
    coords: dict[str, Any] = {}

    for dim in dims:
        if dim == "time":
            coords["time"] = _time_coord(temporal)
        elif dim == "latitude":
            coords["latitude"] = _spatial_coord(
                grid["lat_min"],
                grid["latitude_size"],
                grid["latitude_resolution_deg"],
            )
        elif dim == "longitude":
            coords["longitude"] = _spatial_coord(
                grid["lon_min"],
                grid["longitude_size"],
                grid["longitude_resolution_deg"],
            )
        elif dim == "month":
            coords["month"] = np.arange(1, 13, dtype=np.int64)

    return coords


def _load_product(
    variable_meta: dict[str, Any],
    product_meta: dict[str, Any],
    name: str | None = None,
) -> xr.DataArray:
    array = np.load(product_meta["path"])
    dims = tuple(product_meta["dims"])
    coords = _coords_for_dims(variable_meta, dims)
    return xr.DataArray(array, coords=coords, dims=dims, name=name)


def reconstruct_original_signal(
    metadata_path: str | Path,
    variable_name: str,
    processed_data: xr.DataArray | np.ndarray | None = None,
) -> xr.DataArray:
    """Restore real values from a real or anomaly product.

    A trend stores accumulated fitted change rather than the original signal.
    """
    metadata = _load_metadata(metadata_path)
    variable_name = variable_name.upper()
    variable_meta = metadata["variables"][variable_name]
    processing = variable_meta["processing"]
    value_type = processing.get("data_value_type", "real")

    if value_type == "trend":
        raise ValueError(
            "Cannot reconstruct the original signal solely from "
            "a trend product."
        )

    final_dims = tuple(
        variable_meta.get("final_dims", ("time", "latitude", "longitude"))
    )
    if processed_data is None:
        processed_data = np.load(variable_meta["array_path"])

    if isinstance(processed_data, xr.DataArray):
        reconstructed = processed_data.copy()
    else:
        reconstructed = xr.DataArray(
            processed_data,
            coords=_coords_for_dims(variable_meta, final_dims),
            dims=final_dims,
            name=variable_name,
        )

    if value_type == "anomaly":
        products = processing["preprocess_products"]
        climatology_meta = products.get("mean", products.get("climatology"))
        if climatology_meta is None:
            raise ValueError("Anomaly reconstruction requires a stored reference mean")
        climatology = _load_product(
            variable_meta,
            climatology_meta,
            name="climatology",
        )
        if "month" in climatology.dims:
            reconstructed = reconstructed.groupby("time.month") + climatology
        else:
            reconstructed = reconstructed + climatology

    reconstructed = reconstructed.rename(f"{variable_name}_reconstructed")
    reconstructed.attrs["reconstructed_from"] = variable_name
    reconstructed.attrs["metadata_path"] = str(metadata_path)
    return reconstructed
