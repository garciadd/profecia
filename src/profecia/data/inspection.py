"""Read and inspect saved products from the prepared dataset."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .layout import processed_directory


def read_master(path, columns=None, filters=None):
    return pd.read_parquet(processed_directory(path) / "master_table.parquet", columns=columns, filters=filters)


def table_info(path):
    file = pq.ParquetFile(processed_directory(path) / "master_table.parquet")
    return pd.DataFrame([dict(column=field.name, type=str(field.type)) for field in file.schema_arrow])


def variable_array(path, variable, restore_real=False):
    """Reconstruct an ROI DataArray, preserving excluded cells as missing."""
    import xarray as xr
    path = processed_directory(path)
    meta = json.loads((path / "metadata.json").read_text())
    grid = json.loads((path / "grid.json").read_text())
    values = read_master(path, ["time", "latitude", "longitude", variable])
    dates = pd.to_datetime(meta["variables"][variable]["time"])
    idx = pd.MultiIndex.from_product([dates, grid["latitude"], grid["longitude"]], names=["time", "latitude", "longitude"])
    a = values.set_index(["time", "latitude", "longitude"])[variable].reindex(idx).to_numpy(dtype="float32")
    da = xr.DataArray(a.reshape(len(dates), len(grid["latitude"]), len(grid["longitude"])),
                       coords=dict(time=dates, **grid), dims=("time", "latitude", "longitude"), name=variable)
    da.attrs["units"] = meta["variables"][variable]["units"]
    kind = meta["configuration"]["value_type"]
    if restore_real and kind not in ["real", "anomaly"]:
        raise ValueError("This transformed product cannot recover the complete original signal")
    if restore_real and kind == "anomaly":
        products = meta["variables"][variable]["processing"]["preprocess_products"]
        product = products.get("mean", products.get("climatology"))
        if product is None:
            raise ValueError("Saved anomaly reference mean is missing")
        data = np.load(path / product["path"])
        dims = product["dims"]
        coords = {d: (np.arange(1, 13) if d == "month" else grid[d]) for d in dims}
        climate = xr.DataArray(data, dims=dims, coords=coords)
        da = da.groupby("time.month") + climate if "month" in dims else da + climate
    return da.astype("float32")
