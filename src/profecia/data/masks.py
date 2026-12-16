"""Mandatory land selection and explicit exclusions using the PROFECIA NPY convention."""
import numpy as np
import pandas as pd
import xarray as xr
from . import io


def load_masks(config, reference):
    arrays = {}
    names = ["land_mask", *config.exclude_binary, "climate", "landcover"]
    for name in names:
        arrays[name] = io.load_mask(config.raw_dir, name, reference.latitude.values,
                                    reference.longitude.values, config.mask_files)
    for name in ["land_mask", *config.exclude_binary]:
        a = arrays[name].values
        if not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
            raise ValueError(f"Binary mask {name}: expected only 0 and 1, with no missing values")
    for name in ["climate", "landcover"]:
        a = arrays[name].values
        if np.any(np.isfinite(a) & (a != np.floor(a))):
            raise ValueError(f"Clases no enteras en {name}")
        if np.any(np.isinf(a)):
            raise ValueError(f"Clases infinitas en {name}")
    keep = arrays["land_mask"].astype(bool)
    audit = [dict(step="land_mask", operation="include", retained=int(keep.sum()))]
    for name in config.exclude_binary:
        keep = keep & ~arrays[name].astype(bool)
        audit.append(dict(step=name, operation="exclude", retained=int(keep.sum())))
    for name in ["climate", "landcover"]:
        keep = keep & ~xr.DataArray(np.isin(arrays[name].values, config.excluded_classes[name]),
                                    dims=keep.dims, coords=keep.coords)
        audit.append(dict(step=name, operation="exclude_classes",
                          codes=config.excluded_classes[name], retained=int(keep.sum())))
    if not keep.any():
        raise ValueError("Masks remove every pixel")
    return arrays, keep, audit


def pixel_table(config, reference, arrays, keep):
    lat, lon = np.meshgrid(reference.latitude.values, reference.longitude.values, indexing="ij")
    # Global CLIMATRA pixel identity is stable under ROI cropping.
    row = (89.5 - lat) / .5
    col = (lon + 180.) / .5
    if not (np.allclose(row, np.rint(row), atol=1e-6) and np.allclose(col, np.rint(col), atol=1e-6)
            and ((row >= 0) & (row <= 359)).all() and ((col >= 0) & (col <= 719)).all()):
        raise ValueError("The table requires the 0.5-degree grid: lat=-90..89.5, lon=-180..179.5; align input grids first")
    take = keep.values.ravel()
    frame = pd.DataFrame(dict(pixel_id=(np.rint(row).astype(np.int32) * 720 + np.rint(col).astype(np.int32)).ravel()[take],
                              latitude=lat.ravel()[take], longitude=lon.ravel()[take]))
    for name, column in [("climate", "macroclimate"), ("landcover", "landcover")]:
        values = arrays[name].values.ravel()[take]
        frame[column] = pd.array(values, dtype="Int32")
        frame[column + "_name"] = [config.classes[name].get(int(v), f"Code {int(v)}")
                                    if np.isfinite(v) else "Unknown class" for v in values]
    for name in config.exclude_binary:
        frame["mask_" + name] = arrays[name].values.ravel()[take].astype(bool)
    if frame.pixel_id.duplicated().any():
        raise ValueError("Coordenadas duplicadas en el soporte espacial")
    return frame
