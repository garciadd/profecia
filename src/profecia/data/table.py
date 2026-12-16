"""Write Parquet timestamp batches with bounded table memory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_master_table(config, pixels, keep, variables, destination):
    destination = Path(destination)
    target = config.target
    features = [v for v in variables if v != target]
    if target not in variables:
        raise ValueError("Target is missing from processed columns")
    collision = set(variables) & set(pixels.columns)
    if collision:
        raise ValueError(f"Nombres de variables reservados: {collision}")
    arrays = {name: np.load(meta["array_path"], mmap_mode="r") for name, meta in variables.items()}
    dates = pd.to_datetime(variables[target]["time"])
    if any(v["time"] != variables[target]["time"] for v in variables.values()):
        raise ValueError("Las variables procesadas no comparten fechas")
    flat = keep.values.ravel()
    n = len(pixels)
    good_x = np.zeros(n, np.int32)
    good_target = np.zeros(n, np.int32)
    good_all = np.zeros(n, np.int32)
    annual = []
    writer = None
    try:
        for step, date in enumerate(dates):
            frame = pixels.copy()
            frame["time"] = date
            frame["year"] = np.int16(date.year)
            frame["month"] = np.int8(date.month)
            # Preserve annual identities and distinguish monthly observations.
            frame["sample_id"] = frame.pixel_id.astype("int64") * (10000 if config.resolution == "annual" else 1000000) + (
                date.year if config.resolution == "annual" else date.year * 100 + date.month)
            valid_x = np.ones(n, bool)
            for name, array in arrays.items():
                values = np.asarray(array[step]).ravel()[flat].astype("float32")
                frame[name] = values
                if name != target:
                    valid_x &= np.isfinite(values)
            valid_y = np.isfinite(frame[target].to_numpy())
            eligible = valid_x & valid_y
            frame["valid_x"] = valid_x
            frame["valid_target"] = valid_y
            frame["eligible"] = eligible
            good_x += valid_x
            good_target += valid_y
            good_all += eligible
            annual.append(dict(time=date.isoformat(), rows=n, valid_x=int(valid_x.sum()),
                               valid_target=int(valid_y.sum()), eligible_targets=int(eligible.sum())))
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                metadata = dict(table.schema.metadata or {})
                metadata[b"profecia"] = json.dumps(dict(target=target, resolution=config.resolution,
                                                       value_type=config.value_type)).encode()
                writer = pq.ParquetWriter(destination / "master_table.parquet", table.schema.with_metadata(metadata), compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
        arrays.clear()
    pixels = pixels.copy()
    pixels["expected_steps"] = len(dates)
    pixels["valid_x_steps"] = good_x
    pixels["valid_target_steps"] = good_target
    pixels["eligible_steps"] = good_all
    pixels["complete"] = good_all == len(dates)
    pixels.to_parquet(destination / "pixels.parquet", index=False, compression="zstd")
    pd.DataFrame(annual).to_csv(destination / "coverage_by_time.csv", index=False)
    return dict(rows=n * len(dates), pixels=n, times=len(dates),
                complete_pixels=int(pixels.complete.sum()), features=features,
                eligible_rows=int(good_all.sum()))
