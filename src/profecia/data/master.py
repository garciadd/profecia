"""Build and publish a scientifically configured master table."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
from uuid import uuid4

from .config import load_config
from .io import _parse_variable_request
from .masks import load_masks, pixel_table
from .processing import read_variable, process_variable
from .table import write_master_table
from .registry import MasterRegistry
from .layout import processed_directory, project_directory


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def write_json(path, value):
    from profecia.storage.workspace import atomic_json
    atomic_json(path, _jsonable(value))


def source_manifest(config):
    paths = {"variable:" + v: config.raw_dir / config.variable_files[_parse_variable_request(v)["base_name"]]
             for v in config.variables}
    paths.update({"mask:" + name: config.raw_dir / config.mask_files[name]
                  for name in ["land_mask", *config.exclude_binary, "climate", "landcover"]})
    cache = {}
    result = {}
    for key, path in paths.items():
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key}: {path}")
        if path not in cache:
            stat = path.stat()
            cache[path] = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                               sha256=sha256_file(path))
        result[key] = cache[path].copy()
    return result


def verify_master(path, hashes=False):
    """Verifica estructura/recuentos; SHA256 completo solo si se solicita."""
    import pyarrow.parquet as pq
    project = project_directory(path)
    path = processed_directory(path)
    metadata = json.loads((path / "metadata.json").read_text())
    for relative, expected in metadata["outputs"].items():
        file = path / relative
        if not file.is_file() or file.stat().st_size != expected["bytes"]:
            raise ValueError(f"Product missing or size changed: {relative}")
        if hashes and sha256_file(file) != expected["sha256"]:
            raise ValueError(f"Product modified: {relative}")
    table = pq.ParquetFile(path / "master_table.parquet")
    if table.metadata.num_rows != metadata["summary"]["rows"]:
        raise ValueError("Table row count differs from metadata")
    return {**metadata, "output_dir": str(project), "processed_dir": str(path)}


def _relative_products(value, root):
    if isinstance(value, dict):
        return {k: (str(Path(v).relative_to(root)) if k == "path" and v else _relative_products(v, root))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_relative_products(v, root) for v in value]
    return value


def build_master_table(data_config="config/data.toml", on_event=print):
    """Coordinate preparation and protect existing scientific selections."""
    config = load_config(data_config)
    notify = on_event or (lambda text: None)
    notify("Checking input contents for dataset reuse...")
    sources = source_manifest(config)
    # Training support preserves the identity of existing datasets.
    identity = dict(selection=config.selection(),
                    sources={k: v["sha256"] for k, v in sources.items()})
    dataset_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    legacy_identity = dict(schema="PROFECIA_MASTER_1", version="0.1.0", **identity)
    legacy_id = hashlib.sha256(json.dumps(legacy_identity, sort_keys=True).encode()).hexdigest()
    accepted_ids = {dataset_id, legacy_id}  # Recognize existing data without checking package code.
    output = config.output_dir
    registry = MasterRegistry(config.processed_base_dir)

    def reuse(directory):
        old = verify_master(directory, hashes=True)
        if old["dataset_id"] not in accepted_ids:
            raise ValueError("Registry and table describe different selections")
        old = simplify_master_metadata(directory)
        registry.register(dataset_id, directory)
        notify(f"Reusing equivalent prepared dataset: {directory}")
        return {**old, "reused": True, "output_dir": str(directory)}

    if (processed_directory(output) / "metadata.json").is_file():
        old = verify_master(output, hashes=True)
        if old["dataset_id"] not in accepted_ids:
            raise ValueError("Output directory contains another configuration or input selection; choose another output_dir")
        return reuse(output)
    existing = registry.find(dataset_id) or registry.find(legacy_id)
    if existing is not None:
        return reuse(existing)
    owner, existing = registry.claim(dataset_id, output)
    if existing is not None:
        return reuse(existing)
    temporary = output.parent / ("." + output.name + ".tmp-" + uuid4().hex)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        processed = temporary / "processed"
        processed.mkdir()
        notify("Reading target, coordinates and masks...")
        reference, target_meta = read_variable(config, config.target)
        arrays, keep, audit = load_masks(config, reference)
        pixels = pixel_table(config, reference, arrays, keep)
        variables = {}
        order = [config.target, *[v for v in config.variables if v != config.target]]
        for index, variable in enumerate(order, 1):
            notify(f"Variable {index}/{len(order)}: {variable} · {config.value_type}")
            prepared = process_variable(config, variable, reference, keep, processed,
                       loaded=(reference, target_meta) if variable == config.target else None)
            if variables.keys() & prepared.keys():
                raise ValueError("Duplicate column names after expanding class dimension")
            variables.update(prepared)
        notify("Writing the master table by timestamp...")
        summary = write_master_table(config, pixels, keep, variables, processed)
        for name, info in variables.items():
            info.pop("array_path")
            info["processing"]["preprocess_products"] = _relative_products(info["processing"]["preprocess_products"], processed)
        shutil.rmtree(processed / "_work")
        # ROI coordinates also reconstruct the auxiliary NumPy products.
        write_json(processed / "grid.json", dict(latitude=reference.latitude.values.tolist(),
                                                longitude=reference.longitude.values.tolist()))
        files = [p for p in processed.rglob("*") if p.is_file()]
        products = {p.relative_to(processed).as_posix(): dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in files}
        for key, info in sources.items():
            stat = Path(info["path"]).stat()
            if stat.st_size != info["size"] or stat.st_mtime_ns != info["mtime_ns"]:
                raise RuntimeError(f"Input source changed during processing: {key}")
        metadata = dict(dataset_id=dataset_id,
            created_utc=datetime.now(timezone.utc).isoformat(), configuration=config.selection(),
            sources=sources, masks=audit, variables=variables, summary=summary, outputs=products,
            spatial_index=dict(grid_file="grid.json", pixels_file="pixels.parquet",
                shape=[360, 720], origin=[89.5, -180.0], resolution_degrees=0.5,
                pixel_id="row * 720 + column"))
        metadata = _simplified_metadata(metadata)
        write_json(processed / "metadata.json", metadata)
        verify_master(temporary)
        if output.exists():
            if (output / "processed").exists():
                raise FileExistsError("Another process published processed in the output directory")
            processed.rename(output / "processed")
        else:
            temporary.rename(output)
        registry.register(dataset_id, output, owner=owner)
        notify(f"Tabla y metadatos publicados: {output}")
        return {**metadata, "output_dir": str(output), "processed_dir": str(output / "processed"), "reused": False}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
        registry.release(dataset_id, owner)


def _simplified_metadata(metadata):
    """Keep the actual data choices and reconstruction information, once."""
    import copy
    meta = copy.deepcopy(metadata)
    for key in ["schema", "package_version", "layout", "versions", "directories",
                "statistical_scope", "methodology", "grid"]:
        meta.pop(key, None)
    cfg = meta.get("configuration", {})
    if cfg.get("value_type") in ["anomaly", "climatology", "trend"] and cfg.get("years"):
        cfg["reference_period"] = list(cfg["years"])
    for info in meta.get("variables", {}).values():
        info.get("processing", {}).pop("reference_years", None)
    for key in list(meta.get("outputs", {})):
        if key.startswith("configuracion/"):
            del meta["outputs"][key]
    meta.setdefault("spatial_index", dict(grid_file="grid.json", pixels_file="pixels.parquet",
        shape=[360, 720], origin=[89.5, -180.0], resolution_degrees=0.5,
        pixel_id="row * 720 + column"))
    cfg["unknown_categorical_classes"] = "keep"
    return meta


def simplify_master_metadata(path):
    """Simplify existing metadata without rebuilding or changing the Parquet files.

    Retains dataset_id so existing splits and models remain linked to this table.
    """
    folder = processed_directory(path)
    marker = folder / "metadata.json"
    old = json.loads(marker.read_text(encoding="utf-8"))
    metadata = _simplified_metadata(old)
    if metadata != old:
        tmp = marker.with_name(".metadata-" + uuid4().hex + ".json")
        try:
            write_json(tmp, metadata)
            tmp.replace(marker)
        finally:
            tmp.unlink(missing_ok=True)
    configuration = folder / "configuracion"
    if configuration.is_dir():
        shutil.rmtree(configuration)
    return verify_master(path)
