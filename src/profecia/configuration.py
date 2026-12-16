"""Shared TOML paths: absolute storage roots and relative document references."""
from pathlib import Path
import tomllib


def resolve_reference(value, base):
    """Resolve a configuration or catalog reference from its documented base."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def absolute_directory(value, field):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{field} must be a non-empty absolute directory path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field} must be absolute: {value!r}")
    return path.resolve()


def load_paths_config(path):
    """Read and validate the common paths/catalog document."""
    path = Path(path).expanduser().resolve()
    catalog = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = set(catalog) - {"paths", "files", "masks"}
    if unknown:
        raise ValueError(f"Unknown paths.toml sections: {sorted(unknown)}. Annual rules belong in data.toml.")
    roots = dict(catalog.get("paths", {}))
    unknown = set(roots) - {"data_dir", "processed_base_dir", "use_tmp_storage", "tmp_storage"}
    if unknown:
        raise ValueError(f"Unknown paths fields: {sorted(unknown)}. Use profecia migrate-config for older TOML files.")
    for key in ("data_dir", "processed_base_dir"):
        if key not in roots:
            raise ValueError(f"Missing paths.{key}")
        roots[key] = str(absolute_directory(roots[key], f"paths.{key}"))
    from .storage.workspace import storage_options
    roots.update(storage_options(roots))
    catalog["paths"] = roots
    return catalog


def dump_toml(document):
    """Serialize nested configuration tables with deterministic quoting."""
    import json
    import math
    from collections.abc import Mapping
    def scalar(value):
        if isinstance(value, bool): return "true" if value else "false"
        if isinstance(value, (str, Path)): return json.dumps(str(value), ensure_ascii=False)
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Configuration numbers must be finite")
            return repr(value)
        if isinstance(value, (list, tuple)): return "[" + ", ".join(scalar(v) for v in value) + "]"
        raise TypeError(f"Unsupported TOML value: {type(value).__name__}")
    lines=[]
    def table(values, prefix):
        if not all(isinstance(k, str) for k in values): raise TypeError("TOML keys must be strings")
        if prefix: lines.append("[" + ".".join(json.dumps(k) for k in prefix) + "]")
        for k,v in values.items():
            if not isinstance(v, Mapping): lines.append(f"{json.dumps(k)} = {scalar(v)}")
        lines.append("")
        for k,v in values.items():
            if isinstance(v, Mapping): table(v, [*prefix,k])
    table(document, [])
    return "\n".join(lines)


def migrate_configuration(config="config/data.toml"):
    """Migrate shared paths and data selection, retaining backup copies.

    This command rewrites configuration documents only. Saved datasets and models
    keep their original contents. A failed validation leaves both files untouched.
    """
    import copy
    import os
    import tempfile
    from datetime import datetime, timezone
    path=Path(config).expanduser().resolve()
    document=tomllib.loads(path.read_text(encoding="utf-8"))
    if "data" not in document: raise ValueError("Pass the data.toml document to migrate-config")
    data=document["data"]
    paths=resolve_reference(data.get("paths_config", "paths.toml"),path.parent)
    catalog=tomllib.loads(paths.read_text(encoding="utf-8"))
    before={path:path.read_bytes(),paths:paths.read_bytes()}
    roots=catalog.setdefault("paths",{})
    old_base=resolve_reference(roots.pop("project_dir", "."),paths.parent)
    for key in ("data_dir","processed_base_dir","tmp_storage"):
        if key in roots: roots[key]=str(resolve_reference(roots[key],old_base))
    roots.pop("model_base_dir",None)
    if "variable_names" in data:
        old=data.pop("variable_names")
        target=str(data.get("target_name","LAI")).upper()
        predictors=[str(v).upper() for v in old if str(v).upper()!=target]
        if "predictor_names" in data and data["predictor_names"]!=predictors:
            raise ValueError("Conflicting predictor_names and variable_names")
        data["predictor_names"]=predictors
    if "aggregation" in catalog:
        old=catalog.pop("aggregation")
        if "aggregation" in document and document["aggregation"]!=old:
            raise ValueError("Conflicting annual aggregation rules in data.toml and paths.toml")
        document["aggregation"]=old
    # Validate in an isolated directory; make the data reference point to the
    # prospective catalog while leaving the real pair untouched.
    from .data.config import load_config
    with tempfile.TemporaryDirectory() as work:
        stage=Path(work)
        staged_catalog=stage/"paths.toml"
        staged_catalog.write_text(dump_toml(catalog),encoding="utf-8")
        probe=copy.deepcopy(document);probe["data"]["paths_config"]=str(staged_catalog)
        staged_data=stage/"data.toml";staged_data.write_text(dump_toml(probe),encoding="utf-8")
        load_config(staged_data)
    texts={paths:dump_toml(catalog),path:dump_toml(document)}
    if all(tomllib.loads(before[p].decode())==tomllib.loads(text) for p,text in texts.items()):
        return {"changed":False,"files":[str(paths),str(path)],"backups":[]}
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backups=[];pending={}
    try:
        for p,text in texts.items():
            backup=p.with_name(p.name+"."+stamp+".bak")
            with backup.open("xb") as handle: handle.write(before[p])
            backups.append(str(backup))
            with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=p.parent,delete=False) as handle:
                pending[p]=Path(handle.name);handle.write(text);handle.flush();os.fsync(handle.fileno())
        for p,temp in pending.items(): os.replace(temp,p)
    except BaseException:
        for p,original in before.items(): p.write_bytes(original)
        raise
    finally:
        for temp in pending.values():temp.unlink(missing_ok=True)
    return {"changed":True,"files":[str(paths),str(path)],"backups":backups}
