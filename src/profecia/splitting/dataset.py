"""Shared master table and observation-role masks across model families."""
from pathlib import Path
import json
import shutil
from uuid import uuid4
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz

from profecia.data.master import verify_master, sha256_file, write_json
from profecia.training.config import digest, normalize_split, split_buffer, sizes
from profecia.data.layout import processed_directory, project_directory
from .geography import geometry, assign_pixels, land_adjacency, land_buffer, CONTINENTS, cartography_metadata
from .holes import connected_gaps


def load_support(config):
    root = Path(config["master_dir"])
    if config.get('storage',{}).get('use_tmp_storage'):
        from profecia.storage.workspace import workspace_lock,stage_project
        with workspace_lock(config) as local:
            if local is not None:
                stage_project(config,local)
                root=local
    meta = verify_master(root)
    frame = pd.read_parquet(processed_directory(root) / "master_table.parquet")
    pixels = pd.read_parquet(processed_directory(root) / "pixels.parquet")
    if config["dataset"]["complete_pixels"]:
        pixels = pixels[pixels.complete].copy()
    else:
        pixels = pixels[pixels.eligible_steps.gt(0)].copy()
    frame = frame[frame.pixel_id.isin(pixels.pixel_id)].copy()
    dates = np.sort(frame.time.unique())
    frame["time_index"] = pd.Categorical(frame.time, categories=dates, ordered=True).codes.astype("int32")
    if frame.empty or frame.sample_id.duplicated().any():
        raise ValueError("Empty support or duplicate IDs")
    return meta, frame.reset_index(drop=True), pixels.reset_index(drop=True)


def make_graph(pixels):
    land = np.zeros(259200, bool)
    land[pixels.pixel_id.to_numpy(int)] = True
    return land_adjacency(None, land, geometry())


def active_split(config):
    return normalize_split(config["split"])


def mask_path(root, case, metadata=None):
    root = Path(root)
    meta = metadata or json.loads((root / "metadata.json").read_text())
    return root / meta.get("mask_files", {}).get(case, f"mask_{case}.parquet")


def training_cases(root):
    """Unique TRAIN definitions: forward horizons share one fitted model."""
    meta = verify_splits(root)
    return list(dict.fromkeys(meta.get("training_cases", {c: c for c in meta["cases"]}).values()))


def training_case(root, case):
    meta = verify_splits(root)
    if case not in meta["cases"]:
        raise ValueError(f"Unknown partition: {case}")
    return meta.get("training_cases", {}).get(case, case)


def _mask(frame, held=None, graph=None, buffer_pixels=0, regions=None):
    m = frame[["sample_id", "pixel_id", "time", "year", "time_index"]].copy()
    m["role"] = "TRAIN"
    m["region_id"] = -1
    if held is not None:
        held = np.asarray(list(held), int)
        if buffer_pixels:
            buffer = land_buffer(held, graph, buffer_pixels)
            m.loc[buffer[m.pixel_id.to_numpy(int)], "role"] = "BUFFER"
        m.loc[m.pixel_id.isin(held), "role"] = "TEST"
        m.loc[m.role.eq("TEST"), "region_id"] = m.loc[m.role.eq("TEST"), "pixel_id"].map(regions).fillna(1).astype(int) if regions else 1
    return m


def prepare_splits(config):
    """Create all requested sizes in one experiment; publish only when complete."""
    meta = verify_master(config["master_dir"])
    opts = active_split(config)
    mode, selected = opts["mode"], opts[opts["mode"]]
    buffer = split_buffer(opts)
    definition = dict(master_id=meta["dataset_id"], support=config["dataset"], split=opts)
    split_id = digest(definition)
    name = config["output_name"]
    root = project_directory(config["master_dir"]) / "splits" / name
    if root.exists():
        verify_splits(root, config)
        return root
    _, frame, pixels = load_support(config)
    spatial = mode in ["continents", "coordinates", "s-gap"]
    graph = make_graph(pixels) if spatial else None
    cartography = cartography_metadata() if spatial else None
    if cartography is not None:
        cartography = {k: cartography[k] for k in ["source", "sha256", "eurasia_line", "transcontinental"]}
    years = set(int(y) for y in frame.year.unique())
    rng = np.random.default_rng(opts["seed"])
    specs, extra = [], {}
    max_gaps = None
    if mode == "s-gap":
        levels = sizes(selected["pixels_per_gap"], "pixels_per_gap")
        # Feasibility and separation are decided using the largest reservation.
        max_gaps, _ = connected_gaps(pixels, graph, selected["n_gaps"], max(levels), buffer, opts["seed"])
        specs = [(f"pixels_{n:03d}", dict(pixels_per_gap=n)) for n in levels]
    elif mode == "t-gap":
        specs = [(f"years_{n:02d}", dict(start_year=selected["start_year"], years=n))
                 for n in sizes(selected["years"], "years")]
    elif mode == "t-forward":
        if selected["train_end_year"] not in years:
            raise ValueError("TRAIN end year is not available in the table")
        specs = [(f"years_{n:02d}", dict(train_end_year=selected["train_end_year"], test_years=n))
                 for n in sizes(selected["test_years"], "test_years")]
    elif mode == "continents":
        assigned = assign_pixels(pixels, overrides=selected.get("overrides", {}))
        if assigned.continent.eq("UNRESOLVED").any():
            report = Path(config["master_dir"]) / "continental_assignments_pending.csv"
            assigned.to_csv(report, index=False)
            raise ValueError(f"Unresolved continent assignments; review {report} and set overrides")
        extra["assignments"] = assigned
        for continent in selected.get("names", CONTINENTS):
            if continent not in CONTINENTS:
                raise ValueError(f"Unknown continent: {continent}")
            specs.append((continent, dict(continent=continent)))
    else:
        specs = [(mode, dict(selected))]
    # Reject every invalid temporal request BEFORE creating any output directory.
    for case, spec in specs:
        if mode in ["t-gap", "t-forward"]:
            start = spec["start_year"] if mode == "t-gap" else spec["train_end_year"] + 1
            length = spec.get("years", spec.get("test_years"))
            stop = start + length - 1
            if not set(range(start, stop + 1)) <= years:
                raise ValueError(f"{case}: TEST {start}–{stop} exceeds the available years; no partitions published")
            if mode == "t-gap" and not years - set(range(start, stop + 1)):
                raise ValueError("The requested gap leaves no TRAIN")
            spec["test_period"] = [start, stop]
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = root.with_name("." + root.name + "-" + uuid4().hex)
    tmp.mkdir()
    counts, mask_files, case_metadata = {}, {}, {}
    try:
        pixels.to_parquet(tmp / "pixels.parquet", index=False)
        if graph is not None:
            save_npz(tmp / "land_graph.npz", graph)
        if "assignments" in extra:
            extra["assignments"].to_parquet(tmp / "continental_assignments.parquet", index=False)
        # Stream one partition at a time; X/LAI are never copied here.
        for case, spec in specs:
            gaps = None
            if mode == "s-gap":
                gaps = [patch[:spec["pixels_per_gap"]] for patch in max_gaps]
                regions = {p: i for i, patch in enumerate(gaps, 1) for p in patch}
                mask = _mask(frame, regions, graph, buffer, regions)
            elif mode == "coordinates":
                west, east, south, north = selected["bounds"]
                lon = pixels.longitude.between(west, east) if west <= east else (pixels.longitude.ge(west) | pixels.longitude.le(east))
                held = pixels.loc[lon & pixels.latitude.between(south, north), "pixel_id"]
                mask = _mask(frame, held, graph, buffer)
            elif mode == "continents":
                held = assigned.loc[assigned.continent.eq(case), "pixel_id"]
                mask = _mask(frame, held, graph, buffer)
                mask.loc[mask.pixel_id.isin(assigned.loc[assigned.continent.eq("Antarctica"), "pixel_id"]), "role"] = "EXCLUDED"
            else:
                mask = _mask(frame)
                if mode == "random_observation":
                    valid = np.flatnonzero(frame.eligible.to_numpy(bool))
                    n = max(1, round(len(valid) * selected.get("test_fraction", .2)))
                    if n >= len(valid):
                        raise ValueError("No TRAIN remains after reserving TEST")
                    mask.loc[rng.choice(valid, n, replace=False), "role"] = "TEST"
                else:
                    start, stop = spec["test_period"]
                    if mode == "t-forward":
                        mask.loc[mask.year.gt(spec["train_end_year"]), "role"] = "EXCLUDED"
                    mask.loc[mask.year.between(start, stop), "role"] = "TEST"
            mask.loc[~frame.eligible.to_numpy(bool), "role"] = "EXCLUDED"
            if not mask.role.eq("TRAIN").any() or not mask.role.eq("TEST").any():
                raise ValueError(f"Empty TRAIN or TEST: {case}; no partial experiment published")
            folder = tmp / case
            folder.mkdir()
            mask.to_parquet(folder / "partition.parquet", index=False)
            mask_files[case] = f"{case}/partition.parquet"
            counts[case] = [dict(role=role, observations=len(g), pixels=g.pixel_id.nunique(), dates=g.time.nunique())
                            for role, g in mask.groupby("role")]
            info = dict(case=case, parameters=spec, counts=counts[case], mask_file="partition.parquet")
            if gaps is not None:
                info["gaps"] = [dict(region_id=i, test_pixels=patch,
                    buffer_pixels=np.flatnonzero(land_buffer(patch, graph, buffer)).tolist())
                    for i, patch in enumerate(gaps, 1)]
            write_json(folder / "metadata.json", info)
            case_metadata[case] = f"{case}/metadata.json"
            del mask
        cases = [case for case, spec in specs]
        training = {case: cases[0] if mode == "t-forward" else case for case in cases}
        hashes = {p.relative_to(tmp).as_posix(): sha256_file(p) for p in tmp.rglob("*") if p.is_file()}
        write_json(tmp / "metadata.json", dict(split_id=split_id, definition=definition,
            created_utc=datetime.now(timezone.utc).isoformat(), cases=cases, counts=counts,
            master_directory=str(project_directory(config["master_dir"])),
            mask_files=mask_files, case_metadata=case_metadata, training_cases=training, hashes=hashes,
            cartography=cartography,
            buffer_rules=dict(layers=buffer, connectivity=8,
                test_gap_connectivity=4 if mode == "s-gap" else None,
                different_gap_zones_may_touch=False if mode == "s-gap" else None)))
        tmp.rename(root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return root


def verify_splits(root, config=None, hashes=False):
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    for name, checksum in meta["hashes"].items():
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Missing partition product: {file}")
        if hashes and sha256_file(file) != checksum:
            raise ValueError(f"Modified partition product: {name}")
    if config is not None:
        master = verify_master(config["master_dir"])
        if master["dataset_id"] != meta["definition"]["master_id"] or active_split(config) != normalize_split(meta["definition"]["split"]) or config["dataset"] != meta["definition"]["support"]:
            raise ValueError("This experiment name already contains other split settings. Choose another [output].name to keep both experiments.")
    return meta


def split_inventory(root):
    meta = verify_splits(root)
    rows = []
    for case in meta["cases"]:
        m = pd.read_parquet(mask_path(root, case, meta))
        for role, g in m.groupby("role"):
            rows.append(dict(case=case, role=role, observations=len(g), pixels=g.pixel_id.nunique(), dates=g.time.nunique()))
    return pd.DataFrame(rows)


class ExperimentData:
    def __init__(self, config, split_root, case):
        self.config = config
        self.case = case
        self.root = Path(split_root)
        self.split_meta = verify_splits(self.root, config)
        if case not in self.split_meta["cases"]:
            raise ValueError(f"Caso desconocido: {case}")
        self.master, self.frame, self.pixels = load_support(config)
        self.mask = pd.read_parquet(mask_path(self.root, case, self.split_meta))
        if not np.array_equal(self.frame.sample_id, self.mask.sample_id):
            raise ValueError("Table and role mask are misaligned")
        self.target = self.master["configuration"]["target"]
        self.features = self.master["summary"]["features"]

    def rows(self, role="TRAIN", mask=None):
        m = self.mask if mask is None else mask
        return self.frame.loc[m.role.eq(role).to_numpy()].copy()

    def graph(self):
        file = self.root / "land_graph.npz"
        return load_npz(file) if file.exists() else make_graph(self.pixels)
