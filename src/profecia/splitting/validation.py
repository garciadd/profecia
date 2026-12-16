"""Internal validation using units consistent with the outer split."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, TimeSeriesSplit

from profecia.training.config import digest, normalize_split, split_buffer
from profecia.data.master import write_json, sha256_file
from .geography import land_buffer



SPATIAL_MODES = ('s-gap', 'coordinates', 'continents')


def _spatial_fraction(cfg):
    value = cfg['cv'].get('validation_fraction')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        raise ValueError('Spatial CV requires [cv] validation_fraction = 0.10 (a number between 0 and 1). This separates holdout size from n_splits and creates a new search identity.')
    return float(value)


def _spatial_holdouts(base, pool, count, fraction, block, rng):
    """Repeated whole-block holdouts, targeting a fraction of TRAIN pixels.

    Repetitions have different masks, but may overlap. They are not exhaustive
    complementary K-folds. Pixel counts, not block counts, set the target size.
    """
    pixels = base.iloc[pool][['pixel_id']].drop_duplicates().copy()
    pixels['group'] = ((pixels.pixel_id.to_numpy() // 720 // block) * (720 // block + 1)
                       + pixels.pixel_id.to_numpy() % 720 // block)
    units, numbers = np.unique(pixels['group'], return_counts=True)
    if len(units) < 2:
        raise ValueError('Spatial validation requires at least two geographic blocks; reduce block_side_pixels')
    row_groups = ((base.iloc[pool].pixel_id.to_numpy() // 720 // block) * (720 // block + 1)
                  + base.iloc[pool].pixel_id.to_numpy() % 720 // block)
    target = max(1, round(len(pixels) * fraction))
    chosen, seen = [], set()
    for _ in range(count):
        for attempt in range(128):
            permutation = rng.permutation(len(units))
            cumulative = np.cumsum(numbers[permutation])
            # Never reserve zero or all blocks. Nearest prefix avoids always
            # overshooting the target by a whole block.
            n = int(np.argmin(abs(cumulative[:-1] - target))) + 1
            selected = units[permutation[:n]]
            signature = tuple(sorted(int(v) for v in selected))
            if signature not in seen:
                seen.add(signature)
                chosen.append(pool[np.isin(row_groups, selected)])
                break
        else:
            raise ValueError('Cannot create distinct spatial holdouts; reduce n_splits or block_side_pixels')
    return chosen

def make_validations(data, cv=True):
    cfg = data.config
    mode = normalize_split(cfg["split"])["mode"]
    count = cfg["cv"]["n_splits"] if cv else 1
    fraction = cfg["validation"]["fraction"]
    base = data.mask
    pool = np.flatnonzero(base.role.eq("TRAIN"))
    if not cv and fraction == 0:
        return []
    rng = np.random.default_rng(cfg["split"]["seed"] + 101)
    chosen = []
    if mode == "random_observation":
        if cv:
            chosen = [pool[b] for a, b in KFold(count, shuffle=True, random_state=cfg["split"]["seed"]).split(pool)]
        else:
            chosen = [rng.choice(pool, max(1, round(len(pool) * fraction)), replace=False)]
    elif mode in ["t-gap", "t-forward"]:
        times = np.sort(base.iloc[pool].time_index.unique())
        if mode == "t-forward":
            if cv:
                chosen = [(pool[np.isin(base.iloc[pool].time_index, times[a])], pool[np.isin(base.iloc[pool].time_index, times[b])])
                          for a, b in TimeSeriesSplit(count).split(times)]
            else:
                n = max(1, round(len(times) * fraction))
                chosen = [(pool[base.iloc[pool].time_index.lt(times[-n]).to_numpy()],
                           pool[base.iloc[pool].time_index.ge(times[-n]).to_numpy()])]
        else:
            length = max(1, round(len(times) * (cfg["cv"]["gap_fraction"] if cv else fraction)))
            available = set(int(t) for t in times)
            unused = available.copy()
            for _ in range(count):
                starts = [t for t in sorted(unused) if set(range(t, t + length)) <= unused and t - 1 in available and t + length in available]
                if not starts:
                    raise ValueError("Internal temporal gaps do not fit; reduce gap_fraction/fraction or n_splits")
                start = int(rng.choice(starts))
                held = set(range(start, start + length))
                unused -= held
                chosen.append(pool[base.iloc[pool].time_index.isin(held).to_numpy()])
    else:
        block = cfg["validation"]["spatial"]["block_side_pixels"]
        groups = ((base.iloc[pool].pixel_id.to_numpy() // 720 // block) * (720 // block + 1)
                  + base.iloc[pool].pixel_id.to_numpy() % 720 // block)
        if cv:
            chosen = _spatial_holdouts(base, pool, count, _spatial_fraction(cfg), block, rng)
        else:
            units, numbers = np.unique(groups, return_counts=True)
            permutation = rng.permutation(len(units))
            n = np.searchsorted(np.cumsum(numbers[permutation]), max(1, round(len(pool) * fraction))) + 1
            chosen = [pool[np.isin(groups, units[permutation[:n]])]]
    masks = []
    graph = data.graph() if mode in ["s-gap", "coordinates", "continents"] else None
    for choice in chosen:
        m = base.copy()
        m.loc[~m.role.eq("TRAIN"), "role"] = "EXCLUDED"
        if isinstance(choice, tuple):
            training, held = choice
            m["role"] = "EXCLUDED"
            m.loc[training, "role"] = "TRAIN"
        else:
            held = choice
        if graph is not None and split_buffer(cfg["split"]):
            buffer = land_buffer(m.loc[held, "pixel_id"].unique(), graph, split_buffer(cfg["split"]))
            m.loc[m.role.eq("TRAIN") & buffer[m.pixel_id.to_numpy(int)], "role"] = "CV_BUFFER"
        m.loc[held, "role"] = "VALIDATION"
        if not m.role.eq("TRAIN").any() or not m.role.eq("VALIDATION").any():
            raise ValueError("Internal validation has empty TRAIN or VALIDATION; review block size, buffer and fraction")
        assert not base.loc[m.role.eq("VALIDATION"), "role"].ne("TRAIN").any()
        masks.append(m)
    return masks


def prepare_validations(data, cv=True):
    definition = dict(split_id=data.split_meta["split_id"], cv=cv,
                      validation=data.config["validation"], n_splits=data.config["cv"]["n_splits"] if cv else 1,
                      gap_fraction=data.config["cv"]["gap_fraction"] if cv else None)
    mode = normalize_split(data.config['split'])['mode']
    if cv and mode in SPATIAL_MODES:
        definition.update(method='repeated_spatial_block_holdout',
                          validation_fraction=_spatial_fraction(data.config),
                          fraction_unit='unique outer TRAIN pixels before CV buffer',
                          repetitions_may_overlap=True)
    name = digest(definition)[:16]
    case = data.case
    folder = data.root / "validations" / name / case
    marker = folder / "metadata.json"
    if marker.exists():
        meta = json.loads(marker.read_text())
        for file, checksum in meta["hashes"].items():
            if sha256_file(folder / file) != checksum:
                raise ValueError("Validation mask modified")
        return [folder / file for file in meta["hashes"]]
    masks = make_validations(data, cv)
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    counts = []
    for i, mask in enumerate(masks, 1):
        file = folder / f"cv_{i:02d}.parquet"
        mask.to_parquet(file, index=False)
        hashes[file.name] = sha256_file(file)
        counts.append(dict(split=i, **mask.role.value_counts().to_dict()))
    details = []
    outer = data.mask.loc[data.mask.role.eq('TRAIN')]
    outer_pixels = int(outer.pixel_id.nunique())
    outer_rows = len(outer)
    for i, mask in enumerate(masks, 1):
        held = mask.loc[mask.role.eq('VALIDATION')]
        details.append(dict(split=i, outer_train_pixels=outer_pixels,
            validation_pixels=int(held.pixel_id.nunique()),
            validation_fraction_pixels=float(held.pixel_id.nunique()/outer_pixels) if outer_pixels else 0.,
            validation_fraction_rows=float(len(held)/outer_rows) if outer_rows else 0.,
            train_pixels_before_subsampling=int(mask.loc[mask.role.eq('TRAIN'),'pixel_id'].nunique()),
            buffer_pixels=int(mask.loc[mask.role.eq('CV_BUFFER'),'pixel_id'].nunique())))
    write_json(marker, dict(definition=definition, hashes=hashes, counts=counts, details=details))
    return [folder / name for name in hashes]
