"""Explicit search planning, validation, selection and final fitting."""
from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.model_selection import ParameterSampler, ParameterGrid

from profecia.data.master import write_json, sha256_file
from profecia.models.registry import options, build
from profecia.splitting.dataset import ExperimentData, verify_splits, training_case
from profecia.splitting.validation import prepare_validations
from .config import digest, NEURAL
from profecia.data.layout import project_directory


def run_directory(config, split_root, case):
    case = training_case(split_root, case)
    split = verify_splits(split_root, config)
    cv = {k: v for k, v in config["cv"].items() if k not in ["search_space", "n_jobs", "verbose", "models", "cases", "split_name", "name"]}
    if cv["enabled"]:
        cv["search_space"] = config["cv"]["search_space"][config["model"]["name"]]
    else:
        cv = {"enabled": False}
    model_definition=copy.deepcopy(config["model"])
    if config.get("stage")=="training":
        cv={"enabled":False}  # Search budget is not a final-fit parameter.
    if config.get("external_selection"):
        model_definition["params"]=config["external_selection"]["params"]
    definition = dict(schema="PROFECIA_TRAIN_1", split_id=split["split_id"], case=case,
                      model=model_definition, validation=config["validation"], cv=cv)
    if config.get("external_selection"):
        definition["external_selection"] = config["external_selection"]
    if config.get("training") and config.get("stage") == "training":
        definition["training_name"] = config["training"].get("name","final_v1")
    run_id = digest(definition)
    base = project_directory(config["master_dir"]) / "models" / config["output_name"]
    if config.get("stage") == "training":base = base / config.get("training",{}).get("name","final_v1")
    root = base / case / config["model"]["name"] / run_id[:16]
    return root, run_id, definition


def search_directory(config, split_root, case):
    case = training_case(split_root, case)
    _, run_id, _ = run_directory(config, split_root, case)
    return project_directory(config["master_dir"]) / "cv" / config["output_name"] / case / config["model"]["name"] / run_id[:16]


def _job(config, split_root, case, root, run_id, params, label, validation=None, fraction=1., save_model=False, subdir="final", validation_checksum=None):
    checksum = validation_checksum if validation_checksum is not None else sha256_file(validation) if validation else None
    identity = digest(dict(run_id=run_id, params=params, validation=checksum,
                           fraction=fraction, subdir=subdir))
    return dict(job_id=identity, run_id=run_id,
                config=config, split_root=str(split_root), case=case,
                params=params, validation=str(validation) if validation else None,
                validation_sha256=checksum,
                fraction=fraction, save_model=save_model,
                directory=str(root / subdir), label=label)


def plan_search(config, split_root, case):
    case = training_case(split_root, case)
    if not config["cv"]["enabled"]:
        raise ValueError("cv.enabled=false; use train_final for final fitting")
    data = ExperimentData(config, split_root, case)
    root, run_id, definition = run_directory(config, split_root, case)
    root = search_directory(config, split_root, case)
    root.mkdir(parents=True, exist_ok=True)
    model = config["model"]["name"]
    space = config["cv"]["search_space"][model]
    if any(not isinstance(v, list) or not v for v in space.values()):
        raise ValueError("Each hyperparameter requires a nonempty candidate list")
    count = min(config["cv"]["n_iter"], len(ParameterGrid(space)))
    sampled = list(ParameterSampler(space, n_iter=count, random_state=config["model"]["seed"]))
    candidates = [options(model, {**config["model"]["params"], **p}) for p in sampled]
    for candidate in candidates:
        # Validate architectures before launching expensive jobs.
        build(model, len(data.features) + (model in NEURAL and model != "MLP"), candidate, config["model"]["seed"])
    masks = prepare_validations(data, cv=True)
    project = project_directory(config["master_dir"])
    plan = dict(run_id=run_id, definition=definition, candidates=candidates,
                validation_files=[str(p.relative_to(project)) for p in masks],
                validation_hashes={str(p.relative_to(project)): sha256_file(p) for p in masks})
    marker = root / "search.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if old["definition"] != definition or old["candidates"] != candidates:
            raise ValueError("Search directory already records different settings")
    else:
        write_json(marker, plan)
    cv_meta_file = root / "metadata.json"
    if not cv_meta_file.exists():
        write_json(cv_meta_file, dict(schema="PROFECIA_CV_1", run_id=run_id,
                  created_utc=datetime.now(timezone.utc).isoformat(), definition=definition,
                  candidate_count=len(candidates), n_splits=len(masks), fits=len(candidates) * len(masks),
                  validation_files=plan["validation_hashes"], search_file="search.json"))
    write_json(root / "configuration.json", config)
    return root, pd.DataFrame([dict(candidate=i, **p) for i, p in enumerate(candidates)])


def search_jobs(config, split_root, case):
    case = training_case(split_root, case)
    root, _ = plan_search(config, split_root, case)
    plan = json.loads((root / "search.json").read_text())
    return [_job(config, split_root, case, root, plan["run_id"], params,
                 f"{case} · {config['model']['name']} · candidato {i} · CV {j}",
                 validation=project_directory(config["master_dir"]) / mask, fraction=config["cv"]["train_fraction"],
                 subdir=f"candidate_{i:03d}/fold_{j:02d}", validation_checksum=plan["validation_hashes"][mask])
            for i, params in enumerate(plan["candidates"]) for j, mask in enumerate(plan["validation_files"], 1)]


def select_best(config, split_root, case):
    case = training_case(split_root, case)
    root, run_id, _ = run_directory(config, split_root, case)
    root = search_directory(config, split_root, case)
    plan = json.loads((root / "search.json").read_text())
    score = config["cv"]["scoring"]
    ranking = []
    detail = {}
    for i, params in enumerate(plan["candidates"]):
        results = []
        for j in range(1, len(plan["validation_files"]) + 1):
            path = root / f"candidate_{i:03d}/fold_{j:02d}/result.json"
            if not path.exists():
                raise ValueError(f"CV incompleta: falta {path}")
            r = json.loads(path.read_text())
            results.append(r)
        values = [r["validation"][score] for r in results]
        if any(v is None or not np.isfinite(v) for v in values):
            raise ValueError(f"Metric {score} undefined for candidate {i}")
        detail[i] = results
        ranking.append(dict(candidate=i, mean=float(np.mean(values)), std_between_splits=float(np.std(values, ddof=1))))
    ranking.sort(key=lambda r: (-r["mean"] if score == "r2" else r["mean"], r["candidate"]))
    winner = ranking[0]["candidate"]
    params = copy.deepcopy(plan["candidates"][winner])
    if config["model"]["name"] != "RF":
        key = "epochs" if config["model"]["name"] in NEURAL else "max_iter"
        params[key] = max(1, int(np.median([r["best_step"] for r in detail[winner]])))
    schedule_source = None
    if config["model"]["name"] in NEURAL:
        from .scheduling import scheduler_options, schedule_from_history
        if scheduler_options(params.get("scheduler"))["name"] == "plateau":
            # Use a real fold trajectory long enough for the selected duration.
            # A tie is resolved by fold number; no TEST observations are consulted.
            eligible = [(r["best_step"] - params["epochs"], j)
                        for j, r in enumerate(detail[winner], 1) if r["best_step"] >= params["epochs"]]
            _, fold = min(eligible)
            relative = f"candidate_{winner:03d}/fold_{fold:02d}/history.csv"
            params["lr_schedule"] = schedule_from_history(pd.read_csv(root / relative), params["epochs"])
            schedule_source = dict(fold=fold, history_file=relative,
                method="real fold with best_step nearest to and not below selected epochs; ties use fold number")
    selected = dict(run_id=run_id, candidate=winner, params=params, scoring=score, ranking=ranking,
                    method="CV; final iterations/epochs are median best validation-MSE steps",
                    best_at_limit_splits=[j for j, r in enumerate(detail[winner], 1) if r["best_at_limit"]])
    monitor = params.get("monitor", "mse")
    if monitor != "mse":
        selected["method"] = f"CV; final iterations/epochs are median best validation-{monitor.upper()} steps"
    if schedule_source is not None:
        selected["learning_rate_schedule_source"] = schedule_source
    write_json(root / "selection.json", selected)
    pd.DataFrame(ranking).to_csv(root / "ranking.csv", index=False)
    cv_meta = json.loads((root / "metadata.json").read_text())
    cv_meta.update(selection_file="selection.json", ranking_file="ranking.csv", best_candidate=winner,
                   selected_params=params, scoring=score, completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(root / "metadata.json", cv_meta)
    return selected


def execute_job(job):
    from .engine import fit
    config = job["config"]
    folder = Path(job["directory"])
    artifact = folder / "result.json"
    if artifact.exists():
        old = json.loads(artifact.read_text())
        if old["job_id"] != job["job_id"]:
            raise ValueError("Result belongs to another job")
        return old
    data = ExperimentData(config, job["split_root"], job["case"])
    mask = None
    if job["validation"]:
        if sha256_file(job["validation"]) != job["validation_sha256"]:
            raise ValueError("Validation changed after job preparation")
        mask = pd.read_parquet(job["validation"])
    train = data.rows("TRAIN", mask)
    if job["fraction"] < 1:
        ids = np.sort(train.pixel_id.unique())
        ids = np.random.default_rng(config["model"]["seed"]).permutation(ids)
        train = train[train.pixel_id.isin(ids[:max(1, int(np.ceil(len(ids) * job["fraction"])))])].copy()
    valid = data.rows("VALIDATION", mask) if mask is not None else None
    model, history, summary = fit(config["model"]["name"], job["params"], config["model"]["scaler"],
          config["model"]["seed"], data.features, data.target, train, data.frame, valid,
          work=folder, identity=dict(job_id=job["job_id"], master_id=data.master["dataset_id"]))
    if job["save_model"]:
        model.save(folder / "model")
        (folder / "architecture.txt").write_text(str(model.model) + (f"\nParameters: {sum(p.numel() for p in model.model.parameters())}" if model.name in NEURAL else ""))
        train[["sample_id"]].to_parquet(folder / "training_ids.parquet", index=False)
        if valid is not None:
            valid[["sample_id"]].to_parquet(folder / "validation_ids.parquet", index=False)
    result = dict(job_id=job["job_id"], model=config["model"]["name"], params=model.params,
                  backend="pytorch" if model.name in NEURAL else "scikit-learn",
                  master_id=data.master["dataset_id"], split_id=data.split_meta["split_id"],
                  features=data.features, target=data.target, scaler=config["model"]["scaler"],
                  validation_file=job["validation"], fraction=job["fraction"], **summary)
    result["effective_parameters"] = model.model.get_params() if model.name not in NEURAL else model.params
    if job["save_model"]:
        result["model_files"] = {p.name: sha256_file(p) for p in (folder / "model").iterdir()}
        project = project_directory(config["master_dir"])
        selected = folder.parent / "selection.json"
        scaler_meta = dict(requested=config["model"]["scaler"],
                           implementation=type(model.scaler).__name__ if model.scaler is not None else "none",
                           fitted_only_on_train=True, file="model/scaler.joblib")
        for key in ["mean_", "center_", "scale_"]:
            if hasattr(model.scaler, key):
                scaler_meta[key] = getattr(model.scaler, key).tolist()
        write_json(folder / "metadata.json", dict(schema="PROFECIA_MODEL_1",
             created_utc=datetime.now(timezone.utc).isoformat(), **result,
             configuration={**config,"storage":job.get("requested_storage",config.get("storage",{}))}, case=job["case"],
             split_directory=str(Path(job["split_root"]).relative_to(project)),
             scaler_details=scaler_meta,
             target_normalization=dict(method="TRAIN mean/std" if model.name in NEURAL else "none", mean=model.mean, scale=model.scale),
             selection=json.loads(selected.read_text()) if selected.exists() else None,
             training_pixels=train.pixel_id.nunique(), validation_pixels=valid.pixel_id.nunique() if valid is not None else 0,
             training_years=sorted(int(y) for y in train.year.unique()),
             validation_years=sorted(int(y) for y in valid.year.unique()) if valid is not None else [],
             training_ids_file="training_ids.parquet", validation_ids_file="validation_ids.parquet" if valid is not None else None,
             history_file="history.csv", architecture_file="architecture.txt",
             history=history.astype(object).where(pd.notna(history), None).to_dict("records"),
             test_used_during_fitting=False,
             input_policy="X known including held-out locations/dates; causal histories; missing X zero plus presence channel; no LAI context"))
    write_json(artifact, result)
    for file in [folder / "last.pt", folder / "last.joblib"]:
        file.unlink(missing_ok=True)
    return result


def train_final(config, split_root, case):
    case = training_case(split_root, case)
    config = copy.deepcopy(config)
    external = None
    if config.get("training",{}).get("parameter_source") == "cv":
        external = load_external_selection(config, split_root, case)
        config["external_selection"] = external
    from .runner import run_jobs
    root, run_id, definition = run_directory(config, split_root, case)
    root.mkdir(parents=True, exist_ok=True)
    completed = root / "final/result.json"
    if completed.is_file():
        saved = json.loads(completed.read_text())
        expected = _job(config, split_root, case, root, run_id, saved['params'],
                        'Completed final fit', save_model=True)
        if saved['job_id'] != expected['job_id']:
            raise ValueError('Completed final fit belongs to another configuration')
        if not (root/'final/metadata.json').is_file() or any(
                not (root/'final/model'/name).is_file() for name in saved.get('model_files', {})):
            raise ValueError('Completed marker has missing model files; retain local work and inspect publication')
        return root/'final'
    marker = root / "metadata.json"
    if not marker.exists():
        write_json(marker, dict(schema="PROFECIA_TRAIN_RUN_1", run_id=run_id, definition=definition,
                   final_metadata="final/metadata.json", created_utc=datetime.now(timezone.utc).isoformat()))
    if external is not None:
        params = external["params"]
        write_json(root / "selection.json", external)
        validation = None
    elif config["cv"]["enabled"] and not config.get("training"):
        marker = search_directory(config, split_root, case) / "selection.json"
        if not marker.exists():
            raise ValueError("Missing selection.json: complete CV and select_best before final training")
        selected = json.loads(marker.read_text())
        if selected["run_id"] != run_id:
            raise ValueError("Selection belongs to another configuration")
        params = selected["params"]
        write_json(root / "selection.json", selected)
        validation = None
    else:
        params = options(config["model"]["name"], config["model"]["params"])
        data = ExperimentData(config, split_root, case)
        masks = prepare_validations(data, cv=False)
        validation = masks[0] if masks else None
        del data
        if validation and config["model"]["name"] != "RF":
            probe = _job(config, split_root, case, root, run_id, params, "Epoch selection", validation, subdir="epoch_selection")
            run_jobs([probe], n_jobs=1, verbose=True)
            result = json.loads((root / "epoch_selection/result.json").read_text())
            if config["model"]["name"] != "RF":
                params["epochs" if config["model"]["name"] in NEURAL else "max_iter"] = result["best_step"]
            if config["model"]["name"] in NEURAL:
                from .scheduling import scheduler_options, schedule_from_history
                if scheduler_options(params.get("scheduler"))["name"] == "plateau":
                    params["lr_schedule"] = schedule_from_history(
                        pd.read_csv(root / "epoch_selection/history.csv"), params["epochs"])
            write_json(root / "selection.json", dict(params=params,
                method="Manual parameters; duration selected by internal validation; final fit uses all TRAIN",
                best_step=result["best_step"], validation=result.get("validation"),
                history_file="epoch_selection/history.csv"))
            validation = None
    if config["model"]["name"] == "RF":
        validation = None
    write_json(root / "configuration.json", config)
    task = _job(config, split_root, case, root, run_id, params,
                f"{case} · {config['model']['name']} · entrenamiento final", validation=validation,
                save_model=True)
    run_jobs([task], n_jobs=1, verbose=True)
    return root / "final"


def load_external_selection(config, split_root, case):
    """Use explicit selected parameters; never copy fitted CV weights."""
    import warnings
    model=config['model']['name']
    value=config['training'].get('cv_selections',{}).get(model)
    if not value:raise ValueError(f'Missing training.cv_selections.{model}')
    path=Path(value)
    if path.is_dir():path=path/'selection.json'
    record=json.loads(path.read_text())
    params=options(model,record['params'])
    search_file=path.parent/'search.json'
    provenance=dict(selection_file=str(path),params=params,source_case=None,overlap_check='unavailable')
    if search_file.is_file():
        search=json.loads(search_file.read_text());definition=search['definition']
        if definition['model']['name']!=model:raise ValueError('Selected CV belongs to another model family')
        provenance['source_case']=definition['case']
        source_root=None
        # Locate saved masks using their identity, without depending on old absolute paths.
        for marker in (project_directory(config['master_dir'])/'splits').glob('*/metadata.json'):
            info=json.loads(marker.read_text())
            if info.get('split_id')==definition['split_id']:source_root=marker.parent;break
        if source_root is not None:
            from profecia.splitting.dataset import mask_path
            source=pd.read_parquet(mask_path(source_root,definition['case']),columns=['sample_id','role'])
            data=ExperimentData(config,split_root,case)
            overlap=np.intersect1d(source.loc[source.role.eq('TRAIN'),'sample_id'],data.rows('TEST').sample_id)
            if len(overlap):raise ValueError(f'Source CV outer TRAIN overlaps {len(overlap)} target TEST records; independent selection is not guaranteed. Choose another selection or use explicit manual parameters.')
            provenance['overlap_check']='no target TEST labels in source outer TRAIN'
    if provenance['overlap_check']=='unavailable':
        warnings.warn('CV source masks not available: target-label overlap cannot be verified',RuntimeWarning)
    return provenance
