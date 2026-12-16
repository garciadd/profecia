"""Prepare inputs, load a final model, estimate and save as separate steps."""
from pathlib import Path
import copy
import json
import os
import warnings
import numpy as np
import pandas as pd
from profecia.data.master import write_json,sha256_file
from profecia.configuration import load_paths_config
from profecia.data.layout import project_directory
from profecia.splitting.dataset import ExperimentData,verify_splits



def load_inference_config(path):
    """Read only dataset/evaluation selections from the existing evaluation.toml."""
    import tomllib
    from profecia.configuration import resolve_reference as _absolute, load_paths_config
    path=Path(path).expanduser().resolve();raw=tomllib.loads(path.read_text())
    dataset=raw['dataset'];opts=raw['evaluation']
    catalog=_absolute(dataset.get('paths_config','paths.toml'),path.parent)
    roots=load_paths_config(catalog)['paths']
    master=_absolute(dataset['master_dir'],Path(roots['processed_base_dir']))
    def model_paths(models):
        return {key:str(_absolute(value,path.parent)) for key,value in models.items()}
    def target_config(target):
        return dict(split_name=target['split_name'],cases=target.get('cases',[]),
            models=model_paths(target.get('models',{})),
            case_models={case:model_paths(models) for case,models in target.get('case_models',{}).items()})
    if 'targets' in opts:
        if 'split_name' in opts or 'cases' in opts or 'case_models' in opts:
            raise ValueError('Use evaluation.targets OR split_name/cases/case_models, not both')
        targets=[target_config(target) for target in opts['targets']]
    else:
        targets=[target_config(opts)]
    result=dict(master_dir=str(master),paths_config=str(catalog),targets=targets,
        name=opts.get('name','prediction_v1'),role=opts.get('role','TEST'),device=opts.get('device','cpu'),
        batch_size=opts.get('batch_size',512),models=model_paths(opts.get('models',{})))
    # Preserve the original single-split public fields for existing callers.
    if 'targets' not in opts:
        result.update(split_root=str(master/'splits'/opts['split_name']),
            cases=opts.get('cases',[]),case_models=targets[0]['case_models'])
    return result

def prepare_prediction(master_dir, split_name, case, model_dir, *, name='prediction_v1',
                       role='TEST', device='cpu', batch_size=512, paths_config=None, model_label=None):
    """Prepare one model/case. Mode and family are read from saved metadata."""
    from profecia.storage.workspace import storage_options,workspace_lock,stage_project,copy_inputs
    import tomllib
    master=project_directory(master_dir).resolve();split=master/'splits'/split_name
    model=Path(model_dir).expanduser().resolve()
    model_folder=model/'model' if (model/'model').is_dir() else model
    description=json.loads((model_folder/'model.json').read_text())
    family=description['name'];metadata=verify_splits(split)
    label=family if model_label is None else model_label
    if not isinstance(label,str) or not label or label in ('.','..') or Path(label).name!=label:
        raise ValueError('Model label must be a simple folder name')
    if case not in metadata['cases']:raise ValueError(f'Unknown case {case}; available: {metadata["cases"]}')
    if not name or Path(name).name!=name:raise ValueError('Prediction name must be a simple folder name')
    if role not in ['TEST','TRAIN','BUFFER','EXCLUDED']:raise ValueError('Unknown partition role')
    if device not in ['cpu','cuda','auto']:raise ValueError('device: cpu/cuda/auto')
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:raise ValueError('batch_size must be positive')
    weights=model_folder/('model.pt' if (model_folder/'model.pt').is_file() else 'model.joblib')
    identity=dict(split_id=metadata['split_id'],case=case,role=role,model_directory=str(model),
                  model_description=description,weights=sha256_file(weights),
                  scaler=sha256_file(model_folder/'scaler.joblib'))
    output=master/'predictions'/split_name/case/label/name
    existing=output/'prediction.json'
    if existing.is_file():
        previous=json.loads(existing.read_text())
        if previous['identity']!=identity:raise ValueError('Prediction name already refers to another model/partition; choose another name')
        if not (output/'predictions.parquet').is_file():raise FileNotFoundError('Prediction metadata exists but its table is missing')
        return dict(saved=True,output=output,metadata=previous,identity=identity)
    storage=dict(use_tmp_storage=False,tmp_storage=str(master/'.inference_work'))
    if paths_config:
        path=Path(paths_config).expanduser().resolve();roots=load_paths_config(path)['paths']
        storage=storage_options(roots)
        # Independent lock/workspace from training, without changing paths.toml.
        storage['tmp_storage']=str(Path(storage['tmp_storage'])/'inference')
    cfg=dict(master_dir=str(master),dataset=metadata['definition']['support'],
        split=metadata['definition']['split'],storage=storage)
    working=copy.deepcopy(cfg);working_split=split;working_model=model_folder
    with workspace_lock(cfg) as local:
        if local is not None:
            stage_project(cfg,local,split)
            working['master_dir']=str(local);working['storage']['use_tmp_storage']=False
            working_split=local/split.relative_to(master)
            destination=local/'loaded_models'/sha256_file(model_folder/'model.json')[:16]/identity['weights'][:16]
            copy_inputs(model_folder,destination);working_model=destination
    data=ExperimentData(working,working_split,case)
    rows=data.rows(role).reset_index(drop=True)
    if rows.empty:raise ValueError(f'No {role} observations in {case}')
    if description['target']!=data.target:raise ValueError('Model and table have different targets')
    missing=set(description['features'])-set(data.frame)
    if missing:raise ValueError(f'Missing predictors: {sorted(missing)}')
    meta_path=model/'metadata.json' if (model/'model').is_dir() else model.parent/'metadata.json'
    train_ids=model/'training_ids.parquet' if (model/'model').is_dir() else model.parent/'training_ids.parquet'
    original_master=str(master)
    if meta_path.is_file():original_master=json.loads(meta_path.read_text()).get('configuration',{}).get('master_dir',str(master))
    overlap=None
    if train_ids.is_file():
        ids=pd.read_parquet(train_ids,columns=['sample_id']).sample_id
        overlap=int(rows.sample_id.isin(ids).sum())
        if overlap:warnings.warn(f'{overlap} targets participated in training: not an independent test',RuntimeWarning)
    metadata=dict(identity=identity,master_directory=str(master),split_directory=str(split),
        mode=metadata['definition']['split']['mode'],case=case,model=family,model_label=label,target=data.target,
        model_directory=str(model),training_ids_file=str(train_ids) if train_ids.is_file() else None,
        training_master=original_master,training_overlap=overlap,role=role,device=device,batch_size=batch_size,
        observations=len(rows),pixels=int(rows.pixel_id.nunique()),
        prediction_file='predictions.parquet')
    return dict(saved=False,output=output,metadata=metadata,identity=identity,data=data,rows=rows,
                working_model=working_model,config=cfg,training_ids=ids.to_numpy() if train_ids.is_file() else None)


def load_prediction_model(prepared):
    if prepared['saved']:return None
    from profecia.training.inputs import load_fitted
    device=prepared['metadata']['device']
    if device=='auto':
        try:
            import torch
            device='cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:device='cpu'
    return load_fitted(prepared['working_model'],device)


def estimate(prepared, fitted):
    """No fitting, metrics, bootstrap, distances or plotting."""
    if prepared['saved']:return pd.read_parquet(prepared['output']/'predictions.parquet')
    data=prepared['data'];rows=prepared['rows'];meta=prepared['metadata']
    if fitted.name != meta['model'] or fitted.target != meta['target']:
        raise ValueError('Loaded model differs from the prepared prediction request')
    prediction=fitted.predict(rows,data.frame,meta['batch_size'])
    meta['effective_device']=getattr(fitted,'device','cpu')
    if len(prediction)!=len(rows):raise ValueError('Prediction length differs from target rows')
    fields=['sample_id','pixel_id','time','year','month','latitude','longitude','landcover','macroclimate',
            'landcover_name','macroclimate_name']
    table=rows[[c for c in fields if c in rows]].copy()
    table['region_id']=rows.sample_id.map(data.mask.set_index('sample_id').region_id)
    table['observed']=rows[data.target].to_numpy();table['prediction']=prediction
    table['model']=meta.get('model_label',meta['model']);table['case']=meta['case']
    table['data_origin']='model'
    return table


def save_prediction(prepared, table):
    from profecia.storage.workspace import workspace_lock,publish,atomic_json
    if prepared['saved']:return prepared['output']
    target=prepared['output'];cfg=prepared['config'];master=Path(prepared['metadata']['master_directory'])
    with workspace_lock(cfg) as local:
        output=local/target.relative_to(master) if local is not None else target
        output.mkdir(parents=True,exist_ok=True)
        temporary=output/'.predictions.tmp.parquet';table.to_parquet(temporary,index=False)
        os.replace(temporary,output/'predictions.parquet')
        meta=dict(prepared['metadata'],available_predictions=int(np.isfinite(table.prediction).sum()))
        from .context import build_context, FIELDS
        observed=prepared['data'].frame
        observed=observed[[c for c in FIELDS+[meta['target']] if c in observed]].rename(columns={meta['target']:'observed'})
        build_context(target,meta,observed=observed,ids=prepared.get('training_ids'),
            pixels=table.pixel_id.unique(),evaluated_ids=table.sample_id.to_numpy(),work=local)
        write_json(output/'prediction.json',meta)
        if local is not None:
            # Completion metadata is published only after the table/histories.
            (output/'prediction.json').rename(output/'.prediction.pending.json')
            try:
                publish(output,target,local,master)
                atomic_json(target/'prediction.json',meta)
            finally:
                (output/'.prediction.pending.json').rename(output/'prediction.json')
    return target
