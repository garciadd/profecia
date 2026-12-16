"""Package observed context for later analysis, without weights or metrics."""
from profecia.configuration import load_paths_config

from pathlib import Path
import hashlib
import json
import os
import uuid
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from profecia.data.layout import processed_directory
from profecia.storage.workspace import copy_file, atomic_json

FIELDS=['sample_id','pixel_id','time','year','month','latitude','longitude','landcover','macroclimate',
        'landcover_name','macroclimate_name']


def _digest(values):
    return hashlib.sha256(np.sort(np.asarray(values,dtype='int64')).tobytes()).hexdigest()


def _read_observed(master, target):
    file=processed_directory(master)/'master_table.parquet'
    available=pq.read_schema(file).names
    fields=[key for key in FIELDS+[target] if key in available]
    return pd.read_parquet(file,columns=fields).rename(columns={target:'observed'})


def context_metadata(path):
    metadata=pq.read_schema(path).metadata or {}
    value=metadata.get(b'profecia_context')
    return json.loads(value) if value else None


def context_path(folder, info=None):
    folder=Path(folder)
    if info is None:info=json.loads((folder/'prediction.json').read_text())
    value=info.get('context_file')
    return (folder/value).resolve() if value else None


def cached_parquet(path, work=None):
    """Copy only the requested small input to local storage, not a whole project."""
    path=Path(path)
    if work is not None:
        cached=Path(work)/'inputs'/hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]/path.name
        current=path.stat()
        if not cached.exists() or (cached.stat().st_size,cached.stat().st_mtime_ns)!=(current.st_size,current.st_mtime_ns):
            copy_file(path,cached)
        path=cached
    return pd.read_parquet(path)


def build_context(folder, info, *, observed=None, train_observed=None, ids=None, pixels=None,
                  evaluated_ids=None, work=None):
    """Share only when original masters, exact TRAIN IDs and evaluated IDs match."""
    folder=Path(folder).resolve()
    existing=context_path(folder,info)
    if existing is not None and existing.is_file() and context_metadata(existing):return existing
    master=Path(info['master_directory']).resolve()
    train_master=Path(info.get('training_master',master)).resolve()
    if pixels is None or evaluated_ids is None:
        target=cached_parquet(folder/'predictions.parquet',work)
        pixels=target.pixel_id.unique();evaluated_ids=target.sample_id.to_numpy()
    train_available=False
    if ids is None:
        source=info.get('training_ids_file')
        if source and Path(source).is_file():
            ids=cached_parquet(source,work).sample_id.to_numpy();train_available=True
        else:ids=np.array([],dtype='int64')
    else:
        ids=np.asarray(ids,dtype='int64');train_available=True
    definition=dict(master=str(master),training_master=str(train_master),target=info['target'],
        train_ids=_digest(ids),target_pixels=_digest(pixels),evaluated_ids=_digest(evaluated_ids),
        train_ids_available=train_available)
    parent=folder.parents[1]  # <split>/<case>; shared by model/estimate directories.
    candidates=[parent/'context.parquet',*sorted(parent.glob('context_[0-9]*.parquet'))]
    for candidate in candidates:
        if candidate.is_file():
            meta=context_metadata(candidate)
            if meta and meta.get('definition')==definition:
                info['context_file']=os.path.relpath(candidate,folder)
                return candidate
    destination=parent/'context.parquet'
    index=2
    while destination.exists():
        destination=parent/f'context_{index:02d}.parquet';index+=1
    if observed is None:observed=_read_observed(master,info['target'])
    selected=observed[observed.pixel_id.isin(pixels)].copy()
    selected['is_target_pixel']=True
    selected['is_evaluated']=selected.sample_id.isin(evaluated_ids)
    if train_master==master:
        keep=observed.sample_id.isin(ids) | observed.pixel_id.isin(pixels)
        context=observed.loc[keep].copy()
        context['is_train']=context.sample_id.isin(ids)
        context['is_target_pixel']=context.pixel_id.isin(pixels)
        context['is_evaluated']=context.sample_id.isin(evaluated_ids)
    else:
        if train_observed is None and len(ids):train_observed=_read_observed(train_master,info['target'])
        training=train_observed[train_observed.sample_id.isin(ids)].copy() if len(ids) else observed.iloc[:0].copy()
        training['is_train']=True;training['is_target_pixel']=False;training['is_evaluated']=False
        selected['is_train']=False
        context=pd.concat([training,selected],ignore_index=True)
    classes=json.loads((processed_directory(master)/'metadata.json').read_text()).get('configuration',{}).get('classes',{})
    summary=dict(definition=definition,classes=classes,training_rows=int(context.is_train.sum()),
        requested_train_rows=len(ids),target_context_rows=int(context.is_target_pixel.sum()))
    table=pa.Table.from_pandas(context,preserve_index=False)
    metadata=dict(table.schema.metadata or {});metadata[b'profecia_context']=json.dumps(summary).encode()
    table=table.replace_schema_metadata(metadata)
    temporary=(Path(work)/'context_build' if work else parent)/('.context-'+uuid.uuid4().hex+'.parquet')
    temporary.parent.mkdir(parents=True,exist_ok=True)
    try:
        pq.write_table(table,temporary,compression='zstd')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if work:copy_file(temporary,destination)
        else:os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
    info['context_file']=os.path.relpath(destination,folder)
    return destination


def prepare_prediction_contexts(prediction_dirs, *, storage=None, paths_config=None, verbose=True):
    """Upgrade existing estimates once; never import a model loader or rerun inference."""
    from profecia.storage.workspace import workspace_lock
    if storage is None and paths_config:
        import tomllib
        from profecia.storage.workspace import storage_options
        path=Path(paths_config).expanduser().resolve();roots=load_paths_config(path)['paths']
        storage=storage_options(roots)
        storage['tmp_storage']=str(Path(storage['tmp_storage'])/'analysis_context')
    frames={};rows=[]
    for value in prediction_dirs:
        folder=Path(value).expanduser().resolve();info=json.loads((folder/'prediction.json').read_text())
        file=context_path(folder,info)
        if file is not None and file.is_file():
            rows.append(dict(prediction=str(folder),context=str(file),status='reused'));continue
        cfg=dict(master_dir=info['master_directory'],storage=storage or {'use_tmp_storage':False})
        with workspace_lock(cfg) as local:
            if verbose:print('Preparing observed context:',info['case'],info.get('model_label',info['model']),flush=True)
            key=(info['master_directory'],info['target'])
            if key not in frames:frames[key]=_read_observed(*key)
            file=build_context(folder,info,observed=frames[key],work=local)
            atomic_json(folder/'prediction.json',info)
        rows.append(dict(prediction=str(folder),context=str(file),status='prepared'))
    return pd.DataFrame(rows)
