"""Explicit model/split evaluation, with optional cached predictions and no fitting."""
from pathlib import Path
import copy
import json
import warnings
import numpy as np
import pandas as pd
from profecia.data.master import write_json
from profecia.data.layout import project_directory,processed_directory
from profecia.splitting.dataset import ExperimentData,verify_splits
from .metrics import metrics,grouped,per_pixel,baselines,distance_to_train,block_bootstrap


class EvaluationSession:
    def __init__(self,config):
        self.config=config
        self.split_root=Path(config['split_root']);self.split=verify_splits(self.split_root)
        self.cases=config['cases'] or self.split['cases']
        if set(self.cases)-set(self.split['cases']):raise ValueError('Unknown evaluation case')
        self.models=list(dict.fromkeys([*config['models'],*[name for values in config.get('case_models',{}).values() for name in values]]))
        if config['prediction_dir']:
            self.prediction_dir=Path(config['prediction_dir'])
            info=json.loads((self.prediction_dir/'metadata.json').read_text())
            self.models=info['models']
            if info['split_id']!=self.split['split_id']:raise ValueError('Cached predictions belong to another split')
        self.data_config=dict(master_dir=config['master_dir'],dataset=self.split['definition']['support'],
            split=self.split['definition']['split'],storage=config['storage'])
        self.source='CACHED PREDICTIONS' if config['prediction_dir'] else 'MODEL PREDICTIONS'
        self.cache={}

    def model_directory(self,case,model):
        return self.config.get('case_models',{}).get(case,{}).get(model,self.config['models'].get(model))

    def models_for_case(self,case):
        if self.config['prediction_dir']:return self.models
        return list(dict.fromkeys([*self.config['models'],*self.config.get('case_models',{}).get(case,{})]))

    def inventory(self):
        rows=[]
        for case in self.cases:
            info=json.loads((self.split_root/self.split['case_metadata'][case]).read_text())
            target=next((x for x in info['counts'] if x['role']==self.config['role']),{})
            for model in self.models_for_case(case):
                rows.append(dict(case=case,model=model,source=self.source,
                    model_directory=self.model_directory(case,model) or 'cached predictions',
                    period=str(info['parameters'].get('test_period','all selected dates')),
                    observations=target.get('observations'),pixels=target.get('pixels')))
        return pd.DataFrame(rows)

    def predict(self,case,model):
        from profecia.storage.workspace import workspace_lock,stage_project,publish,copy_inputs
        primary=project_directory(self.config['master_dir'])
        target=primary/'predictions'/self.split_root.name/case/model/self.config['name']
        # An explicit name is fixed to a concrete source, not silently reused after a model changes.
        identity=dict(split_id=self.split['split_id'],case=case,model=model,role=self.config['role'],
            model_directory=self.model_directory(case,model),prediction_dir=self.config['prediction_dir'],
            analysis={k:v for k,v in self.config['analysis'].items() if k not in ['map_dates','region_min_pixels']})
        model_dir=self.model_directory(case,model)
        if not model_dir and not self.config['prediction_dir']:raise ValueError(f'No final model selected for {case}/{model}')
        if model_dir:
            from profecia.data.master import sha256_file
            folder=Path(model_dir);info_path=folder/'model'/'model.json' if (folder/'model').is_dir() else folder/'model.json'
            identity['model_description']=json.loads(info_path.read_text())
            weights=info_path.parent/('model.pt' if (info_path.parent/'model.pt').exists() else 'model.joblib')
            identity['weights']=sha256_file(weights)
        if (target/'evaluation.json').is_file():
            old=json.loads((target/'evaluation.json').read_text())
            if old['identity']!=identity:raise ValueError('Evaluation name already contains another model/source; use another evaluation.name')
            return target
        with workspace_lock(self.data_config) as local:
            working_cfg=copy.deepcopy(self.data_config);split_root=self.split_root;working_model=model_dir
            if local is not None:
                stage_project(self.data_config,local,self.split_root)
                split_root=local/self.split_root.relative_to(primary)
                working_cfg['master_dir']=str(local);working_cfg['storage']['use_tmp_storage']=False
                if model_dir:working_model=str(stage_project(self.data_config,local,self.split_root,model_dir))
                output=local/target.relative_to(primary)
            else:output=target
            output.mkdir(parents=True,exist_ok=True)
            data=ExperimentData(working_cfg,split_root,case)
            rows=data.rows(self.config['role']).reset_index(drop=True)
            rows['observed']=rows[data.target]
            rows['region_id']=rows.sample_id.map(data.mask.set_index('sample_id').region_id)
            source_train=None;overlap=None;training_origin='unknown'
            if self.config['prediction_dir']:
                pred=pd.read_parquet(self.prediction_dir/case/(model+'.parquet'))
                if pred.sample_id.duplicated().any():raise ValueError('Duplicate prediction IDs')
                rows=rows.merge(pred[['sample_id','prediction']],on='sample_id',how='left',validate='one_to_one')
                ids_file=self.prediction_dir/case/'training_ids.parquet'
                ids=pd.read_parquet(ids_file).sample_id if ids_file.is_file() else None
                training_origin='cached prediction TRAIN IDs'
            else:
                from profecia.training.inputs import load_fitted
                folder=Path(working_model);model_folder=folder/'model' if (folder/'model').is_dir() else folder
                ids_file=folder/'training_ids.parquet' if (folder/'model').is_dir() else folder.parent/'training_ids.parquet'
                ids=pd.read_parquet(ids_file).sample_id if ids_file.is_file() else None
                device=self.config['device']
                if device=='auto':
                    try:
                        import torch
                        device='cuda' if torch.cuda.is_available() else 'cpu'
                    except ImportError:device='cpu'
                fitted=load_fitted(model_folder,device)
                if fitted.target != data.target:raise ValueError(f'Model target {fitted.target} differs from table target {data.target}')
                missing=set(fitted.features)-set(data.frame)
                if missing:raise ValueError(f'Missing model predictors: {sorted(missing)}')
                rows['prediction']=fitted.predict(rows,data.frame,self.config['batch_size'])
                training_origin=str(model_dir)
                del fitted
            if ids is not None:
                overlap=int(rows.sample_id.isin(ids).sum())
                source=data.frame
                if model_dir:
                    metadata_path=(Path(model_dir)/'metadata.json')
                    if metadata_path.is_file():
                        original=json.loads(metadata_path.read_text()).get('configuration',{}).get('master_dir')
                        if original and Path(original).exists() and project_directory(original)!=primary:
                            source=pd.read_parquet(processed_directory(original)/'master_table.parquet')
                source_train=source[source.sample_id.isin(ids)].copy()
                if len(source_train)<len(set(ids)):
                    warnings.warn('Some model TRAIN observations unavailable; distances/baselines are incomplete',RuntimeWarning)
                source_train['observed']=source_train[data.target]
                if overlap:warnings.warn(f'{overlap} evaluated observations participated in model training; prediction allowed, not an independent test',RuntimeWarning)
            if source_train is None:
                source_train=pd.DataFrame(columns=['pixel_id','latitude','longitude','time','observed','landcover','macroclimate'])
                warnings.warn('Model training IDs unavailable: actual TRAIN distance and TRAIN baselines omitted',RuntimeWarning)
            self._write(data,rows,source_train,output,identity,training_origin,overlap)
            if local is not None:
                from profecia.storage.workspace import copy_file
                context=output.parents[1]/'_context'/(case+'.parquet')
                remote_context=primary/context.relative_to(local)
                if not remote_context.exists():copy_file(context,remote_context)
                publish(output,target,local,primary)
        return target

    def _write(self,data,rows,train,output,identity,training_origin,overlap):
        opts=self.config['analysis'];side=opts['region_block_side_pixels']
        rows['analysis_region']=(rows.pixel_id//720//side)*(720//side+1)+rows.pixel_id%720//side
        rows['residual']=rows.prediction-rows.observed
        enabled=opts.get('distance_enabled')
        if enabled is None:enabled=data.split_meta['definition']['split']['mode'] in ['s-gap','continents','coordinates']
        if enabled:
            distance=distance_to_train(rows,train)
        else:
            distance=rows[['pixel_id']].drop_duplicates().copy()
            distance['distance_train_km']=np.nan;distance['grid_steps_to_train']=np.nan
        rows=rows.merge(distance[['pixel_id','distance_train_km','grid_steps_to_train']],on='pixel_id',validate='many_to_one')
        training_variability=train.groupby('pixel_id')['observed'].std(ddof=0)
        rows['train_observed_sd']=rows.pixel_id.map(training_variability)
        cache=self.config.get('reference_cache');cache_key=self.config.get('reference_key')
        if cache is not None and cache_key in cache:
            saved=cache[cache_key].reindex(rows.sample_id)
            reference={name:saved[name].to_numpy() for name in saved}
        else:
            reference=baselines(train,rows)
            if cache is not None:
                cache[cache_key]=pd.DataFrame(reference,index=pd.Index(rows.sample_id,name='sample_id'))
        if data.split_meta['definition']['split']['mode'] in ['s-gap','continents','coordinates'] and reference:
            reference={'ecological_train_mean':reference['train_mean']}
        for name,values in reference.items():rows['baseline_'+name]=values
        weighted=opts['area_weighted']
        stored=['sample_id','pixel_id','time','year','month','latitude','longitude','landcover','macroclimate',
            'landcover_name','macroclimate_name','region_id','analysis_region','observed','prediction','residual',
            'distance_train_km','grid_steps_to_train','train_observed_sd']
        stored=[c for c in stored if c in rows]+[c for c in rows if c.startswith('baseline_')]
        if self.config.get('colocated_analysis'):
            # Keep raw inference immutable; store only derived columns keyed by sample ID.
            derived=['sample_id','analysis_region','residual','distance_train_km',
                     'grid_steps_to_train','train_observed_sd']
            derived += [c for c in rows if c.startswith('baseline_')]
            rows[derived].to_parquet(output/'diagnostics.parquet',index=False)
        else:
            rows[stored].assign(data_origin='model',model=identity['model'],case=data.case).to_parquet(output/'predictions.parquet',index=False)
        tables=output/'tables';tables.mkdir(exist_ok=True)
        def save_table(frame,name):
            frame.assign(data_origin='model',model=identity['model'],case=data.case).to_csv(tables/name,index=False)
        save_table(pd.DataFrame([metrics(rows,weighted)]),'global.csv')
        save_table(grouped(rows,'time',weighted),'by_date.csv')
        pixel=per_pixel(rows);save_table(pixel,'by_pixel.csv')
        region=grouped(rows,'analysis_region',weighted)
        region=region.merge(rows.groupby('analysis_region')[['latitude','longitude']].mean().reset_index(),on='analysis_region')
        save_table(region,'by_region.csv')
        save_table(grouped(rows,'region_id',weighted),'by_gap.csv')
        for field in ['landcover','macroclimate']:
            table=grouped(rows,field,weighted)
            labels=data.master['configuration'].get('classes',{}).get('climate' if field=='macroclimate' else field,{})
            table['label']=table[field].map(lambda v:labels.get(str(int(v)),str(v)) if pd.notna(v) else 'Unknown')
            save_table(table,'by_'+field+'.csv')
        b=[]
        for name in reference:
            b.append(dict(baseline=name,**metrics(rows.assign(prediction=rows['baseline_'+name]),weighted)))
        save_table(pd.DataFrame(b),'baselines.csv')
        uncertainty=[block_bootstrap(rows,k,opts['bootstrap_repeats'],opts['bootstrap_block_side_pixels'],opts['seed'],weighted) for k in ['mae','rmse','bias']]
        save_table(pd.DataFrame(uncertainty),'uncertainty.csv')
        if rows.distance_train_km.notna().any():
            rows['distance_band_km']=np.floor(rows.distance_train_km/opts['distance_band_km'])*opts['distance_band_km']
            bands=[]
            for band,g in rows.groupby('distance_band_km'):
                ci=block_bootstrap(g,'mae',opts['bootstrap_repeats'],opts['bootstrap_block_side_pixels'],opts['seed'],weighted)
                bands.append(dict(band_start_km=band,**metrics(g,weighted),lower=ci['lower'],upper=ci['upper'],blocks=ci['blocks']))
            save_table(pd.DataFrame(bands),'by_distance.csv')
        observed_context_file=self.config.get('observed_context_file')
        if not observed_context_file:
            pixels=rows.pixel_id.unique()
            history=data.frame[data.frame.pixel_id.isin(pixels)][['sample_id','pixel_id','time','year',data.target,'latitude','longitude']].copy()
            history=history.rename(columns={data.target:'observed'})
            history['analysis_region']=(history.pixel_id//720//side)*(720//side+1)+history.pixel_id%720//side
            context=output/'observed_context.parquet' if self.config.get('colocated_analysis') else output.parents[1]/'_context'/(data.case+'.parquet')
            if self.config.get('colocated_analysis') or not context.exists():
                context.parent.mkdir(exist_ok=True,parents=True)
                history.to_parquet(context,index=False)
            observed_context_file='observed_context.parquet' if self.config.get('colocated_analysis') else '../../_context/'+data.case+'.parquet'
        write_json(output/'evaluation.json',dict(identity=identity,source=self.source,
            mode=data.split_meta['definition']['split']['mode'],case=data.case,target=data.target,
            observed_context_file=observed_context_file,master_directory=self.config['master_dir'],
            training_origin=training_origin,training_overlap=overlap,training_rows_available=len(train),
            distance_definition='great-circle distance to actual available model TRAIN pixel centers; grid steps use periodic 8-neighbor geometric distance, not land paths',
            uncertainty='fixed model/years; spatial block resampling, not prediction intervals',
            region_definition=f'Native-grid blocks of {side} x {side} cells; diagnostic regions, not split gaps',
            analysis=opts,distance_enabled=bool(enabled),residual_definition='prediction - observed'))

    def load(self,case,model):
        path=self.predict(case,model)
        return path,pd.read_parquet(path/'predictions.parquet')

    def compare(self):
        rows=[];supports={}
        for model in self.models:
            sets=[]
            for case in self.cases:
                folder=project_directory(self.config['master_dir'])/'predictions'/self.split_root.name/case/model/self.config['name']
                if not (folder/'evaluation.json').exists():continue
                f=pd.read_parquet(folder/'predictions.parquet')
                sets.append(set(f.sample_id))
            supports[model]=set.intersection(*sets) if sets else set()
        for case in self.cases:
            for model in self.models:
                folder=project_directory(self.config['master_dir'])/'predictions'/self.split_root.name/case/model/self.config['name']
                if not (folder/'evaluation.json').exists():continue
                f=pd.read_parquet(folder/'predictions.parquet')
                common=f[f.sample_id.isin(supports[model])]
                info=json.loads((self.split_root/self.split['case_metadata'][case]).read_text())
                size=next((v for k,v in info['parameters'].items() if k in ['years','test_years','pixels_per_gap']),np.nan)
                rows.append(dict(case=case,model=model,size=size,**metrics(f,self.config['analysis']['area_weighted']),
                    common_mae=metrics(common,self.config['analysis']['area_weighted'])['mae'],common_n=len(common)))
        return pd.DataFrame(rows)
