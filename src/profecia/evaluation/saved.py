"""Analyze saved predictions. Never imports a model loader or invokes inference."""
from profecia.configuration import load_paths_config

from pathlib import Path
import json
import tomllib
import warnings
import numpy as np
import pandas as pd
from profecia.data.layout import project_directory,processed_directory
from profecia.data.master import write_json
from profecia.splitting.dataset import ExperimentData,verify_splits
from .session import EvaluationSession


def load_analysis_config(pathname):
    if isinstance(pathname, dict):
        raw=pathname if 'analysis' in pathname else {'analysis':pathname}
        path=None
    else:
        path=pathname
        raw=tomllib.loads(Path(path).expanduser().read_text())
    opts=dict(area_weighted=False,region_block_side_pixels=10,region_min_pixels=8,
        distance_band_km=100,bootstrap_repeats=300,bootstrap_block_side_pixels=10,
        seed=2026,map_dates=['first','middle','last'],distance_enabled=None)
    opts.update(raw.get('analysis',{}))
    for key in ['region_block_side_pixels','region_min_pixels','distance_band_km','bootstrap_block_side_pixels']:
        if opts[key]<=0:raise ValueError(f'analysis.{key} must be positive')
    if not isinstance(opts['bootstrap_repeats'],int) or opts['bootstrap_repeats']<0:raise ValueError('Invalid bootstrap_repeats')
    storage=dict(use_tmp_storage=False,tmp_storage='/srv/tmp_analysis')
    catalog=raw.get('dataset',{}).get('paths_config')
    if catalog:
        path=Path(catalog).expanduser()
        if not path.is_absolute():
            if isinstance(pathname,dict):raise ValueError('Inline paths_config must be absolute')
            path=Path(pathname).expanduser().resolve().parent/path
        if path.is_file():
            from profecia.storage.workspace import storage_options
            roots=load_paths_config(path)['paths']
            storage=storage_options(roots)
            storage['tmp_storage']=str(Path(storage['tmp_storage'])/'analysis')
    if 'storage' in raw:storage.update(raw['storage'])
    return dict(analysis=opts,display=raw.get('display',{}),storage=storage,
        save_figures=raw.get('display',{}).get('save_figures',False))


class SavedEvaluationSession:
    def __init__(self, prediction_dirs, analysis_config, name='analysis_v1'):
        if not name or Path(name).name!=name:raise ValueError('Analysis name must be a simple folder name')
        self.config=load_analysis_config(analysis_config);self.name=name;self.entries={};self.metadata={};self._contexts={};self._references={}
        for value in prediction_dirs:
            folder=Path(value).expanduser().resolve()
            info=json.loads((folder/'prediction.json').read_text())
            if not (folder/'predictions.parquet').is_file():raise FileNotFoundError(folder/'predictions.parquet')
            key=(info['case'],info.get('model_label',info['model']))
            if key in self.entries:raise ValueError(f'Two prediction sources for {key}; analyze in separate sessions')
            self.entries[key]=folder;self.metadata[key]=info
        if not self.entries:raise ValueError('Select at least one saved prediction directory')
        roots={info['split_directory'] for info in self.metadata.values()}
        masters={info['master_directory'] for info in self.metadata.values()}
        if len(roots)!=1 or len(masters)!=1:raise ValueError('Compare sources from the same table and split in one session')
        self.split_root=Path(next(iter(roots)));self.split=verify_splits(self.split_root)
        self.master=Path(next(iter(masters)))
        self.cases=list(dict.fromkeys(k[0] for k in self.entries));self.models=list(dict.fromkeys(k[1] for k in self.entries))
        self.source='SAVED PREDICTIONS — no model loaded'

    def models_for_case(self,case):return [m for c,m in self.entries if c==case]

    def model_directory(self,case,model):
        # Read original history files without duplicating them or loading weights.
        origin=Path(self.metadata[(case,model)]['model_directory'])
        if (origin/'history.csv').is_file():return origin
        folder=self.entries[(case,model)]
        return folder if (folder/'history.csv').is_file() else None

    def inventory(self):
        return pd.DataFrame([dict(case=c,model=m,mode=self.metadata[(c,m)]['mode'],
            observations=self.metadata[(c,m)]['observations'],pixels=self.metadata[(c,m)]['pixels'],
            prediction_directory=str(p)) for (c,m),p in self.entries.items()])

    def analyze(self,case,model):
        source=self.entries[(case,model)];info=self.metadata[(case,model)]
        target=source
        opts=self.config['analysis']
        identity=dict(model=model,case=case,prediction_source=str(source),prediction_identity=info['identity'],
            analysis={k:v for k,v in opts.items() if k not in ['map_dates','region_min_pixels']})
        if (target/'evaluation.json').is_file():
            saved=json.loads((target/'evaluation.json').read_text())
            previous=dict(saved['identity']);old_options=dict(previous.get('analysis',{}))
            old_options.setdefault('distance_enabled',None);previous['analysis']=old_options
            if previous==identity and (target/'diagnostics.parquet').is_file():return target
        from profecia.storage.workspace import workspace_lock,publish
        from profecia.inference.context import prepare_prediction_contexts,context_path,cached_parquet,context_metadata
        from types import SimpleNamespace
        cfg=dict(master_dir=str(self.master),storage=self.config['storage'])
        context=context_path(source,info)
        if context is None or not context.is_file():
            prepare_prediction_contexts([source],storage=self.config['storage'])
            info=json.loads((source/'prediction.json').read_text());self.metadata[(case,model)]=info
            context=context_path(source,info)
        with workspace_lock(cfg) as local:
            output=local/target.relative_to(self.master) if local is not None else target
            stamp=context.stat()
            key=(str(context),stamp.st_size,stamp.st_mtime_ns)
            if key not in self._contexts:
                self._contexts={key:cached_parquet(context,local)}
                self._references={}
            observed=self._contexts[key]
            rows=cached_parquet(source/'predictions.parquet',local)
            train=observed[observed.is_train].copy()
            history=observed[observed.is_target_pixel].copy()
            data=SimpleNamespace(case=case,target=info['target'],frame=history.rename(columns={'observed':info['target']}),
                master={'configuration':{'classes':context_metadata(context).get('classes',{})}},
                split_meta={'definition':{'split':{'mode':info['mode']}}})
            overlap=info.get('training_overlap')
            summary=context_metadata(context)
            if not summary['definition']['train_ids_available']:
                warnings.warn('TRAIN IDs unavailable; TRAIN references omitted',RuntimeWarning)
            elif summary['training_rows']<summary['requested_train_rows']:
                warnings.warn('Some source TRAIN observations are unavailable',RuntimeWarning)
            writer=object.__new__(EvaluationSession)
            writer.config={'analysis':opts,'master_dir':str(self.master),'colocated_analysis':True,
                'observed_context_file':info['context_file'],'reference_cache':self._references,'reference_key':key}
            writer.source=self.source
            output.mkdir(parents=True,exist_ok=True)
            # A changed configuration replaces this inference's derived analysis.
            import shutil
            for folder in dict.fromkeys([target,output]):
                (folder/'evaluation.json').unlink(missing_ok=True)
                for name in ['tables','figures']:
                    if (folder/name).is_dir():shutil.rmtree(folder/name)
            writer._write(data,rows,train,output,identity,info['model_directory'],overlap)
            if local is not None:
                # Publish only analysis artifacts, never raw predictions or fitted weights.
                publish(output,target,local,self.master)
        return target

    def comparison_directory(self):
        """Cross-model/case outputs belong to the selected split, not one model."""
        return self.master/'predictions'/self.split_root.name/'comparisons'/self.name

    def compare(self, save=False):
        from .metrics import metrics
        from .plots import load_predictions
        rows=[];supports={}
        for model in self.models:
            sets=[]
            for case in self.cases:
                source=self.entries.get((case,model))
                if source is not None and (source/'evaluation.json').is_file():
                    sets.append(set(pd.read_parquet(source/'predictions.parquet',columns=['sample_id']).sample_id))
            supports[model]=set.intersection(*sets) if sets else set()
        for (case,model),source in self.entries.items():
            if not (source/'evaluation.json').is_file():continue
            frame=load_predictions(source)
            common=frame[frame.sample_id.isin(supports[model])]
            info=json.loads((self.split_root/self.split['case_metadata'][case]).read_text())
            size=next((v for k,v in info['parameters'].items() if k in ['years','test_years','pixels_per_gap']),np.nan)
            rows.append(dict(case=case,model=model,size=size,
                **metrics(frame,self.config['analysis']['area_weighted']),
                common_mae=metrics(common,self.config['analysis']['area_weighted'])['mae'],
                common_n=len(common)))
        table=pd.DataFrame(rows)
        if save and len(table):
            folder=self.comparison_directory();folder.mkdir(parents=True,exist_ok=True)
            table.to_csv(folder/'comparison.csv',index=False)
            write_json(folder/'metadata.json',dict(split_directory=str(self.split_root),
                sources=[str(p) for p in self.entries.values()],analysis=self.config['analysis']))
        return table
