from pathlib import Path
import tomllib
from profecia.configuration import resolve_reference as _absolute, load_paths_config
from profecia.storage.workspace import storage_options


def load_evaluation_config(path):
    path=Path(path).expanduser().resolve();raw=tomllib.loads(path.read_text())
    data=raw['dataset'];catalog_path=_absolute(data.get('paths_config','paths.toml'),path.parent)
    roots=load_paths_config(catalog_path)['paths']
    master=_absolute(data['master_dir'],Path(roots['processed_base_dir']))
    opts=dict(raw['evaluation']);name=opts.get('name','evaluation_v1')
    if Path(name).name!=name or name in ['.','..']:raise ValueError('evaluation.name must be a simple folder name')
    models={k:str(_absolute(v,path.parent)) for k,v in opts.get('models',{}).items()}
    case_models={case:{model:str(_absolute(value,path.parent)) for model,value in entries.items()} for case,entries in opts.get('case_models',{}).items()}
    prediction_dir=opts.get('prediction_dir')
    if not models and not case_models and not prediction_dir:raise ValueError('Select evaluation.models or a prediction_dir')
    if prediction_dir:prediction_dir=str(_absolute(prediction_dir,path.parent))
    analysis=dict(raw.get('analysis',{}))
    analysis.setdefault('region_block_side_pixels',10);analysis.setdefault('region_min_pixels',5)
    analysis.setdefault('distance_band_km',100);analysis.setdefault('bootstrap_repeats',300)
    analysis.setdefault('bootstrap_block_side_pixels',10);analysis.setdefault('seed',2026)
    analysis.setdefault('map_dates',['first','middle','last']);analysis.setdefault('area_weighted',False)
    if analysis['map_dates']!='all' and not isinstance(analysis['map_dates'],list):raise ValueError('map_dates must be a list or the string all')
    for key in ['region_block_side_pixels','region_min_pixels','distance_band_km','bootstrap_block_side_pixels']:
        if analysis[key]<=0:raise ValueError(f'analysis.{key} must be positive')
    if not isinstance(analysis['bootstrap_repeats'],int) or analysis['bootstrap_repeats']<0:raise ValueError('Invalid bootstrap_repeats')
    return dict(config_path=str(path),master_dir=str(master),split_root=str(master/'splits'/opts['split_name']),
        name=name,cases=opts.get('cases',[]),role=opts.get('role','TEST'),models=models,case_models=case_models,prediction_dir=prediction_dir,
        device=opts.get('device','auto'),batch_size=opts.get('batch_size',512),analysis=analysis,
        save_figures=raw.get('display',{}).get('save_figures',False),display=raw.get('display',{}),storage=storage_options(roots))
