import json
from pathlib import Path
import pandas as pd
import pytest
from test_splits_and_models import world,change_model
from profecia.training.workflow import train_final
from profecia.splitting.dataset import prepare_splits
from profecia.inference import prepare_prediction,load_prediction_model,estimate,save_prediction
from profecia.evaluation import SavedEvaluationSession


def test_inference_and_analysis_are_independent(world,monkeypatch):
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    import profecia.evaluation.session as legacy
    def no_analysis(*args,**kwargs):raise AssertionError('Inference must not calculate analysis')
    original=legacy.EvaluationSession._write
    monkeypatch.setattr(legacy.EvaluationSession,'_write',no_analysis)
    request=prepare_prediction(cfg['master_dir'],'fixture','years_03',final,device='cpu')
    fitted=load_prediction_model(request);table=estimate(request,fitted);folder=save_prediction(request,table)
    assert (folder/'prediction.json').is_file() and not (folder/'tables').exists()
    assert table.prediction.notna().all()
    again=prepare_prediction(cfg['master_dir'],'fixture','years_03',final,device='cpu')
    assert again['saved'] and load_prediction_model(again) is None
    pd.testing.assert_frame_equal(estimate(again,None),table)
    monkeypatch.setattr(legacy.EvaluationSession,'_write',original)
    import profecia.training.inputs as inputs
    def no_model(*args,**kwargs):raise AssertionError('Visualization must not load a model')
    monkeypatch.setattr(inputs,'load_fitted',no_model)
    config=world.parent/'evaluation.toml'
    config.write_text('[analysis]\nbootstrap_repeats=0\n[display]\nsave_figures=false\n')
    session=SavedEvaluationSession([folder],config,name='separate_analysis')
    raw_before=(folder/'predictions.parquet').read_bytes()
    result=session.analyze('years_03','RF')
    assert result==folder
    assert (result/'tables/global.csv').is_file()
    assert (result/'diagnostics.parquet').exists()
    context_info=json.loads((result/'evaluation.json').read_text())
    assert (result/context_info['observed_context_file']).exists()
    assert not (result/'observed_context.parquet').exists()
    assert (folder/'predictions.parquet').read_bytes()==raw_before
    assert not (Path(cfg['master_dir'])/'evaluations').exists()
    derived=pd.read_parquet(result/'diagnostics.parquet')
    assert 'prediction' not in derived and 'observed' not in derived
    assert 'residual' in derived
    from profecia.evaluation.plots import load_predictions
    combined=load_predictions(result)
    assert 'residual' in combined and len(combined)==len(table)
    session.compare(save=True)
    assert (session.comparison_directory()/'comparison.csv').is_file()
    assert session.comparison_directory().parent==folder.parents[2]/'comparisons'
    assert len(session.compare())==1
    assert session.analyze('years_03','RF')==result
    # Changing analysis can reuse the same prediction file, without model inference.
    config.write_text('[analysis]\nbootstrap_repeats=5\n')
    another=SavedEvaluationSession([folder],config,name='second_analysis')
    assert (another.analyze('years_03','RF')/'tables/uncertainty.csv').exists()
    assert (folder/'predictions.parquet').read_bytes()==raw_before
    assert json.loads((folder/'evaluation.json').read_text())['analysis']['bootstrap_repeats']==5


def test_cpu_inference_uses_independent_local_workspace(world):
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    paths=world.parent/'paths.toml';paths.write_text(paths.read_text()+f'use_tmp_storage=true\ntmp_storage="{world.parent}/work"\n')
    request=prepare_prediction(cfg['master_dir'],'fixture','years_03',final,paths_config=paths)
    assert request['config']['storage']['tmp_storage'].endswith('/work/inference')
    table=estimate(request,load_prediction_model(request));folder=save_prediction(request,table)
    assert (folder/'prediction.json').exists()
    config=world.parent/'evaluation.toml'
    config.write_text('[dataset]\npaths_config="paths.toml"\n[analysis]\nbootstrap_repeats=0\n')
    session=SavedEvaluationSession([folder],config,name='local_analysis')
    assert session.config['storage']['tmp_storage'].endswith('/work/analysis')
    output=session.analyze('years_03','RF')
    info=json.loads((output/'evaluation.json').read_text())
    assert (output/info['observed_context_file']).is_file()


@pytest.mark.parametrize('notebook_name',['05_evaluacion_tgap.ipynb','06_evaluacion_espacial.ipynb','07_evaluacion_forward.ipynb'])
def test_inline_visualization_settings_and_notebook(world,tmp_path,monkeypatch,notebook_name):
    import matplotlib
    matplotlib.use('Agg')
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    request=prepare_prediction(cfg['master_dir'],'fixture','years_03',final)
    folder=save_prediction(request,estimate(request,load_prediction_model(request)))
    import profecia.training.inputs as inputs
    def no_weights(*args,**kwargs):raise AssertionError('Viewer must not load weights')
    monkeypatch.setattr(inputs,'load_fitted',no_weights)
    p=Path(__file__).parents[1]/'notebooks'/notebook_name
    notebook=json.loads(p.read_text());env={}
    for i,c in enumerate(notebook['cells']):
        if c['cell_type']=='code':
            source=''.join(c['source']).replace('/storage/profecia/outputs/annual_real_1982_2022_A2/predictions/tgap_1995/years_15/MLP/prediction_v1',str(folder))
            source=source.replace('/srv/tmp_analysis',str(tmp_path/'analysis_work'))
            exec(compile(source,str(p)+':'+str(i),'exec'),env)
    assert len(env['RESULTS'])==1
    assert env['CASE']=='years_03'
    assert not any('evaluation.toml' in ''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')


def test_inference_notebook_reads_existing_evaluation_toml(world):
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    config=world.parent/'evaluation.toml'
    config.write_text(f'''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
name="notebook_prediction"
split_name="fixture"
cases=["years_03"]
role="TEST"
device="cpu"
batch_size=32
[evaluation.models]
RF="{final}"
''')
    p=Path(__file__).parents[1]/'notebooks/04b_inferencia.ipynb';env={}
    for i,c in enumerate(json.loads(p.read_text())['cells']):
        if c['cell_type']=='code':
            code=''.join(c['source']).replace('/srv/profecia/config/evaluation.toml',str(config))
            exec(compile(code,str(p)+':'+str(i),'exec'),env)
    folder=env['PREDICTION_DIR']
    assert (folder/'prediction.json').exists()
    assert not (folder/'tables').exists()
    assert env['MODEL']=='RF' and env['CASE']=='years_03'


def test_inference_config_does_not_depend_on_analysis(world):
    from profecia.inference import load_inference_config
    config=world.parent/'evaluation.toml'
    config.write_text('''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
split_name="fixture"
cases=["years_03"]
[evaluation.models]
RF="final_model"
[analysis]
bootstrap_repeats=-9
region_block_side_pixels=0
''')
    value=load_inference_config(config)
    assert value['cases']==['years_03'] and 'analysis' not in value


def test_multiple_targets_models_and_cross_mode(world):
    from profecia.inference import load_inference_config,plan_predictions
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    # Use the normal configuration loader to keep split validation identical to a user run.
    source=world.read_text().replace('mode="t-gap"','mode="coordinates"').replace('name="fixture"','name="spatial_fixture"')
    source+='\n[split.coordinates]\nbounds=[19.0,22.0,-1.0,2.0]\nbuffer_pixels=0\n'
    alternate=world.parent/'spatial.toml';alternate.write_text(source)
    from profecia.training.config import load_train_config
    other=prepare_splits(load_train_config(alternate));other_meta=json.loads((other/'metadata.json').read_text())
    spatial_case=other_meta['cases'][0]
    path=world.parent/'evaluation.toml'
    path.write_text(f'''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
name="batch_prediction"
device="cpu"
[evaluation.models]
RF_temporal="{final}"
RF_copy="{final}"
[[evaluation.targets]]
split_name="fixture"
cases=["years_03"]
[[evaluation.targets]]
split_name="{other.name}"
cases=["{spatial_case}"]
''')
    config=load_inference_config(path);jobs=plan_predictions(config)
    assert len(jobs)==4 and {j['mode'] for j in jobs}=={'t-gap','coordinates'}
    folders=[]
    for job in jobs:
        # Cross-mode inference is allowed even though it overlaps source TRAIN.
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request=prepare_prediction(config['master_dir'],job['split_name'],job['case'],job['model_dir'],
                name=config['name'],model_label=job['model_label'])
        if job['mode']=='coordinates':
            assert request['metadata']['training_overlap']>0
            assert any('not an independent test' in str(w.message) for w in caught)
        table=estimate(request,load_prediction_model(request))
        assert table.model.unique().tolist()==[job['model_label']]
        folders.append(save_prediction(request,table))
    assert len(set(folders))==4
    session=SavedEvaluationSession(folders[:2],{'bootstrap_repeats':0},name='aliases')
    assert session.models==['RF_temporal','RF_copy']
    for label in session.models:
        assert (session.analyze('years_03',label)/'tables/global.csv').exists()
    # The entire notebook can be restarted without loading weights or predicting again.
    p=Path(__file__).parents[1]/'notebooks/04b_inferencia.ipynb';env={}
    for i,c in enumerate(json.loads(p.read_text())['cells']):
        if c['cell_type']=='code':
            code=''.join(c['source']).replace('/srv/profecia/config/evaluation.toml',str(path))
            exec(compile(code,str(p)+':'+str(i),'exec'),env)
    assert len(env['RESULTS'])==4 and all(r['status']=='reused' for r in env['RESULTS'])


def test_batch_plan_rejects_ambiguous_destinations(world):
    from profecia.inference import load_inference_config,plan_predictions
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    config=dict(master_dir=cfg['master_dir'],name='plan',models={'RF':str(final)},
        targets=[{'split_name':'fixture','cases':[]},{'split_name':'fixture','cases':[]}])
    assert len(plan_predictions(config))==1  # Duplicate identical requests are not rerun.
    config['targets'][1]['models']={'RF':str(final.parent)}
    # This second path is not a final model: fail during planning, before expensive inference.
    with pytest.raises(FileNotFoundError):plan_predictions(config)
    path=world.parent/'evaluation.toml'
    path.write_text('''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
split_name="fixture"
cases=["years_03"]
[[evaluation.targets]]
split_name="fixture"
cases=["years_03"]
''')
    with pytest.raises(ValueError,match='not both'):load_inference_config(path)
