import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from profecia.evaluation.metrics import metrics,baselines,distance_to_train,block_bootstrap,per_pixel
from profecia.training.config import load_train_config,stage_configs,selected_cases
from profecia.splitting.dataset import prepare_splits
from test_splits_and_models import world,change_model


def test_metrics_constants_single_date_and_distance():
    f=pd.DataFrame(dict(pixel_id=[100,100],observed=[1.,1.],prediction=[2.,2.],latitude=[0.,0.]))
    m=metrics(f);assert m['mae']==1 and m['rmse']==1 and m['bias']==1 and np.isnan(m['r2'])
    assert np.isnan(metrics(f.iloc[:1])['r2'])
    t=pd.DataFrame(dict(pixel_id=[129240],latitude=[0.],longitude=[0.]))
    r=pd.DataFrame(dict(pixel_id=[129241],latitude=[0.],longitude=[.5]))
    d=distance_to_train(t,r);assert 55<d.distance_train_km.iloc[0]<56 and d.grid_steps_to_train.iloc[0]==1


def test_baselines_only_available_train_labels():
    train=pd.DataFrame(dict(pixel_id=[1,1],time=pd.to_datetime(['2000-01-01','2004-01-01']),observed=[1.,5.],landcover=[20,20],macroclimate=[3,3]))
    test=pd.DataFrame(dict(pixel_id=[1,1],time=pd.to_datetime(['2002-01-01','2006-01-01']),landcover=[20,20],macroclimate=[3,3]))
    b=baselines(train,test)
    assert 2.99<b['linear_interpolation'][0]<3.01
    np.testing.assert_array_equal(b['last_available'],[1,5])


def test_stages_load_saved_splits_not_current_creation_settings(world):
    cfg=load_train_config(world);root=prepare_splits(cfg)
    s=world.read_text().replace('[cv]','[cv]\nsplit_name="fixture"\ncases=["years_03"]\nmodels=["RF","MLP"]')
    s=s.replace('start_year=2008','start_year=1900')
    s+='\n[training]\nsplit_name="fixture"\nmodels=["RF"]\ncases=["years_03"]\nparameter_source="manual"\n'
    world.write_text(s)
    configs=stage_configs(world,'cv');assert list(configs)==['RF','MLP']
    assert configs['RF']['split']['t-gap']['start_year']==2008
    assert selected_cases(configs['RF'],root)==['years_03']


def test_real_final_model_evaluation_local_storage_and_overlap_warning(world):
    from profecia.training.workflow import train_final
    from profecia.evaluation import load_evaluation_config,EvaluationSession
    cfg=change_model(world,'RF');cfg['storage']=dict(use_tmp_storage=True,tmp_storage=str(world.parent/'scratch'))
    splits=prepare_splits(cfg);final=train_final(cfg,splits,'years_03')
    assert (final/'model/model.joblib').exists()
    meta=json.loads((final/'metadata.json').read_text());assert meta['configuration']['master_dir']==cfg['master_dir']
    ec=world.parent/'evaluation.toml'
    (world.parent/'paths.toml').write_text((world.parent/'paths.toml').read_text()+f'use_tmp_storage=true\ntmp_storage="{world.parent}/scratch"\n')
    ec.write_text(f'''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
name="real_rf"
split_name="fixture"
cases=["years_03"]
[evaluation.models]
RF="{final}"
[analysis]
bootstrap_repeats=5
''')
    session=EvaluationSession(load_evaluation_config(ec));folder=session.predict('years_03','RF')
    info=json.loads((folder/'evaluation.json').read_text());assert info['training_overlap']==0
    predictions=pd.read_parquet(folder/'predictions.parquet');assert predictions.prediction.notna().all()
    assert session.predict('years_03','RF')==folder
    # Selecting TRAIN is allowed and explicitly reported, rather than blocked.
    ec.write_text(ec.read_text().replace('name="real_rf"','name="train_diagnostic"\nrole="TRAIN"'))
    with pytest.warns(RuntimeWarning,match='participated'):
        folder=EvaluationSession(load_evaluation_config(ec)).predict('years_03','RF')
    assert json.loads((folder/'evaluation.json').read_text())['training_overlap']>0
    from profecia.storage.workspace import cleanup_local
    assert cleanup_local(cfg)


def test_external_selection_can_transfer_to_nested_gap(world):
    from profecia.training.workflow import search_jobs,select_best,train_final
    from profecia.training.runner import run_jobs
    cfg=change_model(world,'RF');cfg['split']['t-gap']['years']=[1,3];cfg['cv']['enabled']=True;cfg['cv']['n_iter']=1
    root=prepare_splits(cfg);jobs=search_jobs(cfg,root,'years_03');run_jobs(jobs,verbose=False)
    select_best(cfg,root,'years_03');selection=Path(jobs[0]['directory']).parents[1]/'selection.json'
    cfg['training']=dict(parameter_source='cv',cv_selections={'RF':str(selection)})
    result=train_final(cfg,root,'years_01');m=json.loads((result/'metadata.json').read_text())
    assert m['selection']['source_case']=='years_03'
    assert m['validation_rows']==0 and m['selection']['overlap_check'].startswith('no target')


def test_local_publish_failure_keeps_completed_fit_for_retry(world,monkeypatch):
    import profecia.training.runner as runner
    import profecia.storage.workspace as storage
    from profecia.training.workflow import search_jobs
    cfg=change_model(world,'RF');cfg['cv']['enabled']=True;cfg['cv']['n_iter']=1
    cfg['storage']=dict(use_tmp_storage=True,tmp_storage=str(world.parent/'local'))
    split=prepare_splits(cfg);job=search_jobs(cfg,split,'years_03')[0]
    fits=[]
    def fake_fit(task,view=None,periodic=None):
        folder=Path(task['directory']);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():return dict(status='reused')
        fits.append(task['job_id'])
        (folder/'request.json').write_text(json.dumps(task))
        (folder/'result.json').write_text(json.dumps(dict(job_id=task['job_id'])))
        return dict(status='finished')
    real_publish=storage.publish
    monkeypatch.setattr(runner,'_run_direct',fake_fit)
    def failed(*a,**kw):raise OSError(5,'Remote I/O unavailable')
    monkeypatch.setattr(storage,'publish',failed)
    with pytest.raises(OSError):runner._run(job)
    with pytest.raises(RuntimeError,match='Unpublished'):storage.cleanup_local(cfg)
    monkeypatch.setattr(storage,'publish',real_publish)
    assert runner._run(job)['status']=='reused'
    assert len(fits)==1
    assert Path(job['directory'],'result.json').exists()
    assert storage.cleanup_local(cfg)


def test_unavailable_local_route_falls_back_to_primary(world):
    from profecia.storage.workspace import local_root
    path=world.parent/'not_a_directory';path.write_text('file')
    cfg=load_train_config(world);cfg['storage']=dict(use_tmp_storage=True,tmp_storage=str(path))
    with pytest.warns(RuntimeWarning,match='using primary'):
        assert local_root(cfg) is None


def test_training_notebook_uses_toml_model_and_case_lists(world):
    import matplotlib
    matplotlib.use('Agg')
    from pathlib import Path
    cfg=load_train_config(world);prepare_splits(cfg)
    world.write_text(world.read_text()+'''\n[training]
name="final_batch"
split_name="fixture"
cases=["years_03"]
models=["RF","MLP"]
parameter_source="manual"
[display]
save_figures=false
''')
    nb=json.loads((Path(__file__).parents[1]/'notebooks/04_entrenar_modelo.ipynb').read_text());env={}
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            exec(compile(''.join(c['source']).replace('/srv/profecia/config/train.toml',str(world)),str(i),'exec'),env)
    assert len(env['MODEL_DIRS'])==2
    for folder in env['MODEL_DIRS'].values():assert (folder/'metadata.json').exists()


def test_monthly_evaluation_preserves_each_date(world):
    from profecia.evaluation import load_evaluation_config,EvaluationSession
    from profecia.data.master import write_json,sha256_file
    from profecia.splitting.dataset import ExperimentData,verify_splits
    cfg=load_train_config(world);folder=Path(cfg['master_dir'])/'processed'
    old=pd.read_parquet(folder/'master_table.parquet');pieces=[]
    for month in range(1,13):
        f=old.copy();f['month']=month;f['time']=pd.to_datetime(dict(year=f.year,month=month,day=1))
        f['sample_id']=f.pixel_id.astype('int64')*1000000+f.year*100+month;pieces.append(f)
    full=pd.concat(pieces,ignore_index=True);full.to_parquet(folder/'master_table.parquet',index=False)
    meta=json.loads((folder/'metadata.json').read_text());meta['summary']['rows']=len(full);meta['configuration']['resolution']='monthly'
    file=folder/'master_table.parquet';meta['outputs'][file.name]=dict(bytes=file.stat().st_size,sha256=sha256_file(file));write_json(folder/'metadata.json',meta)
    root=prepare_splits(cfg);data=ExperimentData(cfg,root,'years_03');test=data.rows('TEST')
    pred=world.parent/'predictions';p=pred/'years_03';p.mkdir(parents=True)
    test[['sample_id']].assign(prediction=test.LAI+.1).to_parquet(p/'SIM.parquet',index=False)
    data.rows('TRAIN')[['sample_id']].to_parquet(p/'training_ids.parquet',index=False)
    write_json(pred/'metadata.json',dict(split_id=verify_splits(root)['split_id'],models=['SIM']))
    ec=world.parent/'evaluation.toml';ec.write_text(f'''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
name="monthly"
split_name="fixture"
cases=["years_03"]
prediction_dir="{pred}"
[analysis]
bootstrap_repeats=0
''')
    out=EvaluationSession(load_evaluation_config(ec)).predict('years_03','SIM')
    table=pd.read_csv(out/'tables/by_date.csv');assert len(table)==36
    np.testing.assert_allclose(table.mae,.1,atol=1e-6)


def test_per_case_model_selection_is_explicit(world):
    from profecia.evaluation import load_evaluation_config,EvaluationSession
    cfg=load_train_config(world);cfg['split']['t-gap']['years']=[1,3];prepare_splits(cfg)
    path=world.parent/'evaluation.toml';path.write_text('''[dataset]
paths_config="paths.toml"
master_dir="world"
[evaluation]
name="selection_test"
split_name="fixture"
[evaluation.models]
RF="shared_rf"
MLP="shared_mlp"
[evaluation.case_models.years_03]
MLP="mlp_for_gap3"
''')
    session=EvaluationSession(load_evaluation_config(path))
    assert session.model_directory('years_03','MLP')==str(world.parent/'mlp_for_gap3')
    assert session.model_directory('years_01','MLP')==str(world.parent/'shared_mlp')
    assert len(session.inventory())==4
