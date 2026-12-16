import json
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix

from profecia.data.master import write_json,sha256_file
from profecia.training.config import load_train_config
from profecia.splitting.dataset import prepare_splits,verify_splits,ExperimentData,split_inventory,mask_path
from profecia.splitting.holes import connected_gaps,touching
from profecia.splitting.validation import make_validations


@pytest.fixture
def world(tmp_path):
    root=tmp_path/'world';d=root/'processed';d.mkdir(parents=True)
    coords=[]
    for lat,lon in [(0,20),(50,10),(40,100),(40,-100),(-10,-60),(-25,135)]:
        coords.extend((lat+i*.5,lon+j*.5) for i in range(3) for j in range(3))
    pixels=pd.DataFrame(coords,columns=['latitude','longitude'])
    pixels['pixel_id']=np.rint((89.5-pixels.latitude)/.5).astype('int32')*720+np.rint((pixels.longitude+180)/.5).astype('int32')
    pixels['landcover']=20;pixels['macroclimate']=3;pixels['complete']=True;pixels['eligible_steps']=20
    rng=np.random.default_rng(42);rows=[]
    for year in range(2000,2020):
        f=pixels.drop(columns=['complete','eligible_steps']).copy();f['time']=pd.Timestamp(year,1,1);f['year']=year;f['month']=1
        f['sample_id']=f.pixel_id.astype('int64')*10000+year
        f['X']=rng.normal(size=len(f)).astype('float32');f['Z']=np.full(len(f),(year-2000)/20,dtype='float32')
        f['LAI']=(2+f.X*.3+f.Z*.1).astype('float32');f['eligible']=True;f['valid_x']=True;f['valid_target']=True
        rows.append(f)
    frame=pd.concat(rows,ignore_index=True);frame.to_parquet(d/'master_table.parquet',index=False);pixels.to_parquet(d/'pixels.parquet',index=False)
    write_json(d/'metadata.json',dict(schema='PROFECIA_MASTER_1',dataset_id='world_fixture',configuration={'target':'LAI','value_type':'real'},summary=dict(rows=len(frame),features=['X','Z']),outputs={p.name:{'bytes':p.stat().st_size,'sha256':sha256_file(p)} for p in d.iterdir()}))
    (tmp_path/'paths.toml').write_text('[paths]\ndata_dir='+json.dumps(str(tmp_path/'raw'))+'\nprocessed_base_dir='+json.dumps(str(tmp_path))+'\n')
    config=tmp_path/'train.toml'
    config.write_text('''[dataset]
paths_config="paths.toml"
master_dir="world"
complete_pixels=true
[split]
mode="t-gap"
seed=2026
buffer_pixels=0
[split.t_gap]
start_year=2008
years=3
[model]
name="MLP"
scaler="auto"
seed=2026
[model.params.RF]
n_estimators=4
max_depth=3
n_jobs=1
[model.params.HGB]
max_iter=3
max_leaf_nodes=5
min_samples_leaf=2
[model.params.MLP]
hidden_layer_sizes=[8,4]
epochs=2
batch_size=128
threads=1
[model.params.CNN1D]
hidden_size=4
sequence_length=2
epochs=2
batch_size=128
threads=1
[model.params.CNN2D]
hidden_size=4
num_layers=1
patch_size=3
epochs=2
batch_size=128
threads=1
[model.params.LSTM]
hidden_size=4
num_layers=1
sequence_length=2
epochs=2
batch_size=128
threads=1
[model.params.CONVLSTM]
hidden_size=4
sequence_length=2
patch_size=3
epochs=2
batch_size=128
threads=1
[validation]
fraction=0.1
block_size_pixels=1
refit_full_train=false
[cv]
enabled=false
n_splits=2
validation_fraction=0.1
n_iter=2
scoring="mae"
n_jobs=1
verbose=0
train_fraction=0.5
gap_fraction=0.1
[cv.search_space.RF]
max_depth=[2,4]
[cv.search_space.MLP]
hidden_layer_sizes=[[4],[8,4]]
[output]
name="fixture"
''')
    return config


def change_model(path, model):
    text=path.read_text();text=text.replace('name="MLP"',f'name="{model}"');path.write_text(text)
    return load_train_config(path)


@pytest.mark.parametrize('mode',['random_observation','spatial_gap','coordinates','continents','t-gap','t-forward'])
def test_modes(world,mode):
    cfg=load_train_config(world);cfg['split']['mode']=mode
    cfg['split']['buffer_pixels']=1 if mode in ['spatial_gap','coordinates','continents'] else 0
    settings={'random_observation':dict(test_fraction=.2),'spatial_gap':dict(n_gaps=3,pixels_per_gap=2),'coordinates':dict(bounds=[-105,-95,35,45]),'continents':{},'t-gap':dict(start_year=2008,years=3),'t-forward':dict(train_end_year=2010,test_years=3)}
    cfg['split'] = dict(mode=mode, seed=2026, **{mode: settings[mode]})
    if mode in ['spatial_gap','coordinates','continents']: cfg['split'][mode]['buffer_pixels']=1
    path=prepare_splits(cfg);meta=verify_splits(path,cfg)
    assert path.parent==Path(cfg['master_dir'])/'splits'
    assert len(meta['cases'])==(6 if mode=='continents' else 1)
    for case in meta['cases']:
        data=ExperimentData(cfg,path,case);m=data.mask
        assert m.sample_id.nunique()==len(m) and {'TRAIN','TEST'}<=set(m.role)
        if mode in ['spatial_gap','coordinates','continents']:
            assert m.groupby('pixel_id').role.nunique().eq(1).all()
        if mode=='t-gap':
            assert set(m.loc[m.role.eq('TEST'),'year'])=={2008,2009,2010}
            assert m.groupby('time').role.nunique().eq(1).all()
        if mode=='t-forward':
            assert m.loc[m.role.eq('TRAIN'),'year'].max()==2010
            assert set(m.loc[m.role.eq('TEST'),'year'])=={2011,2012,2013}
            assert set(m.loc[m.role.eq('EXCLUDED'),'year'])==set(range(2014,2020))
    assert prepare_splits(cfg)==path


@pytest.mark.parametrize('buffer',[0,1,2])
def test_holes_never_touch_including_buffers(buffer):
    # Grafo de rejilla sintética, suficiente para construir zonas separadas.
    ids=np.array([r*720+c for r in range(150,170) for c in range(300,320)])
    eligible=set(ids);src=[];dst=[]
    for p in ids:
        r,c=divmod(p,720)
        for dr in [-1,0,1]:
            for dc in [-1,0,1]:
                q=(r+dr)*720+c+dc
                if q in eligible and q!=p:src.append(p);dst.append(q)
    g=coo_matrix((np.ones(len(src)),(src,dst)),shape=(259200,259200)).tocsr()
    pixels=pd.DataFrame(dict(pixel_id=ids,latitude=89.5-ids//720*.5))
    gaps,buffers=connected_gaps(pixels,g,4,5,buffer,42)
    zones=[set(a)|set(b) for a,b in zip(gaps,buffers)]
    for i,zone in enumerate(zones):
        assert len(gaps[i])==5
        for other in zones[i+1:]:assert not touching(zone)[list(other)].any()
    with pytest.raises(ValueError):connected_gaps(pixels,g,1000,5,buffer,42)


@pytest.mark.parametrize('mode',['random_observation','spatial_gap','t-gap','t-forward'])
def test_internal_validations_exclude_outer_test(world,mode):
    cfg=load_train_config(world);cfg['split']['mode']=mode
    settings={'random_observation':dict(test_fraction=.2),'spatial_gap':dict(n_gaps=2,pixels_per_gap=1),'t-gap':dict(start_year=2008,years=3),'t-forward':dict(train_end_year=2010,test_years=3)}
    cfg['split'] = dict(mode=mode, seed=2026, **{mode: settings[mode]})
    if mode in ['spatial_gap','coordinates','continents']: cfg['split'][mode]['buffer_pixels']=0
    path=prepare_splits(cfg);data=ExperimentData(cfg,path,verify_splits(path)['cases'][0])
    for cv in [False,True]:
        masks=make_validations(data,cv)
        assert len(masks)==(2 if cv else 1)
        for m in masks:
            assert data.mask.loc[m.role.isin(['TRAIN','VALIDATION']),'role'].eq('TRAIN').all()
            assert not set(m.loc[m.role.eq('TRAIN'),'sample_id'])&set(m.loc[m.role.eq('VALIDATION'),'sample_id'])
            if mode=='t-forward':assert m.loc[m.role.eq('TRAIN'),'time_index'].max()<m.loc[m.role.eq('VALIDATION'),'time_index'].min()
            if mode=='spatial_gap':assert m.groupby('pixel_id').role.nunique().eq(1).all()


@pytest.mark.parametrize('name',['RF','HGB','MLP','CNN1D','CNN2D','LSTM','CONVLSTM'])
def test_seven_models_fit_save_load_without_test_leakage(world,name):
    if name not in ['RF','HGB']:pytest.importorskip('torch')
    from profecia.training.engine import fit
    from profecia.training.inputs import load_fitted
    cfg=change_model(world,name);path=prepare_splits(cfg);data=ExperimentData(cfg,path,'years_03')
    validation=make_validations(data,False)[0];tr=data.rows('TRAIN',validation);va=data.rows('VALIDATION',validation)
    folder=world.parent/name
    fitted,history,summary=fit(name,cfg['model']['params'],cfg['model']['scaler'],2026,data.features,data.target,tr,data.frame,va,folder)
    assert len(history)>0 and history.train_mse.notna().all() and summary['validation']['mae']>=0
    fitted.save(folder/'model');restored=load_fitted(folder/'model')
    test=data.rows('TEST').head(12)
    a=fitted.predict(test,data.frame);b=restored.predict(test,data.frame)
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
    changed=test.copy();changed.LAI=9999
    np.testing.assert_allclose(a,restored.predict(changed,data.frame))
    assert summary['train_rows']==len(tr) and summary['validation_rows']==len(va)


def test_full_cv_and_final_job(world):
    from profecia.training.workflow import search_jobs,select_best,train_final,run_directory,search_directory
    from profecia.training.runner import run_jobs
    cfg=change_model(world,'RF');cfg['cv']['enabled']=True
    path=prepare_splits(cfg);jobs=search_jobs(cfg,path,'years_03')
    assert len(jobs)==4 and all(Path(j['directory']).is_relative_to(Path(cfg['master_dir'])/'cv') for j in jobs)
    run_jobs(jobs,n_jobs=2,verbose=False)
    winner=select_best(cfg,path,'years_03');assert len(winner['ranking'])==2
    final=train_final(cfg,path,'years_03');assert final.is_relative_to(Path(cfg['master_dir'])/'models')
    result=json.loads((final/'result.json').read_text())
    data=ExperimentData(cfg,path,'years_03')
    assert result['train_rows']==len(data.rows('TRAIN')) and result['validation_rows']==0
    assert (final/'model/model.joblib').exists()
    assert all(r=='reused' for r in run_jobs(jobs,verbose=False).status)


def test_manual_validation_and_refit_all_train(world):
    pytest.importorskip("torch")
    from profecia.training.workflow import train_final
    cfg=load_train_config(world);path=prepare_splits(cfg)
    final=train_final(cfg,path,'years_03')
    summary=json.loads((final/'result.json').read_text())
    data=ExperimentData(cfg,path,'years_03')
    assert summary['validation_rows']==0
    assert summary['train_rows']==len(data.rows('TRAIN'))
    cfg['validation']['refit_full_train']=True
    final=train_final(cfg,path,'years_03')
    summary=json.loads((final/'result.json').read_text())
    assert summary['validation_rows']==0 and summary['train_rows']==len(data.rows('TRAIN'))
    assert (final.parent/'epoch_selection/result.json').exists()


def test_search_rebuilds_temporal_and_spatial_inputs(world):
    pytest.importorskip("torch")
    from profecia.training.inputs import ArrayContext,Samples
    from sklearn.preprocessing import StandardScaler
    cfg=load_train_config(world);path=prepare_splits(cfg);data=ExperimentData(cfg,path,'years_03')
    rows=data.rows('TRAIN').head(3);scaler=StandardScaler().fit(rows[data.features].to_numpy(dtype='float32'))
    ctx=ArrayContext(data.frame,data.features,scaler)
    for steps in [1,5]:
        ds=Samples(rows,ctx,'LSTM',{'sequence_length':steps},data.features,scaler,'LAI',0,1)
        assert ds[0][0].shape==(steps,3)  # dos X + presencia
    for size in [3,5]:
        ds=Samples(rows,ctx,'CNN2D',{'patch_size':size},data.features,scaler,'LAI',0,1)
        assert ds[0][0].shape==(3,size,size)


def test_cv_mlp_pytorch_workers(world):
    pytest.importorskip("torch")
    from profecia.training.workflow import search_jobs,select_best,train_final
    from profecia.training.runner import run_jobs
    cfg=load_train_config(world);cfg['cv']['enabled']=True;cfg['cv']['n_iter']=1
    path=prepare_splits(cfg);jobs=search_jobs(cfg,path,'years_03');assert len(jobs)==2
    run_jobs(jobs,verbose=False)
    selection=select_best(cfg,path,'years_03');assert selection['params']['epochs']>=1
    final=train_final(cfg,path,'years_03')
    assert (final/'model/model.pt').exists()


def test_split_ignores_inactive_mode_parameters(world):
    cfg=load_train_config(world);a=prepare_splits(cfg)
    cfg['split']['spatial_gap']={'n_gaps':100,'pixels_per_gap':50}
    assert prepare_splits(cfg)==a


def test_model_metadata_documents_construction(world):
    from profecia.training.workflow import train_final
    cfg=change_model(world,'RF');path=prepare_splits(cfg);final=train_final(cfg,path,'years_03')
    metadata=json.loads((final/'metadata.json').read_text())
    assert metadata['schema']=='PROFECIA_MODEL_1' and metadata['features']==['X','Z']
    assert metadata['scaler_details']['fitted_only_on_train']
    assert metadata['test_used_during_fitting'] is False
    assert metadata['training_years'] and metadata['history']
    assert (final/metadata['history_file']).is_file()
    split=json.loads((path/'metadata.json').read_text())
    assert split['counts'] and split['mask_files'] and split['definition']['master_id']=='world_fixture'


def test_monthly_temporal_gap_uses_full_years(world):
    from profecia.data.layout import processed_directory
    cfg=load_train_config(world);root=processed_directory(cfg['master_dir'])
    old=pd.read_parquet(root/'master_table.parquet');pieces=[]
    for month in range(1,13):
        frame=old.copy();frame['month']=month;frame['time']=pd.to_datetime(dict(year=frame.year,month=month,day=1))
        frame['sample_id']=frame.pixel_id.astype('int64')*1000000+frame.year*100+month;pieces.append(frame)
    monthly=pd.concat(pieces,ignore_index=True).sort_values(['time','pixel_id']).reset_index(drop=True)
    monthly.to_parquet(root/'master_table.parquet',index=False)
    meta=json.loads((root/'metadata.json').read_text());meta['dataset_id']='monthly_world';meta['summary']['rows']=len(monthly)
    p=root/'master_table.parquet';meta['outputs'][p.name]={'bytes':p.stat().st_size,'sha256':sha256_file(p)};write_json(root/'metadata.json',meta)
    path=prepare_splits(cfg);m=pd.read_parquet(mask_path(path,'years_03'));held=m[m.role.eq('TEST')]
    assert held.time.nunique()==36 and set(held.year)=={2008,2009,2010}


def test_read_legacy_flat_master_without_moving(project):
    from profecia.data.master import build_master_table,verify_master
    from profecia.data.inspection import read_master
    result=build_master_table(project['config'],on_event=None);root=Path(result['output_dir'])
    processed=root/'processed'
    for file in list(processed.iterdir()):file.rename(root/file.name)
    processed.rmdir()
    metadata=json.loads((root/'metadata.json').read_text());metadata.pop('layout',None);write_json(root/'metadata.json',metadata)
    before=(root/'master_table.parquet').stat().st_mtime_ns
    assert len(read_master(root))==45
    assert build_master_table(project['config'],on_event=None)['reused']
    assert (root/'master_table.parquet').stat().st_mtime_ns==before


def test_search_paths_survive_project_move(world):
    import shutil
    from profecia.training.workflow import search_jobs
    cfg=change_model(world,'RF');cfg['cv']['enabled']=True
    path=prepare_splits(cfg);old=search_jobs(cfg,path,'years_03')
    source=Path(cfg['master_dir']);moved=world.parent/'moved_project';shutil.copytree(source,moved)
    cfg['master_dir']=str(moved)
    new_path=prepare_splits(cfg);new=search_jobs(cfg,new_path,'years_03')
    assert [j['job_id'] for j in old]==[j['job_id'] for j in new]
    assert all(Path(j['validation']).is_relative_to(moved) and Path(j['validation']).is_file() for j in new)
