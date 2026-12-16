import json
from pathlib import Path
import numpy as np
import pandas as pd
from test_splits_and_models import world,change_model
from profecia.training.workflow import train_final
from profecia.splitting.dataset import prepare_splits
from profecia.inference import prepare_prediction,load_prediction_model,estimate,save_prediction,prepare_prediction_contexts
from profecia.inference.context import context_path,context_metadata
from profecia.evaluation import SavedEvaluationSession
from profecia.evaluation.metrics import baselines


def test_shared_context_and_analysis_without_master_or_models(world,monkeypatch):
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    folders=[]
    for label in ['RF_A','RF_B']:
        req=prepare_prediction(cfg['master_dir'],'fixture','years_03',final,model_label=label)
        folder=save_prediction(req,estimate(req,load_prediction_model(req)));folders.append(folder)
    files=[context_path(p) for p in folders]
    assert files[0]==files[1] and files[0].name=='context.parquet'
    context=pd.read_parquet(files[0])
    assert 'X' not in context and 'Z' not in context
    assert context.is_train.any() and context.is_target_pixel.any()
    import profecia.splitting.dataset as dataset
    import profecia.storage.workspace as storage
    import profecia.training.inputs as inputs
    import profecia.evaluation.session as legacy
    def no_call(*args,**kwargs):raise AssertionError('Fast analysis must not load a model/master or calculate t-gap distances')
    monkeypatch.setattr(dataset,'load_support',no_call)
    monkeypatch.setattr(storage,'stage_project',no_call)
    monkeypatch.setattr(inputs,'load_fitted',no_call)
    monkeypatch.setattr(legacy,'distance_to_train',no_call)
    baseline_calls=[];old_baselines=legacy.baselines
    def baseline_call(*args):baseline_calls.append(True);return old_baselines(*args)
    monkeypatch.setattr(legacy,'baselines',baseline_call)
    old_read=pd.read_parquet
    def read(path,*args,**kwargs):
        assert Path(path).name!='master_table.parquet'
        return old_read(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',read)
    settings={'analysis':{'bootstrap_repeats':0},'storage':{'use_tmp_storage':True,'tmp_storage':str(world.parent/'analysis_work')}}
    session=SavedEvaluationSession(folders,settings)
    for name in ['RF_A','RF_B']:
        folder=session.analyze('years_03',name)
        assert not json.loads((folder/'evaluation.json').read_text())['distance_enabled']
        assert (folder/'tables/global.csv').is_file()
    assert len(session._contexts)==1
    assert len(baseline_calls)==1


def test_upgrade_existing_predictions_no_inference_and_train_support_separation(world,monkeypatch):
    cfg=change_model(world,'RF');root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    folders=[]
    for label in ['RF_A','RF_B']:
        req=prepare_prediction(cfg['master_dir'],'fixture','years_03',final,model_label=label)
        folder=save_prediction(req,estimate(req,load_prediction_model(req)));folders.append(folder)
    old_bytes=[(p/'predictions.parquet').read_bytes() for p in folders]
    original=context_path(folders[0]);original.unlink()
    for folder in folders:
        info=json.loads((folder/'prediction.json').read_text());info.pop('context_file',None)
        (folder/'prediction.json').write_text(json.dumps(info))
    import profecia.inference.context as ctx
    calls=[];old_read=ctx._read_observed
    def read(master,target):calls.append(master);return old_read(master,target)
    monkeypatch.setattr(ctx,'_read_observed',read)
    import profecia.training.inputs as inputs
    monkeypatch.setattr(inputs,'load_fitted',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('No model loading')))
    result=prepare_prediction_contexts(folders)
    assert len(calls)==1 and len(result)==2
    assert context_path(folders[0])==context_path(folders[1])
    assert old_bytes==[(p/'predictions.parquet').read_bytes() for p in folders]
    assert prepare_prediction_contexts(folders).status.tolist()==['reused','reused']
    # Different actual TRAIN observations must never share the previous context.
    info=json.loads((folders[1]/'prediction.json').read_text());info.pop('context_file')
    ids=pd.read_parquet(info['training_ids_file']).iloc[:10]
    file=world.parent/'other_train.parquet';ids.to_parquet(file,index=False)
    info['training_ids_file']=str(file);(folders[1]/'prediction.json').write_text(json.dumps(info))
    prepare_prediction_contexts([folders[1]])
    assert context_path(folders[1])!=context_path(folders[0])
    assert context_metadata(context_path(folders[1]))['requested_train_rows']==10


def test_vectorized_baselines_match_reference_with_boundaries_and_fallbacks():
    rng=np.random.default_rng(42)
    train=pd.DataFrame({'pixel_id':np.repeat(np.arange(20),4),'time':np.tile(pd.to_datetime(['2000','2003','2008','2010']),20),
        'observed':rng.normal(size=80),'landcover':1,'macroclimate':2})
    target=pd.DataFrame({'pixel_id':np.repeat(np.arange(22),6),'time':np.tile(pd.to_datetime(['1998','2000','2001','2006','2010','2012']),22),
        'landcover':1,'macroclimate':2})
    target=target.sample(frac=1,random_state=10).reset_index(drop=True)
    got=baselines(train,target)
    means=train.groupby('pixel_id')['observed'].mean();global_mean=train.observed.mean()
    expected={key:[] for key in got}
    for row in target.itertuples():
        group=train[train.pixel_id.eq(row.pixel_id)]
        mean=means.get(row.pixel_id,global_mean)
        expected['train_mean'].append(mean)
        if group.empty:
            expected['linear_interpolation'].append(mean);expected['last_available'].append(mean)
        else:
            x=group.time.to_numpy(dtype='datetime64[ns]').view('int64');query=row.time.value
            expected['linear_interpolation'].append(np.interp(query,x,group.observed))
            previous=group[group.time.le(row.time)]
            expected['last_available'].append(previous.observed.iloc[-1] if len(previous) else mean)
    for key in got:np.testing.assert_allclose(got[key],expected[key],atol=1e-12)
