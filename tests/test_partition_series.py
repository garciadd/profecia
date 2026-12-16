"""Nested gap campaigns, shared forward training and metadata migration."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from profecia.training.config import load_train_config, normalize_split
from profecia.splitting.dataset import (prepare_splits, verify_splits, mask_path,
    ExperimentData, training_cases, training_case)
from profecia.splitting.holes import touching
from profecia.data.master import build_master_table, simplify_master_metadata, verify_master
from profecia.data.layout import project_directory
from test_splits_and_models import world, change_model


def set_split(cfg, mode, **kwargs):
    cfg['split'] = dict(mode=mode, seed=2026, **{mode:kwargs})
    return cfg


def test_spatial_nested_exact_connected_separated_and_reproducible(world):
    cfg=load_train_config(world)
    set_split(cfg,'s-gap',n_gaps=3,pixels_per_gap=[1,2,5],buffer_pixels=0)
    root=prepare_splits(cfg);meta=verify_splits(root,cfg,hashes=True)
    assert root == Path(cfg['master_dir'])/'splits'/'fixture'
    assert meta['cases']==['pixels_001','pixels_002','pixels_005']
    previous=None; first_pixels=None
    for case,size in zip(meta['cases'],[1,2,5]):
        info=json.loads((root/meta['case_metadata'][case]).read_text())
        gaps=info['gaps']
        assert len(gaps)==3
        sets=[]
        for g in gaps:
            patch=g['test_pixels'];assert len(patch)==size
            # Each growth step attaches to an existing pixel by a side.
            grown={patch[0]}
            for p in patch[1:]:
                assert any(abs(p//720-q//720)+min(abs(p%720-q%720),720-abs(p%720-q%720))==1 for q in grown)
                grown.add(p)
            sets.append(set(patch))
        if previous is not None:
            assert all(a<=b for a,b in zip(previous,sets))
        previous=sets
        zones=[set(g['test_pixels'])|set(g['buffer_pixels']) for g in gaps]
        for i,z in enumerate(zones):
            for other in zones[i+1:]:assert not touching(z)[list(other)].any()
        m=pd.read_parquet(mask_path(root,case))
        assert m[m.role.eq('TEST')].pixel_id.nunique()==size*3
        assert m.groupby('pixel_id').role.nunique().eq(1).all()
        assert (root/case/'metadata.json').is_file()
    assert prepare_splits(cfg)==root
    cfg['output_name']='repeat'
    other=prepare_splits(cfg);other_meta=verify_splits(other)
    for case in meta['cases']:
        pd.testing.assert_frame_equal(pd.read_parquet(mask_path(root,case)),pd.read_parquet(mask_path(other,case)))


def test_temporal_gap_series_exact_and_nested(world):
    cfg=load_train_config(world);set_split(cfg,'t-gap',start_year=2005,years=[1,3,7,10])
    root=prepare_splits(cfg);meta=verify_splits(root)
    previous=set()
    for case,length in zip(meta['cases'],[1,3,7,10]):
        m=pd.read_parquet(mask_path(root,case));held=m[m.role.eq('TEST')]
        assert set(held.year)==set(range(2005,2005+length))
        assert previous<=set(held.sample_id);previous=set(held.sample_id)
        assert m.groupby('year').role.nunique().eq(1).all()
    assert len(training_cases(root))==4


def test_forward_identical_train_shared_model_and_cv(world):
    from profecia.training.workflow import train_final, search_directory, search_jobs
    cfg=change_model(world,'RF');set_split(cfg,'t-forward',train_end_year=2010,test_years=[2,5,7])
    root=prepare_splits(cfg);meta=verify_splits(root);assert training_cases(root)==['years_02']
    train=None
    for case,length in zip(meta['cases'],[2,5,7]):
        m=pd.read_parquet(mask_path(root,case))
        ids=m[m.role.eq('TRAIN')].sample_id.to_numpy()
        if train is not None:np.testing.assert_array_equal(train,ids)
        train=ids
        assert set(m[m.role.eq('TEST')].year)==set(range(2011,2011+length))
        assert training_case(root,case)=='years_02'
    a=train_final(cfg,root,'years_07');stamp=(a/'result.json').stat().st_mtime_ns
    b=train_final(cfg,root,'years_02');assert a==b
    assert (b/'result.json').stat().st_mtime_ns==stamp
    result=json.loads((a/'result.json').read_text());assert result['train_rows']==len(train) and result['validation_rows']==0
    assert 'learning_implementation' not in result
    cfg['cv']['enabled']=True;cfg['cv']['n_iter']=1
    assert search_directory(cfg,root,'years_02')==search_directory(cfg,root,'years_07')
    assert [j['job_id'] for j in search_jobs(cfg,root,'years_02')]==[j['job_id'] for j in search_jobs(cfg,root,'years_07')]


@pytest.mark.parametrize('mode,options',[
    ('t-gap',dict(start_year=2015,years=[1,3,10])),
    ('t-forward',dict(train_end_year=2015,test_years=[1,10])),
    ('s-gap',dict(n_gaps=100,pixels_per_gap=[1,50],buffer_pixels=2)),
])
def test_invalid_series_no_partial_output(world,mode,options):
    cfg=load_train_config(world);set_split(cfg,mode,**options)
    with pytest.raises(ValueError):prepare_splits(cfg)
    assert not (Path(cfg['master_dir'])/'splits'/'fixture').exists()


@pytest.mark.parametrize('bad',[[],[0,2],[True,2],[-1,3],[2.5,3]])
def test_invalid_sizes(bad):
    with pytest.raises(ValueError):normalize_split(dict(mode='t-gap',**{'t-gap':dict(start_year=2000,years=bad)}))


def test_single_integer_and_singleton_list_same_experiment(world):
    cfg=load_train_config(world);root=prepare_splits(cfg)
    cfg['split']['t-gap']['years']=[3]
    assert prepare_splits(cfg)==root


def test_new_metadata_and_existing_master_migration(project):
    result=build_master_table(project['config'],on_event=None);root=Path(result['output_dir']);folder=root/'processed'
    meta=json.loads((folder/'metadata.json').read_text())
    for key in ['package_version','schema','layout','statistical_scope','methodology','versions']:
        assert key not in meta
    assert not (folder/'configuracion').exists()
    marker=folder/'metadata.json';meta.update(package_version='unrelated',schema='old_format',layout='old_layout',statistical_scope={'unused':True})
    (folder/'configuracion').mkdir();dummy=folder/'configuracion'/'data.toml';dummy.write_text('old copy')
    meta['outputs']['configuracion/data.toml']={'bytes':dummy.stat().st_size,'sha256':'unused'}
    marker.write_text(json.dumps(meta))
    old_id=meta['dataset_id'];time=(folder/'master_table.parquet').stat().st_mtime_ns
    migrated=simplify_master_metadata(root)
    assert migrated['dataset_id']==old_id
    assert (folder/'master_table.parquet').stat().st_mtime_ns==time
    assert not (folder/'configuracion').exists()
    assert project_directory(folder)==root
    assert verify_master(root,hashes=True)
    assert build_master_table(project['config'],on_event=None)['reused']
