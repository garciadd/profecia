import copy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix
from profecia.splitting.validation import make_validations,prepare_validations
from profecia.splitting.geography import land_buffer


@pytest.fixture
def spatial(tmp_path):
    ids=np.array([r*720+c for r in range(150,174) for c in range(300,324)])
    records=[]
    for t in range(3):
        for p in ids:
            col=p%720-300
            records.append(dict(sample_id=p*100+t,pixel_id=p,time_index=t,year=2000+t,
                role='TEST' if col<3 else 'BUFFER' if col<5 else 'TRAIN'))
    base=pd.DataFrame(records)
    eligible=set(ids);src=[];dst=[]
    for p in ids:
        r,c=divmod(p,720)
        for dr in [-1,0,1]:
            for dc in [-1,0,1]:
                q=(r+dr)*720+c+dc
                if q in eligible and q!=p:src.append(p);dst.append(q)
    graph=coo_matrix((np.ones(len(src)),(src,dst)),shape=(259200,259200)).tocsr()
    cfg={'split':{'mode':'continents','seed':2026,'continents':{'buffer_pixels':2}},
         'validation':{'fraction':.1,'spatial':{'block_side_pixels':3}},
         'cv':{'n_splits':2,'validation_fraction':.1,'gap_fraction':.1,'train_fraction':.25}}
    return SimpleNamespace(config=cfg,mask=base,root=tmp_path,case='Africa',
        split_meta={'split_id':'unchanged_outer_split'},graph=lambda:graph)


def test_spatial_fraction_independent_of_repetitions(spatial):
    for count in [2,3]:
        spatial.config['cv']['n_splits']=count
        masks=make_validations(spatial,True)
        assert len(masks)==count
        outer=spatial.mask.loc[spatial.mask.role.eq('TRAIN'),'pixel_id'].nunique()
        for m in masks:
            val=m.loc[m.role.eq('VALIDATION'),'pixel_id'].unique()
            assert abs(len(val)-outer*.1)<=9
            assert not spatial.mask.loc[m.role.isin(['TRAIN','VALIDATION','CV_BUFFER']),'role'].ne('TRAIN').any()
            assert m.groupby('pixel_id').role.nunique().eq(1).all()
            buffer=land_buffer(val,spatial.graph(),2)
            assert not buffer[m.loc[m.role.eq('TRAIN'),'pixel_id']].any()
        signatures=[tuple(sorted(m.loc[m.role.eq('VALIDATION'),'pixel_id'].unique())) for m in masks]
        assert len(set(signatures))==count


def test_reproducible_same_masks_for_model_and_train_fraction(spatial):
    a=make_validations(spatial,True)
    spatial.config['cv']['train_fraction']=1.
    b=make_validations(spatial,True)
    for x,y in zip(a,b):pd.testing.assert_frame_equal(x,y)


def test_fraction_changes_masks_and_folder_without_touching_outer(spatial):
    original=spatial.mask.copy(deep=True)
    a=prepare_validations(spatial,True)
    spatial.config['cv']['validation_fraction']=.2
    b=prepare_validations(spatial,True)
    assert a[0].parent!=b[0].parent
    assert all(p.exists() for p in a+b)
    pd.testing.assert_frame_equal(spatial.mask,original)
    meta=json.loads((b[0].parent/'metadata.json').read_text())
    assert meta['definition']['method']=='repeated_spatial_block_holdout'
    assert abs(meta['details'][0]['validation_fraction_pixels']-.2)<.03


@pytest.mark.parametrize('bad',[None,0,1,-1,True,'0.1'])
def test_explicit_fraction_required(spatial,bad):
    if bad is None:spatial.config['cv'].pop('validation_fraction')
    else:spatial.config['cv']['validation_fraction']=bad
    with pytest.raises(ValueError,match='validation_fraction'):make_validations(spatial,True)


def test_manual_validation_unchanged(spatial):
    a=make_validations(spatial,False)
    spatial.config['cv']['validation_fraction']=.8
    b=make_validations(spatial,False)
    for x,y in zip(a,b):pd.testing.assert_frame_equal(x,y)


def test_new_fraction_gets_a_different_search_identity(spatial,monkeypatch):
    from profecia.training import workflow
    cfg=copy.deepcopy(spatial.config)
    cfg.update(master_dir=str(spatial.root),output_name='continents',
        model={'name':'MLP','params':{},'seed':2026,'scaler':'auto'})
    cfg['cv'].update(enabled=True,search_space={'MLP':{'hidden_layer_sizes':[[4],[8]]}})
    monkeypatch.setattr(workflow,'training_case',lambda root,case:case)
    monkeypatch.setattr(workflow,'verify_splits',lambda root,config=None:{'split_id':'same_outer'})
    a=workflow.run_directory(cfg,spatial.root,'Africa')[1]
    cfg['cv'].pop('validation_fraction')
    b=workflow.run_directory(cfg,spatial.root,'Africa')[1]
    assert a!=b
