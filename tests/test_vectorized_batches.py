"""Batch equivalence covers seams, missing predictors/dates and padded history."""
import numpy as np
import pandas as pd
import pytest
from profecia.training.inputs import ArrayContext, Samples
from profecia.training.batches import prepare, passthrough


def data():
    pixels=[0,1,719,720,721,1439,129600,259199]
    rows=[]
    for t in range(5):
        for p in pixels:
            if p==721 and t==2:continue
            rows.append(dict(pixel_id=p,time_index=t,X=float(p%13+t),Z=float(t-p%7),LAI=float(t+1)))
    f=pd.DataFrame(rows);f.loc[3,'X']=np.nan
    return f


@pytest.mark.parametrize('model,patch,sequence',[
    ('MLP',1,1),('CNN1D',1,5),('LSTM',1,3),('CNN2D',3,1),('CNN2D',5,1),('CONVLSTM',3,5),('CONVLSTM',5,3)])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_vectorized_batches_equal_original(model,patch,sequence,device):
    torch=pytest.importorskip('torch')
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA device unavailable')
    f=data();rows=f[np.isfinite(f.X)].copy();ctx=ArrayContext(f,['X','Z'],None)
    ds=Samples(rows,ctx,model,dict(patch_size=patch,sequence_length=sequence),['X','Z'],None,'LAI',1.,2.)
    indices=[0,2,7,len(rows)-1,1,0]
    old=[ds[i] for i in indices];expected_x=torch.stack([r[0] for r in old]);expected_y=torch.stack([r[1] for r in old])
    prepare(ds,device)
    x,y=ds.__getitems__(indices)
    torch.testing.assert_close(x.cpu(),expected_x,rtol=0,atol=0)
    torch.testing.assert_close(y.cpu(),expected_y,rtol=0,atol=0)


def test_shuffling_and_last_batch_unchanged():
    torch=pytest.importorskip('torch')
    from torch.utils.data import DataLoader
    f=data().dropna();ctx=ArrayContext(f,['X','Z'],None)
    ds=Samples(f,ctx,'LSTM',dict(sequence_length=3),['X','Z'],None,'LAI',0.,1.)
    class Legacy:
        def __len__(self):return len(ds)
        def __getitem__(self,i):return ds[i]
    a=DataLoader(Legacy(),batch_size=7,shuffle=True,generator=torch.Generator().manual_seed(2026))
    b=DataLoader(ds,batch_size=7,shuffle=True,generator=torch.Generator().manual_seed(2026),collate_fn=passthrough)
    for epoch in range(2):
        for (x,y),(xx,yy) in zip(a,b):
            torch.testing.assert_close(x,xx,rtol=0,atol=0)
            torch.testing.assert_close(y,yy,rtol=0,atol=0)


@pytest.mark.parametrize('model',['MLP','CNN1D','CNN2D','LSTM','CONVLSTM'])
def test_original_optimizer_update_is_preserved(model):
    torch=pytest.importorskip('torch')
    import copy
    from profecia.models.registry import build,options
    torch.set_num_threads(1)
    f=data().dropna();ctx=ArrayContext(f,['X','Z'],None)
    p=options(model,{'hidden_layer_sizes':[4]} if model=='MLP' else {'hidden_size':4})
    if model in ['CNN1D','LSTM','CONVLSTM']:p['sequence_length']=3
    if model in ['CNN2D','CONVLSTM']:p['patch_size']=3
    ds=Samples(f,ctx,model,p,['X','Z'],None,'LAI',1.,2.)
    ix=[0,5,10,20,30]
    legacy=[ds[i] for i in ix];x=torch.stack([r[0] for r in legacy]);y=torch.stack([r[1] for r in legacy])
    xx,yy=ds.__getitems__(ix)
    m=build(model,2+(model!='MLP'),p,2026);other=copy.deepcopy(m)
    for network,bx,by in [(m,x,y),(other,xx,yy)]:
        optimizer=torch.optim.Adam(network.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
        optimizer.zero_grad();torch.nn.functional.mse_loss(network(bx),by).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1.);optimizer.step()
    for a,b in zip(m.parameters(),other.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_checkpoint_resumes(tmp_path):
    torch=pytest.importorskip('torch')
    from profecia.training.engine import fit
    f=data().dropna();f['sample_id']=np.arange(len(f))
    p={'hidden_size':4,'sequence_length':3,'epochs':3,'batch_size':8,'threads':1,'device':'cpu','monitor_rows':8}
    # An interrupted epoch must resume without losing the completed history.
    calls=[]
    import profecia.training.engine as engine
    original=engine.os.replace
    def interrupt_after_checkpoint(a,b):
        original(a,b)
        if str(b).endswith('last.pt') and not calls:
            calls.append(1);raise KeyboardInterrupt
    from unittest.mock import patch
    with patch.object(engine.os,'replace',interrupt_after_checkpoint):
        with pytest.raises(KeyboardInterrupt):fit('LSTM',p,'auto',2026,['X','Z'],'LAI',f,f,work=tmp_path,identity='resume-test')
    fitted,h,summary=fit('LSTM',p,'auto',2026,['X','Z'],'LAI',f,f,work=tmp_path,identity='resume-test')
    assert list(h.step)==[1,2,3]
    assert summary['last_step']==3
    assert (tmp_path/'performance.csv').exists()


@pytest.mark.parametrize('model,patch,sequence',[
    ('MLP',1,1),('CNN1D',1,5),('CNN2D',5,1),('LSTM',1,3),('CONVLSTM',5,5)])
def test_device_gather_logic_on_cpu(model,patch,sequence):
    # Exercise the torch gather path even on machines without CUDA hardware.
    torch=pytest.importorskip('torch')
    from profecia.training.batches import _cuda
    f=data().dropna();ctx=ArrayContext(f,['X','Z'],None)
    ds=Samples(f,ctx,model,dict(patch_size=patch,sequence_length=sequence),['X','Z'],None,'LAI',0.,1.)
    owner=ds if model=='MLP' else ctx
    arrays={'x':ds.x} if model=='MLP' else {'x':ctx.x,'present':ctx.present,'pixel_index':ctx.pixel_index,'lookup':ctx.lookup}
    owner._device_cache={k:torch.tensor(a,dtype=torch.long if k in ['pixel_index','lookup'] else None) for k,a in arrays.items()}
    ds._batch_device='cpu'
    ix=np.array([0,5,10,len(f)-1]);x,y=_cuda(ds,ix)
    ref=[ds[int(i)] for i in ix]
    torch.testing.assert_close(x,torch.stack([a for a,b in ref]),rtol=0,atol=0)
    torch.testing.assert_close(y,torch.stack([b for a,b in ref]),rtol=0,atol=0)


@pytest.mark.parametrize('model,patch,sequence',[
    ('MLP',1,1),('CNN1D',1,5),('CNN2D',5,1),('LSTM',1,3),('CONVLSTM',5,5)])
@pytest.mark.parametrize('mode',['windows','indices'])
def test_cached_windows_and_indices_equal_original(model,patch,sequence,mode):
    torch=pytest.importorskip('torch')
    from profecia.training.batches import _build_dataset_cache,_cuda
    f=data();rows=f.dropna();ctx=ArrayContext(f,['X','Z'],None)
    ds=Samples(rows,ctx,model,dict(patch_size=patch,sequence_length=sequence),['X','Z'],None,'LAI',1.,2.)
    owner=ds if model=='MLP' else ctx
    arrays={'x':ds.x} if model=='MLP' else {'x':ctx.x,'present':ctx.present,'pixel_index':ctx.pixel_index,'lookup':ctx.lookup}
    owner._device_cache={k:torch.tensor(a,dtype=torch.long if k in ['pixel_index','lookup'] else None) for k,a in arrays.items()}
    ds._batch_device='cpu';ds._fast_cache=_build_dataset_cache(ds,mode)
    indices=np.array([0,5,10,len(rows)-1,0])
    x,y=_cuda(ds,indices);ref=[ds[int(i)] for i in indices]
    torch.testing.assert_close(x,torch.stack([a for a,b in ref]),rtol=0,atol=0)
    torch.testing.assert_close(y,torch.stack([b for a,b in ref]),rtol=0,atol=0)


def test_cache_budget_falls_back_without_allocation(monkeypatch):
    torch=pytest.importorskip('torch')
    from profecia.training.batches import _prepare_dataset
    f=data().dropna();ctx=ArrayContext(f,['X','Z'],None)
    ctx._device_cache={}
    ds=Samples(f,ctx,'CONVLSTM',dict(patch_size=5,sequence_length=5),['X','Z'],None,'LAI',0,1)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(1024,1024))
    assert 'exceeds memory budget' in _prepare_dataset(ds,'cpu')
    assert not hasattr(ds,'_fast_cache')
