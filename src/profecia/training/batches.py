"""Bounded GPU caches of predictors, windows or compact window indices.

No multiprocessing copies of the master table. CUDA caches are opportunistic;
CPU vectorization remains available when the predictor table does not fit.
"""
import warnings
import numpy as np


def passthrough(batch):
    """Samples.__getitems__ already returns a pair of batched tensors."""
    return batch


def prepare(dataset, device):
    import torch
    dataset._batch_device = 'cpu'
    if str(device).split(':')[0] != 'cuda':
        return 'vectorized CPU batches'
    # Share one device cache across TRAIN, monitoring and validation datasets.
    owner = dataset if dataset.model == 'MLP' else dataset.context
    cache = getattr(owner, '_device_cache', None)
    if cache is not None and cache['device'] == str(device):
        dataset._batch_device = str(device)
        return _prepare_dataset(dataset, str(device))
    if getattr(owner, '_cache_declined', False):
        return 'vectorized CPU batches; CUDA predictor cache unavailable'
    arrays = {'x': dataset.x} if dataset.model == 'MLP' else {
        'x': owner.x, 'present': owner.present,
        'pixel_index': owner.pixel_index, 'lookup': owner.lookup}
    # int32 index arrays are converted to int64 on device.
    required = sum(a.size * (8 if k in ['pixel_index', 'lookup'] else a.dtype.itemsize)
                   for k, a in arrays.items())
    free, _ = torch.cuda.mem_get_info(device)
    budget = min(512 * 1024**2, int(free * .20))
    if required > budget:
        owner._cache_declined = True
        return f'vectorized CPU batches; predictor cache requires {required / 1024**2:.1f} MiB (budget {budget / 1024**2:.1f})'
    try:
        cache = {'device': str(device)}
        for name, a in arrays.items():
            dtype = torch.long if name in ['pixel_index', 'lookup'] else None
            cache[name] = torch.as_tensor(a, dtype=dtype, device=device)
    except torch.cuda.OutOfMemoryError:
        del cache
        torch.cuda.empty_cache()
        owner._cache_declined = True
        warnings.warn('CUDA predictor cache did not fit; using vectorized CPU batches', RuntimeWarning)
        return 'vectorized CPU batches; CUDA predictor cache did not fit'
    owner._device_cache = cache
    dataset._batch_device = str(device)
    return _prepare_dataset(dataset, str(device))


def gather(dataset, indices):
    import torch
    ii = np.asarray(indices, dtype=np.int64)
    if getattr(dataset, '_batch_device', 'cpu') != 'cpu':
        return _cuda(dataset, ii)
    y = torch.from_numpy(np.ascontiguousarray(dataset.y[ii]))
    if dataset.model == 'MLP':
        return torch.from_numpy(np.ascontiguousarray(dataset.x[ii], dtype=np.float32)), y
    ctx = dataset.context
    row, col = np.divmod(dataset.p[ii], 720)
    rr = row[:, None, None] + dataset.dr
    cc = (col[:, None, None] + dataset.dc) % 720
    pi = ctx.pixel_index[np.clip(rr * 720 + cc, 0, 259199)]
    ts = dataset.t[ii, None] + np.arange(1-dataset.sequence, 1)
    ok = ((rr[:, None] >= 0) & (rr[:, None] < 360) & (pi[:, None] >= 0)
          & (ts[:, :, None, None] >= 0) & (ts[:, :, None, None] < ctx.nt))
    idx = ctx.lookup[np.maximum(pi[:, None], 0), np.clip(ts[:, :, None, None], 0, ctx.nt-1)]
    ok &= (idx >= 0) & ctx.present[np.maximum(idx, 0)]
    x = np.where(ok[..., None], ctx.x[np.maximum(idx, 0)], 0.)
    x = np.concatenate([x, ok[..., None].astype(np.float32)], axis=-1)
    if dataset.model in ['CNN1D', 'LSTM']:
        x = x[:, :, 0, 0, :]
    else:
        x = x.transpose(0, 1, 4, 2, 3)
        if dataset.model == 'CNN2D':
            x = x[:, 0]
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), y


def _cuda(dataset, ii):
    import torch
    device = dataset._batch_device
    owner = dataset if dataset.model == 'MLP' else dataset.context
    cache = owner._device_cache
    fast = getattr(dataset, '_fast_cache', None)
    if fast is not None:
        indices = torch.as_tensor(ii, device=device)
        y = fast['y'][indices]
        if 'windows' in fast:
            return fast['windows'][indices], y
        if dataset.model == 'MLP':
            return cache['x'][indices], y
        if 'indices' in fast:
            x = cache['packed'][fast['indices'][indices].long()]
            return _layout(dataset, x), y
    y = torch.as_tensor(dataset.y[ii], device=device)
    if dataset.model == 'MLP':
        return cache['x'][torch.as_tensor(ii, device=device)], y
    p = torch.as_tensor(dataset.p[ii], device=device)
    t = torch.as_tensor(dataset.t[ii], device=device)
    row, col = p // 720, p % 720
    rr = row[:, None, None] + torch.as_tensor(dataset.dr, device=device)
    cc = (col[:, None, None] + torch.as_tensor(dataset.dc, device=device)) % 720
    pi = cache['pixel_index'][(rr * 720 + cc).clamp(0, 259199)]
    ts = t[:, None] + torch.arange(1-dataset.sequence, 1, device=device)
    ok = ((rr[:, None] >= 0) & (rr[:, None] < 360) & (pi[:, None] >= 0)
          & (ts[:, :, None, None] >= 0) & (ts[:, :, None, None] < owner.nt))
    idx = cache['lookup'][pi[:, None].clamp_min(0), ts[:, :, None, None].clamp(0, owner.nt-1)]
    ok = ok & (idx >= 0) & cache['present'][idx.clamp_min(0)]
    x = torch.where(ok[..., None], cache['x'][idx.clamp_min(0)], 0.)
    x = torch.cat([x, ok[..., None].to(x.dtype)], dim=-1)
    if dataset.model in ['CNN1D', 'LSTM']:
        x = x[:, :, 0, 0, :]
    else:
        x = x.permute(0, 1, 4, 2, 3)
        if dataset.model == 'CNN2D':
            x = x[:, 0]
    return x.contiguous(), y


def _layout(dataset, x):
    if dataset.model in ['CNN1D', 'LSTM']:
        x = x[:, :, 0, 0, :]
    else:
        x = x.permute(0, 1, 4, 2, 3)
        if dataset.model == 'CNN2D':
            x = x[:, 0]
    return x.contiguous()


def _window_indices(dataset, start, stop):
    """One-time geometry; zero index denotes an absent pixel/date/predictor."""
    import torch
    device = dataset._batch_device
    ctx = dataset.context; cache = ctx._device_cache
    p = torch.as_tensor(dataset.p[start:stop], device=device)
    t = torch.as_tensor(dataset.t[start:stop], device=device)
    rr = (p // 720)[:, None, None] + torch.as_tensor(dataset.dr, device=device)
    cc = ((p % 720)[:, None, None] + torch.as_tensor(dataset.dc, device=device)) % 720
    pi = cache['pixel_index'][(rr*720+cc).clamp(0,259199)]
    ts = t[:, None] + torch.arange(1-dataset.sequence,1,device=device)
    ok = ((rr[:,None]>=0)&(rr[:,None]<360)&(pi[:,None]>=0)
        &(ts[:,:,None,None]>=0)&(ts[:,:,None,None]<ctx.nt))
    idx = cache['lookup'][pi[:,None].clamp_min(0),ts[:,:,None,None].clamp(0,ctx.nt-1)]
    ok = ok & (idx>=0) & cache['present'][idx.clamp_min(0)]
    return torch.where(ok,idx+1,0).to(torch.int32)


def _build_dataset_cache(dataset, mode):
    import torch
    device=dataset._batch_device
    state={'y':torch.as_tensor(dataset.y,device=device)}
    if dataset.model=='MLP':return state
    ctx=dataset.context; cache=ctx._device_cache
    if 'packed' not in cache:
        # Shared among TRAIN, monitoring and validation; no LAI in this tensor.
        packed=torch.zeros((len(ctx.x)+1,ctx.x.shape[1]+1),device=device)
        packed[1:,:-1]=cache['x'];packed[1:,-1]=cache['present']
        cache['packed']=packed
    shape=(len(dataset),dataset.sequence,dataset.patch,dataset.patch)
    if mode=='indices':
        state['indices']=torch.empty(shape,dtype=torch.int32,device=device)
    else:
        if dataset.model in ['CNN1D','LSTM']:
            output=(len(dataset),dataset.sequence,ctx.x.shape[1]+1)
        elif dataset.model=='CNN2D':
            output=(len(dataset),ctx.x.shape[1]+1,dataset.patch,dataset.patch)
        else:
            output=(len(dataset),dataset.sequence,ctx.x.shape[1]+1,dataset.patch,dataset.patch)
        state['windows']=torch.empty(output,device=device)
    # Chunk by expanded byte size, including int64 gather workspace.
    per_row=dataset.sequence*dataset.patch**2*(ctx.x.shape[1]+1)*4
    chunk=max(1,min(4096,16*1024**2//max(per_row,1)))
    for start in range(0,len(dataset),chunk):
        stop=min(start+chunk,len(dataset));indices=_window_indices(dataset,start,stop)
        if mode=='indices':state['indices'][start:stop]=indices
        else:state['windows'][start:stop]=_layout(dataset,cache['packed'][indices.long()])
    return state


def _prepare_dataset(dataset, device):
    import torch
    if hasattr(dataset,'_fast_description'):return dataset._fast_description
    free,_=torch.cuda.mem_get_info(device)
    budget=min(1024*1024**2,int(free*.15))
    labels=len(dataset)*4
    if dataset.model=='MLP':
        mode='labels';required=labels
    else:
        ctx=dataset.context
        overhead=0 if 'packed' in ctx._device_cache else (len(ctx.x)+1)*(ctx.x.shape[1]+1)*4
        entries=len(dataset)*dataset.sequence*dataset.patch**2
        expanded=entries*(ctx.x.shape[1]+1)*4+labels+overhead
        indices=entries*4+labels+overhead
        mode='windows' if expanded+32*1024**2<=budget else 'indices' if indices+32*1024**2<=budget else None
        required=expanded if mode=='windows' else indices
    # Leave additional temporary workspace beyond cache bytes.
    if mode is None or required+32*1024**2>budget:
        return 'CUDA predictors; vectorized windows (dataset cache exceeds memory budget)'
    try:
        state=_build_dataset_cache(dataset,mode)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        warnings.warn('Dataset CUDA cache did not fit; using vectorized windows',RuntimeWarning)
        return 'CUDA predictors; vectorized windows (dataset cache did not fit)'
    dataset._fast_cache=state
    dataset._fast_description=f'CUDA cached {mode}; {required/1024**2:.1f} MiB; batch extraction without rebuilding geometry'
    return dataset._fast_description
