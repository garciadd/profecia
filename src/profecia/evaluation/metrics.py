"""Errors, low-variability diagnostics and block-resampled uncertainty."""
import numpy as np
import pandas as pd


def metrics(frame,weighted=False):
    g=frame[np.isfinite(frame.observed)&np.isfinite(frame.prediction)]
    base=dict(n=len(g),available=len(frame),coverage=len(g)/len(frame) if len(frame) else 0,
        pixels=g.pixel_id.nunique() if 'pixel_id' in g else 0)
    if g.empty:return dict(**base,**{k:np.nan for k in ['mae','mse','rmse','bias','r2']})
    y=g.observed.to_numpy(float);p=g.prediction.to_numpy(float);error=p-y
    w=np.maximum(np.cos(np.radians(g.latitude)),1e-8) if weighted else np.ones(len(g))
    mse=float(np.average(error**2,weights=w));den=np.sum(w*(y-np.average(y,weights=w))**2)
    return dict(**base,mae=float(np.average(abs(error),weights=w)),mse=mse,rmse=np.sqrt(mse),
        bias=float(np.average(error,weights=w)),r2=1-float(np.sum(w*error**2))/den if len(y)>1 and den>1e-12 else np.nan)


def grouped(frame,by,weighted=False):
    keys=[by] if isinstance(by,str) else list(by);rows=[]
    for key,g in frame.groupby(keys,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        rows.append(dict(zip(keys,key))|metrics(g,weighted))
    return pd.DataFrame(rows)


def per_pixel(frame):
    good=frame[np.isfinite(frame.observed)&np.isfinite(frame.prediction)].copy()
    good['_error']=good.prediction-good.observed
    good['_abs']=abs(good['_error']);good['_sq']=good['_error']**2
    groups=good.groupby('pixel_id')
    result=groups.agg(n=('prediction','size'),mae=('_abs','mean'),mse=('_sq','mean'),bias=('_error','mean'))
    result['rmse']=np.sqrt(result.mse)
    variance=groups['observed'].var(ddof=0)
    result['r2']=(1-result.mse/variance).where((result.n>1)&(variance*result.n>1e-12))
    result['observed_sd']=groups['observed'].std(ddof=0)
    result['predicted_sd']=groups['prediction'].std(ddof=0)
    result['observed_mean']=groups['observed'].mean()
    result['sd_ratio']=result.predicted_sd/result.observed_sd.where(result.observed_sd.gt(1e-8))
    available=frame.groupby('pixel_id').size().rename('available')
    result=result.join(available,how='outer');result['coverage']=result.n.fillna(0)/result.available
    static=frame.groupby('pixel_id')[['latitude','longitude','landcover','macroclimate','region_id','analysis_region']].first()
    return result.join(static).reset_index()


def block_bootstrap(frame,metric='mae',repeats=300,side=10,seed=2026,weighted=False):
    """Fixed fitted model and years; resample geographic blocks, never individual years."""
    f=frame[np.isfinite(frame.observed)&np.isfinite(frame.prediction)].copy()
    point=metrics(f,weighted).get(metric,np.nan)
    block=(f.pixel_id//720//side)*(720//side+1)+(f.pixel_id%720//side)
    w=np.maximum(np.cos(np.radians(f.latitude)),1e-8) if weighted else np.ones(len(f))
    error=f.prediction-f.observed
    value=abs(error) if metric=='mae' else error**2 if metric=='rmse' else error
    if repeats<1:
        return dict(metric=metric,estimate=point,blocks=int(pd.Series(block).nunique()),lower=np.nan,upper=np.nan,
            conditioning='fixed model, dates and target support; geographic block bootstrap',status='disabled_or_insufficient_blocks')
    totals=pd.DataFrame(dict(block=block,den=w,num=w*value)).groupby('block').sum()
    result=dict(metric=metric,estimate=point,blocks=len(totals),lower=np.nan,upper=np.nan,
        conditioning='fixed model, dates and target support; geographic block bootstrap')
    if repeats<1 or len(totals)<5:return result|dict(status='disabled_or_insufficient_blocks')
    rng=np.random.default_rng(seed);values=[]
    a=totals[['num','den']].to_numpy()
    for _ in range(repeats):
        sampled=a[rng.integers(len(a),size=len(a))].sum(axis=0);v=sampled[0]/sampled[1]
        values.append(np.sqrt(v) if metric=='rmse' else v)
    return result|dict(lower=float(np.quantile(values,.025)),upper=float(np.quantile(values,.975)),status='ok')


def distance_to_train(target,train):
    from scipy.spatial import cKDTree
    t=target[['pixel_id','latitude','longitude']].drop_duplicates('pixel_id').copy()
    r=train[['pixel_id','latitude','longitude']].drop_duplicates('pixel_id')
    if r.empty:
        t['distance_train_km']=np.nan;t['grid_steps_to_train']=np.nan;return t
    def xyz(f):
        lat=np.radians(f.latitude.to_numpy());lon=np.radians(f.longitude.to_numpy())
        return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    chord=cKDTree(xyz(r)).query(xyz(t))[0]
    t['distance_train_km']=2*6371*np.arcsin(np.clip(chord/2,0,1))
    coords=np.column_stack([r.pixel_id//720,r.pixel_id%720])
    tree=cKDTree(np.concatenate([coords,coords+[0,720],coords-[0,720]]))
    t['grid_steps_to_train']=tree.query(np.column_stack([t.pixel_id//720,t.pixel_id%720]),p=np.inf)[0]
    return t


def baselines(train,test):
    """TRAIN-only pixel means, linear interpolation, persistence or ecological mean."""
    results={}
    if train.empty:return results
    means=train.groupby('pixel_id')['observed'].mean();global_mean=train.observed.mean()
    ecological=train.groupby(['landcover','macroclimate'])['observed'].mean()
    values=means.reindex(test.pixel_id).to_numpy()
    fallback=ecological.reindex(pd.MultiIndex.from_frame(test[['landcover','macroclimate']])).to_numpy()
    values=np.where(np.isfinite(values),values,np.where(np.isfinite(fallback),fallback,global_mean))
    results['train_mean']=values
    reference=train.sort_values(['pixel_id','time'])
    dtype=np.dtype([('pixel','int64'),('date','int64')])
    x=np.empty(len(reference),dtype=dtype);q=np.empty(len(test),dtype=dtype)
    x['pixel']=reference.pixel_id.to_numpy();q['pixel']=test.pixel_id.to_numpy()
    x['date']=reference.time.to_numpy(dtype='datetime64[ns]').view('int64')
    q['date']=test.time.to_numpy(dtype='datetime64[ns]').view('int64')
    positions=np.searchsorted(x,q,side='right')
    before=np.clip(positions-1,0,len(x)-1);after=np.clip(positions,0,len(x)-1)
    has_before=(positions>0)&(x['pixel'][before]==q['pixel'])
    has_after=(positions<len(x))&(x['pixel'][after]==q['pixel'])
    y=reference.observed.to_numpy();linear=values.copy();persistent=values.copy()
    persistent[has_before]=y[before[has_before]]
    linear[has_before]=y[before[has_before]]
    only_after=has_after&~has_before;linear[only_after]=y[after[only_after]]
    both=has_before&has_after
    width=x['date'][after[both]]-x['date'][before[both]]
    fraction=(q['date'][both]-x['date'][before[both]])/width
    linear[both]=y[before[both]]+fraction*(y[after[both]]-y[before[both]])
    results['linear_interpolation']=linear
    results['last_available']=persistent
    return results
