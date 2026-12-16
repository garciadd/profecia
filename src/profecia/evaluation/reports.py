"""Single-model reports and explicit cross-model comparisons. No inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .metrics import metrics, per_pixel
from .plots import load_predictions
from profecia.visualization.plots import background


def paired(frame):
    return frame[np.isfinite(frame.observed) & np.isfinite(frame.prediction)].copy()


def metric_text(frame, weighted=False):
    m=metrics(frame,weighted)
    return '\n'.join([f"N = {m['n']:,}",f"MAE = {m['mae']:.3f}",f"RMSE = {m['rmse']:.3f}",f"MSE = {m['mse']:.3f}",
        f"Bias = {m['bias']:+.3f}",f"R² = {m['r2']:.3f}"])


def density_axis(ax, frame, weighted=False, title='Observed vs predicted'):
    g=paired(frame)
    if g.empty:
        ax.text(.5,.5,'No finite pairs',ha='center',transform=ax.transAxes);return
    s=g.sample(min(30000,len(g)),random_state=2026)
    hist,xe,ye=np.histogram2d(g.observed,g.prediction,bins=100)
    ix=np.clip(np.searchsorted(xe,s.observed,side='right')-1,0,99)
    iy=np.clip(np.searchsorted(ye,s.prediction,side='right')-1,0,99)
    points=ax.scatter(s.observed,s.prediction,c=np.log1p(hist[ix,iy]),s=5,cmap='viridis',rasterized=True)
    lo=min(g.observed.min(),g.prediction.min());hi=max(g.observed.max(),g.prediction.max())
    if hi==lo:lo-=.1;hi+=.1
    ax.plot([lo,hi],[lo,hi],'k--',lw=1)
    ax.set(xlabel='Observed LAI',ylabel='Predicted LAI',title=title)
    ax.text(.03,.97,metric_text(frame,weighted),transform=ax.transAxes,va='top',fontsize=9,
        bbox=dict(facecolor='white',alpha=.9,edgecolor='0.7'))
    ax.figure.colorbar(points,ax=ax,label='log(1 + count); density of all finite pairs')


def density_residuals(frame, title='General results', weighted=False):
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    density_axis(axes[0],frame,weighted)
    g=paired(frame);axes[1].hist(g.prediction-g.observed,bins=60,color='#477d99')
    axes[1].axvline(0,color='black',ls='--',lw=1)
    axes[1].set(xlabel='Prediction − observation (LAI)',ylabel='Count',title='Residual distribution')
    fig.suptitle(title);fig.tight_layout();return fig


def year_metrics(frame, weighted=False):
    return pd.DataFrame([dict(year=int(y),**metrics(g,weighted)) for y,g in frame.groupby('year')])


def select_years(frame, maximum=5, strategy='best_worst', weighted=False):
    """All years for short gaps; deterministic low/high MAE examples otherwise."""
    if isinstance(maximum,bool) or maximum<1:raise ValueError('maximum must be positive')
    table=year_metrics(frame,weighted).dropna(subset=['mae']).sort_values('year')
    if len(table)<=maximum:return table.year.tolist()
    if strategy=='even':
        return table.iloc[np.unique(np.linspace(0,len(table)-1,maximum).round().astype(int))].year.tolist()
    if strategy!='best_worst':raise ValueError('strategy: best_worst / even')
    rank=table.sort_values(['mae','year'],na_position='last').year.tolist()
    selected=[]
    while len(selected)<maximum:
        selected.append(rank.pop(0))
        if rank and len(selected)<maximum:selected.append(rank.pop())
    return sorted(selected)


def _mean(frame, column, weighted=False):
    g=frame[np.isfinite(frame[column])].copy()
    if not weighted:return g.groupby('time')[column].mean()
    g['_w']=np.maximum(np.cos(np.radians(g.latitude)),1e-8)
    g['_v']=g[column]*g['_w']
    sums=g.groupby('time')[['_v','_w']].sum()
    return sums._v/sums._w


def global_series(frame, context, weighted=False, baselines=True):
    fig,ax=plt.subplots(figsize=(13,6))
    full=_mean(context,'observed',weighted);g=paired(frame)
    ax.plot(full.index,full,color='.6',label='Observed context · same target pixels',lw=1.5)
    for field,name,color in [('observed','Observed TEST','#267c53'),('prediction','Predicted TEST','#b33445')]:
        values=_mean(g,field,weighted);ax.plot(values.index,values,'o-',ms=4,color=color,label=name,lw=2)
    labels={'baseline_train_mean':'Pixel TRAIN mean (reference)',
            'baseline_linear_interpolation':'TRAIN linear interpolation (reference)'}
    if baselines:
        for field,name in labels.items():
            if field in g:
                values=_mean(g,field,weighted);ax.plot(values.index,values,ls=':',label=name)
    if len(g):
        spacing=pd.Timedelta(days=183 if context.time.dt.month.nunique()==1 else 15)
        ax.axvspan(g.time.min()-spacing,g.time.max()+spacing,color='#b33445',alpha=.07,label='TEST gap')
    ax.set(xlabel='Date',ylabel='LAI · '+('area-weighted' if weighted else 'unweighted')+' mean',
        title='Global mean reconstruction · opposing local errors can cancel')
    ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout();return fig


def pixel_statistics(frame):
    f=frame.copy()
    for key in ['landcover','macroclimate','region_id','analysis_region']:
        if key not in f:f[key]=0
    return per_pixel(f)


def map_scale(frame, metric):
    table=pixel_statistics(frame)
    if metric=='r2':return (-1.,1.)
    values=table[metric].abs() if metric=='bias' else table[metric]
    bound=float(values.quantile(.99))
    return (0.,max(bound,1e-8) if np.isfinite(bound) else 1.)


def error_map(frame, metric='rmse', title='All TEST dates', scale=None):
    table=pixel_statistics(frame);fig,ax=plt.subplots(figsize=(13,5.5));background(ax)
    v=table[metric].abs() if metric=='bias' else table[metric]
    lower,upper=scale or map_scale(frame,metric)
    finite=np.isfinite(v)
    ax.scatter(table.loc[~finite,'longitude'],table.loc[~finite,'latitude'],s=10,marker='s',c='.65',linewidths=0)
    plot=ax.scatter(table.loc[finite,'longitude'],table.loc[finite,'latitude'],c=v[finite],s=10,marker='s',
        cmap='RdYlGn' if metric=='r2' else 'RdYlGn_r',vmin=lower,vmax=upper,linewidths=0)
    unit='R²' if metric=='r2' else ('Absolute bias (LAI)' if metric=='bias' else metric.upper()+(' (LAI²)' if metric=='mse' else ' (LAI)'))
    fig.colorbar(plot,ax=ax,label=unit,extend='both' if metric=='r2' else 'max')
    note='R² ≤ −1 shown red; undefined R² grey' if metric=='r2' else 'Scale fixed across selected years; upper limit = full-gap P99'
    ax.set_title(f'{title} · {unit}\nGreen = better; red = worse · {note}')
    fig.tight_layout();return fig


def absolute_error_maps(frame, years):
    """Annual pixel MAE; on annual inputs this equals that date's absolute error."""
    for year in years:
        yield int(year),error_map(frame[frame.year.eq(year)],'mae',f'{year} · pixel mean absolute error',map_scale(frame,'mae'))


def regional_report(frame, region, weighted=False):
    f=frame[frame.analysis_region.eq(region)].copy()
    if f.empty:raise ValueError('Selected region has no evaluation observations')
    fig,axes=plt.subplots(1,3,figsize=(18,5),gridspec_kw={'width_ratios':[1.1,1.3,1.6]})
    ax=axes[0];background(ax);ax.set_xlim(-180,180);ax.set_ylim(-60,85)
    pixels=f.drop_duplicates('pixel_id')
    ax.scatter(pixels.longitude,pixels.latitude,c='#b33445',s=14,marker='s',linewidths=0)
    ax.scatter([pixels.longitude.mean()],[pixels.latitude.mean()],s=150,facecolors='none',edgecolors='black')
    ax.set_title(f'Region {region} · {len(pixels)} pixels')
    density_axis(axes[1],f,weighted,'Region · TEST only')
    g=paired(f)
    for column,color,name in [('observed','#267c53','Observed'),('prediction','#b33445','Predicted')]:
        series=_mean(g,column,weighted);axes[2].plot(series.index,series,'o-',color=color,label=name)
    axes[2].set(xlabel='Evaluated date',ylabel='Mean LAI',title='Region mean · evaluated years only')
    axes[2].legend();axes[2].grid(alpha=.2);fig.autofmt_xdate();fig.tight_layout();return fig


def variability_report(frame):
    table=pixel_statistics(frame);table=table[table.n.ge(2)]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    axes[0].scatter(table.observed_sd,table.rmse,s=5,alpha=.25,rasterized=True)
    axes[0].set(xlabel='Observed temporal SD (LAI)',ylabel='Temporal RMSE (LAI)',title='One point per pixel · absolute error')
    axes[1].scatter(table.observed_sd,table.predicted_sd,s=5,alpha=.25,rasterized=True)
    largest=max(float(table[['observed_sd','predicted_sd']].max().max()),.01) if len(table) else .01
    axes[1].plot([0,largest],[0,largest],'k--',lw=1,label='Equal variability')
    axes[1].set(xlabel='Observed temporal SD (LAI)',ylabel='Predicted temporal SD (LAI)',title='Above line: too variable · below: too smooth')
    axes[1].legend()
    count=frame.groupby('pixel_id').time.nunique().median()
    fig.suptitle(f'TEST variability · median {count:g} dates/pixel · short series give unstable SD estimates')
    fig.tight_layout();return fig


def compare_sources(prediction_dirs, metric='mae', common=True, weighted=False):
    """Metrics on shared finite sample IDs within each case; never refit/analyze models."""
    entries=[]
    for directory in prediction_dirs:
        path=Path(directory);info=json.loads((path/'prediction.json').read_text())
        frame=paired(pd.read_parquet(path/'predictions.parquet'))
        entries.append((info,frame,path))
    if len({(i['master_directory'],i['split_directory'],i.get('role','TEST')) for i,_,_ in entries})!=1:
        raise ValueError('Compare the same master, split and role in one report')
    keys=[(i['case'],i.get('model_label',i['model'])) for i,_,_ in entries]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate case/model labels; select one source per label')
    supports={}
    for info,frame,_ in entries:
        case=info['case'];ids=set(frame.sample_id)
        supports[case]=ids if case not in supports else supports[case]&ids
    rows=[]
    for info,frame,path in entries:
        used=frame[frame.sample_id.isin(supports[info['case']])] if common else frame
        case_info=json.loads((Path(info['split_directory'])/info['case']/'metadata.json').read_text())
        size=next((v for k,v in case_info['parameters'].items() if k in ['years','test_years','pixels_per_gap']),np.nan)
        rows.append(dict(case=info['case'],model=info.get('model_label',info['model']),size=size,
            **metrics(used,weighted),full_n=len(frame),support='shared within case' if common else 'own finite support',source=str(path)))
    return pd.DataFrame(rows)


def model_bars(table, metric='mae'):
    cases=list(dict.fromkeys(table.case));columns=min(2,len(cases));rows=int(np.ceil(len(cases)/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(7*columns,4.8*rows),squeeze=False)
    for ax in axes.flat[len(cases):]:ax.set_visible(False)
    for case,ax in zip(cases,axes.flat):
        g=table[table.case.eq(case)].sort_values(metric,ascending=metric!='r2')
        ax.bar(g.model,g[metric],color='#477d99');ax.tick_params(axis='x',rotation=35)
        ax.set(title=case,xlabel='Model family',ylabel=metric.upper())
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Model comparison · '+str(table.support.iloc[0]));fig.tight_layout();return fig


def size_curves(table, metric='mae'):
    fig,ax=plt.subplots(figsize=(10,5))
    for model,g in table.groupby('model'):
        g=g.sort_values('size');ax.plot(g['size'],g[metric],'o-',label=model)
    ax.set(xlabel='Gap size (years or pixels)',ylabel=metric.upper(),title='Gap-size comparison · target dates/locations can differ')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();return fig


def residual_histograms(prediction_dirs, case, bins=60):
    data=[]
    for directory in prediction_dirs:
        path=Path(directory);info=json.loads((path/'prediction.json').read_text())
        if info['case']!=case:continue
        f=paired(pd.read_parquet(path/'predictions.parquet'))
        data.append((info.get('model_label',info['model']),f))
    if not data:raise ValueError('No predictions for this case')
    ids=set.intersection(*(set(f.sample_id) for _,f in data))
    arrays=[(name,(f.loc[f.sample_id.isin(ids),'prediction']-f.loc[f.sample_id.isin(ids),'observed']).to_numpy()) for name,f in data]
    all_values=np.concatenate([a for _,a in arrays])
    edges=np.histogram_bin_edges(all_values,bins=bins)
    fig,ax=plt.subplots(figsize=(11,5))
    for name,values in arrays:
        if len(values):ax.hist(values,bins=edges,histtype='step',density=True,lw=1.5,label=name)
    ax.axvline(0,color='black',ls='--',lw=1);ax.legend()
    ax.set(xlabel='Prediction − observation (LAI)',ylabel='Probability density',title=f'{case} · residuals on shared finite observations')
    fig.tight_layout();return fig
