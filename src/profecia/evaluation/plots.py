"""Figures shown on demand; saving is opt-in. Plot sampling never changes metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from profecia.visualization.plots import background
from .metrics import metrics


def load_predictions(folder, columns=None):
    """Join immutable inference with compact diagnostics; accept legacy full tables."""
    folder=Path(folder)
    frame=pd.read_parquet(folder/'predictions.parquet')
    diagnostic=folder/'diagnostics.parquet'
    if diagnostic.is_file():
        derived=pd.read_parquet(diagnostic)
        fields=['sample_id']+[c for c in derived if c!='sample_id' and c not in frame]
        frame=frame.merge(derived[fields],on='sample_id',how='left',validate='one_to_one')
    return frame if columns is None else frame[columns]


def load_observed_context(folder):
    folder=Path(folder);info=json.loads((folder/'evaluation.json').read_text())
    context=pd.read_parquet(folder/info.get('observed_context_file','observed_context.parquet'))
    if 'is_target_pixel' in context:context=context[context.is_target_pixel].copy()
    side=info['analysis']['region_block_side_pixels']
    context['analysis_region']=(context.pixel_id//720//side)*(720//side+1)+context.pixel_id%720//side
    return context




def scatter_residuals(folder):
    folder=Path(folder);f=load_predictions(folder);g=f[np.isfinite(f.observed)&np.isfinite(f.prediction)]
    s=g.sample(min(30000,len(g)),random_state=2026)
    hist,xe,ye=np.histogram2d(g.observed,g.prediction,bins=100)
    ix=np.clip(np.searchsorted(xe,s.observed,side='right')-1,0,99);iy=np.clip(np.searchsorted(ye,s.prediction,side='right')-1,0,99)
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    points=ax[0].scatter(s.observed,s.prediction,c=np.log1p(hist[ix,iy]),s=5,cmap='viridis',rasterized=True)
    lo=min(g.observed.min(),g.prediction.min());hi=max(g.observed.max(),g.prediction.max())
    ax[0].plot([lo,hi],[lo,hi],'k--',lw=1);ax[0].set(xlabel='Observed LAI',ylabel='Predicted LAI',title='Density scatter (display sample ≤30,000)')
    fig.colorbar(points,ax=ax[0],label='log(1 + cell count), full evaluation support')
    ax[1].hist(g.residual,bins=60,color='#477d99');ax[1].axvline(0,color='k',ls='--');ax[1].set(xlabel='Prediction − observation',ylabel='Count',title='Residuals · full evaluation support')
    fig.suptitle(('General results'));fig.tight_layout();return fig


def maps(folder,metric='rmse'):
    f=pd.read_csv(Path(folder)/'tables/by_pixel.csv')
    fig,ax=plt.subplots(figsize=(12,5));background(ax)
    v=f[metric];limit=float(abs(v).quantile(.99)) if len(v) else 1
    p=ax.scatter(f.longitude,f.latitude,c=v,s=12,marker='s',cmap='RdBu_r' if metric=='bias' else 'magma',
        vmin=-limit if metric=='bias' else 0,vmax=max(limit,1e-8),linewidths=0)
    fig.colorbar(p,ax=ax,label=metric+' (LAI)');ax.set_title(('Per-pixel '+metric+' over evaluated dates · color clipped at P99'))
    fig.tight_layout();return fig


def date_maps(folder, requested=None):
    folder=Path(folder);f=load_predictions(folder);info=json.loads((folder/'evaluation.json').read_text())
    dates=sorted(f.time.unique());requested=info['analysis']['map_dates'] if requested is None else requested
    if requested=='all':chosen=dates
    else:
        lookup={'first':dates[0],'middle':dates[len(dates)//2],'last':dates[-1]}
        chosen=list(dict.fromkeys(lookup[v] if v in lookup else pd.Timestamp(v).to_datetime64() for v in requested))
    limit=max(float(abs(f.residual).quantile(.99)),1e-8)
    for date in chosen:
        g=f[f.time.eq(pd.Timestamp(date))]
        if g.empty:continue
        fig,ax=plt.subplots(figsize=(12,5));background(ax)
        p=ax.scatter(g.longitude,g.latitude,c=abs(g.residual),cmap='magma',s=12,marker='s',vmin=0,vmax=limit,linewidths=0)
        fig.colorbar(p,ax=ax,label='Absolute error (LAI); one observation per pixel/date')
        ax.set_title((str(pd.Timestamp(date).date())+' · fixed color scale, clipped at P99'))
        fig.tight_layout();yield fig


def error_by_date(folder):
    folder=Path(folder);f=pd.read_csv(folder/'tables/by_date.csv',parse_dates=['time']);info=json.loads((folder/'evaluation.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for m in ['mae','rmse']:axes[0].plot(f.time,f[m],marker='o',ms=3,label=m.upper())
    axes[0].set(xlabel='Date',ylabel='LAI',title='Error by evaluated date');axes[0].legend()
    position=np.arange(1,len(f)+1)
    axes[1].plot(position,f.mae,'o-',ms=3,label='MAE');axes[1].plot(position,f.bias,'o-',ms=3,label='Bias');axes[1].axhline(0,color='grey',lw=.7)
    axes[1].set(xlabel='Steps after selected cutoff' if info['mode']=='t-forward' else 'Position inside selected gap',ylabel='LAI');axes[1].legend()
    fig.suptitle(('Temporal error evolution'));fig.autofmt_xdate();fig.tight_layout();return fig


def series(folder,region=None):
    folder=Path(folder);info=json.loads((folder/'evaluation.json').read_text());observed=load_observed_context(folder);pred=load_predictions(folder)
    if region is not None:
        observed=observed[observed.analysis_region.eq(region)];pred=pred[pred.analysis_region.eq(region)]
    if pred.empty:raise ValueError('Region has no predictions')
    # Pair observations and predictions on the same finite support inside TEST.
    paired=pred[np.isfinite(pred.observed)&np.isfinite(pred.prediction)]
    obs=observed.groupby('time')['observed'].mean();prediction=paired.groupby('time').prediction.mean()
    paired_obs=paired.groupby('time')['observed'].mean()
    fig,axes=plt.subplots(1,2,figsize=(13,4),gridspec_kw={'width_ratios':[1,3]})
    background(axes[0]);points=pred[['pixel_id','longitude','latitude']].drop_duplicates('pixel_id')
    axes[0].scatter(points.longitude,points.latitude,c='#b33445',s=8,marker='s')
    if region is not None:
        axes[0].set_xlim(points.longitude.min()-2,points.longitude.max()+2);axes[0].set_ylim(points.latitude.min()-2,points.latitude.max()+2)
    axes[1].plot(obs.index,obs.values,color='grey',label='Observed context (same target pixels)')
    axes[1].plot(paired_obs.index,paired_obs.values,color='#267c53',label='Observed on paired evaluation support')
    axes[1].plot(prediction.index,prediction.values,color='#b33445',label='Predicted TEST')
    first,last=pred.time.min(),pred.time.max()
    spacing=pd.Timedelta(days=183 if observed.time.dt.month.nunique()==1 else 15)
    axes[1].axvspan(first-spacing,last+spacing,color='#b33445',alpha=.08,label='Evaluated date range')
    for c in [c for c in pred if c.startswith('baseline_')]:
        if c in ['baseline_train_mean','baseline_linear_interpolation','baseline_ecological_train_mean']:
            b=pred.groupby('time')[c].mean();axes[1].plot(b.index,b.values,ls=':',alpha=.7,label=c.replace('baseline_',''))
    axes[1].legend(fontsize=8);axes[1].set(xlabel='Date',ylabel='LAI · unweighted pixel mean')
    fig.suptitle(('Region '+str(region) if region is not None else 'Global mean series: cancellation can hide local errors'))
    fig.tight_layout();return fig


def variability(folder):
    folder=Path(folder);f=pd.read_csv(folder/'tables/by_pixel.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(f.observed_sd,f.rmse,s=6,alpha=.4);axes[0].set(xlabel='Observed SD over evaluated dates',ylabel='RMSE (LAI)',title='Descriptive TEST variability vs absolute error')
    axes[1].scatter(f.observed_sd,f.predicted_sd,s=6,alpha=.4);limit=max(f.observed_sd.max(),f.predicted_sd.max(),.01)
    axes[1].plot([0,limit],[0,limit],'k--');axes[1].set(xlabel='Observed SD',ylabel='Predicted SD',title='Invented variability or oversmoothing?')
    fig.suptitle(('Low-variability diagnostic; single-date SD is uninformative'));fig.tight_layout();return fig


def distance_curve(folder):
    path=Path(folder)/'tables/by_distance.csv'
    if not path.exists():return None
    f=pd.read_csv(path);fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(f.band_start_km,f.mae,'o-',label='MAE');ax.fill_between(f.band_start_km,f.lower,f.upper,alpha=.2,label='95% spatial block bootstrap, where available')
    for _,r in f.iterrows():ax.annotate(f"n={int(r.pixels)}",(r.band_start_km,r.mae),fontsize=8,xytext=(0,8),textcoords='offset points')
    ax.set(xlabel='Band start · distance to actual model TRAIN centers (km)',ylabel='MAE (LAI)',title=('Distance/error association; not a causal effect'));ax.legend(fontsize=8);fig.tight_layout();return fig


def comparison(table,common=False):
    fig,ax=plt.subplots(figsize=(10,4));field='common_mae' if common else 'mae'
    for name,g in table.groupby('model'):
        g=g.sort_values('size');ax.plot(g['size'],g[field],marker='o',label=name)
    ax.set(xlabel='Gap size (pixels or years, according to selected experiment)',ylabel='MAE (LAI)',title=('Common target support' if common else 'Full support of each gap'))
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();return fig


def show(fig,folder,name,save=False):
    if fig is None:return
    if save:
        path=Path(folder)/'figures';path.mkdir(exist_ok=True,parents=True);fig.savefig(path/(name+'.png'),dpi=150)
    plt.show();plt.close(fig)


def distance_map(folder):
    frame=load_predictions(folder,columns=['pixel_id','latitude','longitude','distance_train_km']).drop_duplicates('pixel_id')
    fig,ax=plt.subplots(figsize=(12,5));background(ax)
    points=ax.scatter(frame.longitude,frame.latitude,c=frame.distance_train_km,cmap='viridis',marker='s',s=12,linewidths=0)
    fig.colorbar(points,ax=ax,label='Distance to actual model TRAIN centers (km)')
    ax.set_title(('Geographic separation from model TRAIN'));fig.tight_layout();return fig


def ecology(folder):
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,field in zip(axes,['landcover','macroclimate']):
        table=pd.read_csv(Path(folder)/'tables'/('by_'+field+'.csv')).sort_values('mae')
        ax.barh(table.label.astype(str),table.mae,color='#447e9d');ax.invert_yaxis()
        ax.set(xlabel='MAE (LAI)',title=field+' · full selected support')
    fig.suptitle(('Ecological error ranking; class composition can differ'))
    fig.tight_layout();return fig
