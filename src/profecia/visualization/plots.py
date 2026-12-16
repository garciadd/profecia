"""Maps and learning curves for inspecting saved workflow products."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from profecia.splitting.dataset import mask_path

COLORS={'TRAIN':'#287d52','TEST':'#bb2948','BUFFER':'#efb22d','EXCLUDED':'#cccccc','VALIDATION':'#2879b9','CV_BUFFER':'#efb22d'}


def background(ax):
    ax.set_facecolor('#e1eff4')
    from shapely.geometry import shape
    raw=json.loads((Path(__file__).parent/'assets/ne_110m_land.geojson').read_text())
    for feature in raw['features']:
        g=shape(feature['geometry'])
        for p in (g.geoms if g.geom_type=='MultiPolygon' else [g]):
            x,y=p.exterior.xy;ax.fill(x,y,color='#e7e4dc',zorder=0,linewidth=0)
    ax.set(xlim=(-180,180),ylim=(-90,90),xlabel='Longitud',ylabel='Latitud')


def partition(split_root,case,mask=None,date=None):
    root=Path(split_root)
    mask=pd.read_parquet(mask_path(root,case)) if mask is None else mask
    if date is None:
        dates=mask.loc[mask.role.isin(['TEST','VALIDATION']),'time']
        date=dates.min() if len(dates) else mask.time.min()
    m=mask[mask.time.eq(pd.Timestamp(date))]
    pixels=pd.read_parquet(root/'pixels.parquet')
    p=pixels.merge(m[['pixel_id','role']],on='pixel_id',validate='one_to_one')
    names=[name for name in COLORS if name in p.role.unique()]
    fig,ax=plt.subplots(figsize=(13,5));background(ax)
    ax.scatter(p.longitude,p.latitude,c=p.role.map({n:i for i,n in enumerate(names)}),cmap=ListedColormap([COLORS[n] for n in names]),vmin=-.5,vmax=len(names)-.5,s=10,marker='s',linewidths=0)
    ax.legend(handles=[Patch(color=COLORS[n],label=f'{n}: {p.role.eq(n).sum():,}') for n in names],ncol=3,loc='lower left')
    ax.set_title(f'{case} · {pd.Timestamp(date).date()} · pixels by role')
    fig.tight_layout();return fig


def timeline(split_root,case,mask=None):
    m=pd.read_parquet(mask_path(split_root,case)) if mask is None else mask
    table=m.groupby(['time','role']).size().unstack(fill_value=0)
    names=[n for n in COLORS if n in table]
    dates=pd.DatetimeIndex(table.index)
    last=dates[-1]+(pd.offsets.YearBegin() if len(dates)==1 or dates.month.nunique()==1 else pd.offsets.MonthBegin())
    edges=dates.append(pd.DatetimeIndex([last]))
    fig,ax=plt.subplots(figsize=(12,4))
    cumulative=np.zeros(len(edges))
    for name in names:
        values=np.r_[table[name].to_numpy(),table[name].iloc[-1]]
        ax.fill_between(edges,cumulative,cumulative+values,step='post',color=COLORS[name],label=name)
        cumulative+=values
    ax.legend()
    ax.set(title=case+' · partition by date',ylabel='Observaciones',xlabel='Fecha')
    ax.figure.tight_layout();return ax.figure


def learning(history,title='Entrenamiento'):
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(history.step,history.train_mse,label='TRAIN: muestra fija')
    if history.val_mse.notna().any():
        ax.plot(history.step,history.val_mse,label='VALIDATION interna')
        ax.axvline(history.loc[history.val_mse.idxmin(),'step'],color='grey',ls='--',label='Best validation MSE')
    ax.set(title=title,xlabel='Epoch / iteration / trees',ylabel='MSE (unidades del objetivo²)')
    ax.legend();fig.tight_layout();return fig
