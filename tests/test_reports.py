import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from profecia.evaluation import reports


def frame():
    f=pd.DataFrame({'pixel_id':np.tile([1,2],15),'year':np.repeat(np.arange(2000,2015),2)})
    f['sample_id']=np.arange(len(f));f['time']=pd.to_datetime(f.year.astype(str)+'-01-01')
    f['observed']=1.+f.pixel_id*.1+np.arange(len(f))*.01
    f['prediction']=f.observed+(f.year-2000)*.02
    f['latitude']=20.;f['longitude']=30.;f['analysis_region']=0
    return f


def test_year_selection_and_year_specific_metrics():
    f=frame()
    assert reports.select_years(f[f.year.le(2002)])==[2000,2001,2002]
    selected=reports.select_years(f,5)
    assert len(selected)==5 and 2000 in selected and 2014 in selected
    table=reports.year_metrics(f).set_index('year')
    assert np.isclose(table.loc[2002,'mae'],.04)
    fig=reports.density_residuals(f[f.year.eq(2002)])
    assert any('MAE = 0.040' in t.get_text() for t in fig.axes[0].texts)
    plt.close(fig)


def test_colors_full_world_and_regional_test_only():
    f=frame()
    for metric,cmap in [('rmse','RdYlGn_r'),('r2','RdYlGn')]:
        fig=reports.error_map(f,metric)
        assert fig.axes[0].collections[-1].cmap.name==cmap
        plt.close(fig)
    fig=reports.regional_report(f,0)
    assert fig.axes[0].get_xlim()==(-180.,180.)
    assert fig.axes[0].get_ylim()==(-60.,85.)
    series_axes=[ax for ax in fig.axes if ax.get_title()=='Region mean · evaluated years only'][0]
    assert len(series_axes.lines[0].get_xdata())==15
    plt.close(fig)
    context=f.copy();context['time']=context.time-pd.DateOffset(years=20)
    fig=reports.global_series(f,context)
    assert len(fig.axes)==1
    plt.close(fig)


def test_comparison_uses_common_finite_pairs_and_bars(tmp_path):
    f=frame();paths=[]
    split=tmp_path/'splits'/'fixture';(split/'years_15').mkdir(parents=True)
    (split/'years_15'/'metadata.json').write_text(json.dumps({'parameters':{'years':15}}))
    for i,name in enumerate(['A','B']):
        directory=tmp_path/name;directory.mkdir();paths.append(directory)
        g=f.copy()
        if i:g.loc[0,'prediction']=np.nan
        g.to_parquet(directory/'predictions.parquet')
        (directory/'prediction.json').write_text(json.dumps(dict(case='years_15',model=name,
            master_directory=str(tmp_path),split_directory=str(split))))
    table=reports.compare_sources(paths)
    assert table.n.tolist()==[29,29] and table.full_n.tolist()==[30,29]
    fig=reports.model_bars(table)
    assert len(fig.axes[0].patches)==2 and len(fig.axes[0].lines)==0
    plt.close(fig)
    fig=reports.residual_histograms(paths,'years_15');plt.close(fig)


def test_comparison_notebook_only_reads_raw_predictions(tmp_path,monkeypatch):
    from profecia.evaluation import SavedEvaluationSession
    import profecia.training.inputs as inputs
    def forbidden(*args,**kwargs):raise AssertionError('Comparison must not load weights or analyze individual models')
    monkeypatch.setattr(SavedEvaluationSession,'analyze',forbidden)
    monkeypatch.setattr(inputs,'load_fitted',forbidden)
    root=tmp_path/'predictions'/'fixture';split=tmp_path/'splits'/'fixture'
    (split/'years_15').mkdir(parents=True)
    (split/'years_15'/'metadata.json').write_text(json.dumps({'parameters':{'years':15}}))
    for model in ['A','B']:
        folder=root/'years_15'/model/'prediction_v1';folder.mkdir(parents=True)
        frame().to_parquet(folder/'predictions.parquet')
        (folder/'prediction.json').write_text(json.dumps(dict(case='years_15',model=model,
            master_directory=str(tmp_path),split_directory=str(split))))
    path=Path(__file__).parents[1]/'notebooks/08_comparar_resultados.ipynb';env={}
    for i,c in enumerate(json.loads(path.read_text())['cells']):
        if c['cell_type']=='code':
            code=''.join(c['source'])
            code=code.replace('/storage/profecia/outputs/annual_real_1982_2022_A2/predictions/tgap_1995',str(root))
            code=code.replace("CASES = ['years_03']","CASES = ['years_15']")
            code=code.replace("MODELS = ['MLP','CNN1D','CNN2D','LSTM','CONVLSTM']","MODELS = ['A','B']")
            code=code.replace("PREDICTION_NAME = 'tgap_predictions_v1'","PREDICTION_NAME = 'prediction_v1'")
            exec(compile(code,str(path)+':'+str(i),'exec'),env)
    assert len(env['comparison'])==2
    assert (env['OUTPUT']/'comparison.csv').is_file()
    assert len(list((env['OUTPUT']/'figures').glob('*.png')))==3
