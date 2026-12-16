import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from profecia.data.config import load_config
from profecia.data.master import build_master_table, verify_master
from profecia.data.inspection import read_master, variable_array


def change(project, before, after):
    p=project['config'];p.write_text(p.read_text().replace(before,after))


def test_annual_values_masks_ids_and_missing(project):
    m=build_master_table(project['config'],on_event=None)
    out=project['root']/'out';d=read_master(out)
    assert len(d)==15*3 and m['summary']['pixels']==15
    assert len(d[d.year.eq(2000)])==15
    assert set(d.query('year == 2000').TP)=={366.}
    assert set(d.query('year == 2001').TP)=={365.}
    assert set(d.query('year == 2000').SSRD)=={732.}
    assert d.NDEP.eq(7).all() and d.month.eq(1).all()
    assert str(d.LAI.dtype)=='float32' and str(d.TP.dtype)=='float32'
    assert not d[['pixel_id','time']].duplicated().any()
    assert d.sample_id.eq(d.pixel_id.astype('int64')*10000+d.year).all()
    missing=d.query('year == 2000 and latitude == 0 and longitude == -0.5').iloc[0]
    assert np.isnan(missing.LAI) and not missing.eligible
    assert m['summary']['complete_pixels']==14
    expected=np.nanmean(project['y'][12:24],axis=0)[1,2]
    assert d.query('year == 2001 and latitude == 0.5 and longitude == -1').LAI.iloc[0]==pytest.approx(expected)
    verify_master(out,hashes=True)
    assert not (out/'_work').exists()


def test_exclude_labels_and_binary(project):
    change(project,'exclude_binary=[]','exclude_binary=["bs","ebf"]')
    change(project,'exclude_climate=[]','exclude_climate=["Polar"]')
    change(project,'exclude_landcover=[]','exclude_landcover=["Barren",100]')
    m=build_master_table(project['config'],on_event=None)
    assert m['summary']['pixels']==10
    d=read_master(project['root']/'out')
    assert set(d.landcover)=={20} and set(d.macroclimate)=={1}
    assert m['configuration']['excluded_classes']['landcover']==[90,100]


@pytest.mark.parametrize('kind',['real','anomaly','trend'])
@pytest.mark.parametrize('resolution',['annual','monthly'])
def test_transformations_and_reconstruction(project,kind,resolution):
    change(project,'data_value_type="real"',f'data_value_type="{kind}"')
    change(project,'temporal_resolution="annual"',f'temporal_resolution="{resolution}"')
    m=build_master_table(project['config'],on_event=None)
    out=project['root']/'out';d=read_master(out)
    assert m['summary']['times']==(3 if resolution=='annual' else 36)
    assert str(d.LAI.dtype)=='float32'
    if resolution=='monthly':
        assert d.NDEP.eq(0 if kind in ("anomaly", "trend") else 7).all() and set(d.month)==set(range(1,13))
        assert d.sample_id.nunique()==len(d)
    da=variable_array(out,'LAI')
    assert da.shape==((3 if resolution=='annual' else 36),4,4)
    if kind=='anomaly':
        restored=variable_array(out,'LAI',restore_real=True)
        truth=project['y'].copy();truth[:,0,0]=np.nan
        if resolution=='annual':
            with np.errstate(invalid='ignore'):truth=np.stack([np.nanmean(truth[i:i+12],axis=0) for i in [0,12,24]])
        np.testing.assert_allclose(restored.values,truth,atol=2e-6,equal_nan=True)
    if kind=='trend':
        assert (out/'processed/preprocess/LAI/trend_slope.npy').is_file()
        with pytest.raises(ValueError):variable_array(out,'LAI',restore_real=True)


def test_idempotency_and_configuration_protection(project):
    m=build_master_table(project['config'],on_event=None)
    file=project['root']/'out/processed/master_table.parquet';mtime=file.stat().st_mtime_ns
    assert build_master_table(project['config'],on_event=None)['dataset_id']==m['dataset_id']
    assert file.stat().st_mtime_ns==mtime
    change(project,'exclude_binary=[]','exclude_binary=["bs"]')
    with pytest.raises(ValueError,match='another configuration'):build_master_table(project['config'],on_event=None)
    assert file.stat().st_mtime_ns==mtime


def test_no_dtype_no_unknown_labels_no_optional_land(project):
    change(project,'target_name="LAI"','target_name="LAI"\ndtype="float32"')
    with pytest.raises(ValueError,match='Unknown data fields'):load_config(project['config'])
    change(project,'\ndtype="float32"','')
    change(project,'exclude_climate=[]','exclude_climate=["Atlantis"]')
    with pytest.raises(ValueError,match='unknown class'):load_config(project['config'])
    change(project,'exclude_climate=["Atlantis"]','exclude_climate=[]\nland_mask=false')
    with pytest.raises(ValueError,match='Mask selection'):load_config(project['config'])


def test_failed_build_does_not_publish(project):
    import xarray as xr
    file=project['root']/'raw/T2M.nc'
    ds=xr.load_dataset(file);ds=ds.assign_coords(longitude=ds.longitude+.25);file.unlink();ds.to_netcdf(file,engine='scipy')
    with pytest.raises(ValueError,match='differs'):build_master_table(project['config'],on_event=None)
    assert not (project['root']/'out').exists()
    assert not list(project['root'].glob('.out.tmp-*'))


def test_roi_preserves_global_pixel_identity(project):
    build_master_table(project['config'],on_event=None)
    full=read_master(project['root']/'out')
    change(project,'output_dir="out"','output_dir="roi"')
    change(project,'lat_max=1.5','lat_max=1.0')
    build_master_table(project['config'],on_event=None)
    roi=read_master(project['root']/'roi')
    a=roi.set_index(['latitude','longitude','time']).pixel_id
    b=full.set_index(['latitude','longitude','time']).pixel_id.reindex(a.index)
    np.testing.assert_array_equal(a,b)


def test_tampering_is_detected(project):
    build_master_table(project['config'],on_event=None)
    file=project['root']/'out/processed/grid.json'
    text=file.read_text();file.write_text(text.replace('1.5','1.6'))
    with pytest.raises(ValueError,match='modified'):verify_master(project['root']/'out',hashes=True)


def test_paths_use_single_input_root(project):
    cfg=load_config(project['config'])
    assert not hasattr(cfg,'mask_dir')
    assert not hasattr(cfg, 'project_dir')
    assert cfg.output_dir==project['root']/'out'
    assert (cfg.raw_dir/cfg.mask_files['land_mask']).is_file()
    build_master_table(project['config'],on_event=None)
    assert not (cfg.output_dir/'models').exists()


def test_monthly_duplicate_or_missing_month_fails(project):
    import xarray as xr
    p=project['root']/'raw/TP.nc'
    ds=xr.load_dataset(p)
    ds=ds.assign_coords(time=pd.DatetimeIndex([ds.time.values[0],*ds.time.values[:-1]]))
    p.unlink();ds.to_netcdf(p,engine='scipy')
    with pytest.raises(ValueError,match='Duplicate'):build_master_table(project['config'],on_event=None)
    assert not (project['root']/'out').exists()


def test_multiclass_predictors_expanded(project):
    import xarray as xr
    raw=project['root']/'raw/T2M.nc';ds=xr.load_dataset(raw)
    da=xr.concat([ds.T2M,ds.T2M+1],dim=pd.Index([1,2],name='class')).transpose('time','class','latitude','longitude')
    raw.unlink();da.to_dataset(name='T2M').to_netcdf(raw,engine='scipy')
    m=build_master_table(project['config'],on_event=None)
    d=read_master(project['root']/'out')
    assert 'T2M' not in d and {'T2M_CLASS_1','T2M_CLASS_2'}<=set(d.columns)
    assert d.T2M_CLASS_2.isna().equals(d.T2M_CLASS_1.isna())
    np.testing.assert_allclose((d.T2M_CLASS_2-d.T2M_CLASS_1).dropna(),1,atol=1e-4)


def test_lag_preserves_rows_and_marks_missing(project):
    change(project,'predictor_names=["T2M"','predictor_names=["T2M_LAG_1"')
    build_master_table(project['config'],on_event=None)
    d=read_master(project['root']/'out')
    assert 'T2M_LAG_1' in d and len(d)==45
    # Lag mensual ANTES de agregar, igual que PROFECIA: enero inicial se queda ausente,
    # pero mean anual todavía usa los otros once meses disponibles.
    raw=project['y'][:,1,2]+280
    expected=np.mean(raw[:11])
    got=d.query('year == 2000 and latitude == 0.5 and longitude == -1').T2M_LAG_1.iloc[0]
    assert got==pytest.approx(expected,abs=1e-4)


def test_reuse_identical_data_in_another_directory(project,monkeypatch):
    import profecia.data.master as master
    first=build_master_table(project['config'],on_event=None)
    path=Path(first['output_dir']);before=(path/'processed/master_table.parquet').stat().st_mtime_ns
    change(project,'output_dir="out"','output_dir="otro_nombre"')
    def forbidden(*args,**kwargs):raise AssertionError('No debe leer ni procesar los NetCDF otra vez')
    monkeypatch.setattr(master,'read_variable',forbidden)
    monkeypatch.setattr(master,'process_variable',forbidden)
    second=build_master_table(project['config'],on_event=None)
    assert second['reused'] and second['output_dir']==first['output_dir']
    assert not (project['root']/'otro_nombre').exists()
    assert (path/'processed/master_table.parquet').stat().st_mtime_ns==before
    # También se recupera sin el índice SQLite: las tablas publicadas tienen identidad.
    (project['root']/'.profecia_tables.sqlite3').unlink()
    assert build_master_table(project['config'],on_event=None)['output_dir']==str(path)


def test_changed_source_is_not_reused(project):
    import xarray as xr
    first=build_master_table(project['config'],on_event=None)
    change(project,'output_dir="out"','output_dir="nuevo"')
    file=project['root']/'raw/TP.nc';ds=xr.load_dataset(file);ds['TP']=ds.TP*2
    file.unlink();ds.to_netcdf(file,engine='scipy')
    second=build_master_table(project['config'],on_event=None)
    assert not second['reused'] and first['dataset_id']!=second['dataset_id']
    assert set(read_master(project['root']/'nuevo').TP)=={730.,732.}


def test_concurrent_claim_is_not_duplicated(tmp_path):
    from profecia.data.registry import MasterRegistry
    registry=MasterRegistry(tmp_path)
    owner,existing=registry.claim('abc',tmp_path/'out')
    assert owner and existing is None
    try:
        with pytest.raises(RuntimeError,match='already being prepared'):registry.claim('abc',tmp_path/'other')
    finally:registry.release('abc',owner)
    token,_=registry.claim('abc',tmp_path/'other');registry.release('abc',token)
