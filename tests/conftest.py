from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import xarray as xr


@pytest.fixture
def project(tmp_path):
    root = tmp_path
    raw = root / 'raw'; raw.mkdir()
    masks = raw / 'masks'; masks.mkdir()
    lat = np.array([0., .5, 1., 1.5]); lon = np.array([-2., -1.5, -1., -.5])
    time = pd.date_range('2000-01-01', '2002-12-01', freq='MS')
    coords = dict(time=time, latitude=lat, longitude=lon)
    y = (np.arange(36)[:,None,None]*.01 + np.arange(16).reshape(1,4,4)*.1 + 1).astype('float32')
    y[:12,0,3] = np.nan
    for name, a in [('LAI', y), ('T2M', y + 280), ('TP', np.ones_like(y)), ('SSRD', np.ones_like(y)*2)]:
        xr.DataArray(a, dims=('time','latitude','longitude'), coords=coords, name=name, attrs={'units':'unit_test'}).to_dataset().to_netcdf(raw/(name+'.nc'),engine='scipy')
    dates = pd.to_datetime(['2000-07-01','2001-07-01','2002-07-01'])
    xr.DataArray(np.full((3,4,4),7.,'float32'), dims=('time','latitude','longitude'), coords=dict(coords,time=dates),name='NDEP').to_dataset().to_netcdf(raw/'NDEP.nc',engine='scipy')
    land = np.ones((4,4),np.uint8);land[0,0]=0
    bs = np.zeros_like(land);bs[0,1]=1
    ebf = np.zeros_like(land);ebf[1,0]=1
    climate = np.ones_like(land);climate[-1,-1]=5
    cover = np.full((4,4),20,np.uint8);cover[0,2]=90;cover[1,1]=100
    for name, a in [('land_mask',land),('bs',bs),('ebf',ebf),('climate',climate),('landcover',cover)]:
        global_mask=np.zeros((360,720),dtype=a.dtype)
        ii=np.rint((lat+90)/.5).astype(int);jj=np.rint((lon+180)/.5).astype(int)
        global_mask[np.ix_(ii,jj)]=a
        np.save(masks/(name+'.npy'),global_mask)
    (root/'paths.toml').write_text(f'''[paths]
data_dir="{raw}"
processed_base_dir="{root}"
[files.target]
LAI="LAI.nc"
[files.climatic]
T2M="T2M.nc"
TP="TP.nc"
SSRD="SSRD.nc"
NDEP="NDEP.nc"
[files.masks.binary]
land_mask="masks/land_mask.npy"
bs="masks/bs.npy"
ebf="masks/ebf.npy"
[files.masks.categorical]
climate="masks/climate.npy"
landcover="masks/landcover.npy"
[masks.climate.classes]
"1"="Tropical"
"5"="Polar"
[masks.landcover.classes]
"20"="Forest"
"90"="Barren"
"100"="Snow/Ice"
''')
    config = root/'data.toml'
    config.write_text('''[data]
paths_config="paths.toml"
output_dir="out"
start_year=2000
end_year_inclusive=2002
predictor_names=["T2M","TP","SSRD","NDEP"]
target_name="LAI"
temporal_resolution="annual"
data_value_type="real"
[data.roi]
lat_min=0.0
lat_max=1.5
lon_min=-2.0
lon_max=-0.5
[masks]
exclude_binary=[]
exclude_climate=[]
exclude_landcover=[]
''')
    return dict(root=root,config=config,y=y,land=land)
