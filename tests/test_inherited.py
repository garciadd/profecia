"""Numerical regression checks for inherited scientific methodology."""
import numpy as np
import pandas as pd
import xarray as xr
from profecia.data.preprocess import apply_preprocessing


def test_period_mean_anomaly_annual_and_monthly():
    for freq in ('YS', 'MS'):
        a=xr.DataArray([1., 3., 8., 4.], dims='time', coords={'time':pd.date_range('2000-01-01', periods=4, freq=freq)})
        result=apply_preprocessing(a, 'annual' if freq=='YS' else 'monthly', 'anomaly')
        np.testing.assert_allclose(result.data, a-a.mean('time'))
        assert abs(float(result.data.mean())) < 1e-12


def test_theil_sen_change_has_common_zero_origin():
    a=xr.DataArray([[5., float('nan')], [7., 8.], [9., 10.]], dims=('time','pixel'), coords={'time':pd.date_range('2000-01-01',periods=3,freq='YS')})
    result=apply_preprocessing(a, 'annual', 'trend')
    np.testing.assert_allclose(result.data[0], [0.,0.])
    np.testing.assert_allclose(result.data[:,0], [0.,2.,4.], atol=.01)
    assert 'intercept' not in result.products['trend']


def test_monthly_trend_zero_origin_with_missing_first_pixel_value():
    dates=pd.date_range('2000-04-01',periods=5,freq='MS')
    a=xr.DataArray([[1.,np.nan],[2.,10.],[3.,12.],[4.,14.],[5.,16.]],dims=('time','pixel'),coords={'time':dates})
    result=apply_preprocessing(a,'monthly','trend')
    np.testing.assert_array_equal(result.data.isel(time=0),[0.,0.])
    assert result.data.isel(time=-1).min()>0
    assert result.products['trend']['time_years_since_base'].values[0]==0
