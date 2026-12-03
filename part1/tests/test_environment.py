"""Smoke test: the scientific stack imports and netCDF4 has a working HDF5/netCDF backend."""


def test_imports():
    import matplotlib
    import netCDF4
    import numpy
    import pandas
    import scipy
    import xarray

    assert numpy.__version__ and scipy.__version__ and xarray.__version__
    assert netCDF4.__netcdf4libversion__
    assert pandas.__version__ and matplotlib.__version__


def test_netcdf_roundtrip(tmp_path):
    import numpy as np
    import xarray as xr

    ds = xr.Dataset({"x": ("z", np.arange(5.0))})
    path = tmp_path / "t.nc"
    ds.to_netcdf(path, engine="netcdf4")
    with xr.open_dataset(path, engine="netcdf4") as back:
        assert np.array_equal(back["x"].values, ds["x"].values)
