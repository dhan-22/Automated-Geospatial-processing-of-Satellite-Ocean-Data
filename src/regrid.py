import numpy as np
import xarray as xr


def create_target_grid(
    min_lat: float = 5.0,
    max_lat: float = 25.0,
    min_lon: float = 80.0,
    max_lon: float = 95.0,
    n_lat: int = 81,
    n_lon: int = 61,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D reference latitude and longitude arrays at 0.25-degree spacing.

    Defaults to the Bay of Bengal domain (5.0 N to 25.0 N, 80.0 E to 95.0 E)
    with 81 latitude points and 61 longitude points.
    """
    target_lat = np.linspace(min_lat, max_lat, n_lat)
    target_lon = np.linspace(min_lon, max_lon, n_lon)
    return target_lat, target_lon


def _resolve_coord_names(da: xr.DataArray) -> tuple[str, str]:
    """Detect latitude and longitude coordinate names in an xarray DataArray."""
    lat_name = next((c for c in ["lat", "latitude"] if c in da.coords), None)
    lon_name = next((c for c in ["lon", "longitude"] if c in da.coords), None)

    if lat_name is None or lon_name is None:
        raise ValueError(
            f"Could not find latitude/longitude coordinates. Available coords: {list(da.coords.keys())}"
        )
    return lat_name, lon_name


def regrid_to_025(
    da: xr.DataArray,
    use_fixed_bob_grid: bool = False,
) -> xr.DataArray:
    """Regrid an xarray DataArray onto a 0.25-degree grid using linear interpolation.

    Parameters
    ----------
    da : xr.DataArray
        Input spatial data array with latitude and longitude coordinates.
    use_fixed_bob_grid : bool, default False
        If True, interpolates onto the exact 81x61 Bay of Bengal reference grid
        (5.0 N to 25.0 N, 80.0 E to 95.0 E). If False, snaps inward to the
        nearest 0.25-degree multiples within the data's existing extent.
    """
    lat_name, lon_name = _resolve_coord_names(da)

    # Sort both spatial dimensions in ascending order before interpolation
    da_sorted = da.sortby(lat_name).sortby(lon_name)

    if use_fixed_bob_grid:
        new_lat, new_lon = create_target_grid()
    else:
        lat_min = np.ceil(float(da_sorted[lat_name].min()) * 4) / 4
        lat_max = np.floor(float(da_sorted[lat_name].max()) * 4) / 4
        lon_min = np.ceil(float(da_sorted[lon_name].min()) * 4) / 4
        lon_max = np.floor(float(da_sorted[lon_name].max()) * 4) / 4

        if lat_min > lat_max or lon_min > lon_max:
            raise ValueError(
                "Input coordinate span is too narrow to fit at least one 0.25-degree grid step."
            )

        n_lat = int(round((lat_max - lat_min) / 0.25)) + 1
        n_lon = int(round((lon_max - lon_min) / 0.25)) + 1
        new_lat = np.linspace(lat_min, lat_max, n_lat)
        new_lon = np.linspace(lon_min, lon_max, n_lon)

    regridded = da_sorted.interp(
        {lat_name: new_lat, lon_name: new_lon},
        method="linear",
    )
    return regridded