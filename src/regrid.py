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

import xarray as xr


def regrid_to_quarter_degree(
    da: xr.DataArray,
    target_grid: tuple[np.ndarray, np.ndarray] | xr.Dataset | dict,
) -> xr.DataArray:
  """Performs 2D bilinear interpolation on a DataArray to a uniform 0.25-degree grid."""
  if not isinstance(da, xr.DataArray):
    raise TypeError(f"Expected input 'da' to be xr.DataArray, got {type(da)}")

  # 1. Normalize coordinate aliases on the input DataArray to 'lat' and 'lon'
  rename_map = {}
  for coord in da.coords:
    name_lower = str(coord).lower()
    if name_lower in ("latitude", "nav_lat", "y") and coord != "lat":
      rename_map[coord] = "lat"
    elif name_lower in ("longitude", "nav_lon", "x") and coord != "lon":
      rename_map[coord] = "lon"

  work_da = da.rename(rename_map) if rename_map else da

  if "lat" not in work_da.coords or "lon" not in work_da.coords:
    raise ValueError(
        f"Input DataArray must contain latitude and longitude coordinates. Found: {list(work_da.coords)}"
    )

  # 2. Sort ascending to prevent interpolation issues with descending satellite latitudes
  work_da = work_da.sortby("lat").sortby("lon")

  # 3. Extract target coordinates (handles Person 1's tuple output, Dataset, or dict)
  if isinstance(target_grid, tuple) and len(target_grid) == 2:
    target_lat, target_lon = target_grid
  elif isinstance(target_grid, (xr.Dataset, xr.DataArray)):
    target_lat = target_grid.coords.get("lat", target_grid.coords.get("latitude"))
    target_lon = target_grid.coords.get("lon", target_grid.coords.get("longitude"))
  elif isinstance(target_grid, dict):
    target_lat = target_grid.get("lat", target_grid.get("latitude"))
    target_lon = target_grid.get("lon", target_grid.get("longitude"))
  else:
    raise TypeError(f"Unsupported target_grid type: {type(target_grid)}")

  if target_lat is None or target_lon is None:
    raise ValueError("target_grid must provide valid lat and lon arrays.")

  # 4. Perform 2D bilinear interpolation
  regridded_da = work_da.interp(
      lat=target_lat,
      lon=target_lon,
      method="linear",
      kwargs={"fill_value": "extrapolate"},
  )

  # 5. Preserve original metadata attributes
  regridded_da.attrs = da.attrs.copy()

  return regridded_da