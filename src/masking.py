
import geopandas as gpd
import numpy as np
from pathlib import Path
from rasterio.features import rasterize
from rasterio.transform import from_origin

def load_coastline_boundaries(shapefile_path: str) -> gpd.GeoDataFrame:
    """
    Load land boundary geometries from a shapefile
    and convert them to EPSG:4326.

    Parameters:
        shapefile_path: Path to the shapefile (.shp)

    Returns:
        GeoDataFrame containing the boundary geometries.
    """

    # 1. Check whether the shapefile exists
    shapefile_path = Path(shapefile_path)

    if not shapefile_path.exists():
        raise FileNotFoundError(
            f"Shapefile not found: {shapefile_path}"
        )

    # 2. Read the shapefile
    boundaries = gpd.read_file(shapefile_path)

    # 3. Check whether the dataset is empty
    if boundaries.empty:
        raise ValueError("The shapefile contains no geometries.")

    # 4. Check whether CRS information is available
    if boundaries.crs is None:
        raise ValueError("The shapefile has no CRS information.")

    # 5. Remove missing and empty geometries
    boundaries = boundaries[
        boundaries.geometry.notna()
        & ~boundaries.geometry.is_empty
    ].copy()

    if boundaries.empty:
        raise ValueError("No valid geometries found in the shapefile.")

    # 6. Convert geometries to latitude-longitude coordinates
    boundaries = boundaries.to_crs(epsg=4326)

    return boundaries



def create_binary_ocean_mask(geometries, target_grid) -> np.ndarray:
    """
    Convert land geometries into a 2D binary ocean mask.

    Convention:
        1 = Ocean
        0 = Land
    """

    # 1. Validate target grid
    if target_grid is None or len(target_grid) != 2:
        raise ValueError(
            "target_grid must be a (target_lat, target_lon) tuple."
        )

    target_lat = np.asarray(target_grid[0], dtype=float)
    target_lon = np.asarray(target_grid[1], dtype=float)

    if target_lat.ndim != 1 or target_lon.ndim != 1:
        raise ValueError("Latitude and longitude must be 1D arrays.")

    if len(target_lat) != 81 or len(target_lon) != 61:
        raise ValueError("Target grid must have 81 latitudes and 61 longitudes.")

    if not np.all(np.isfinite(target_lat)) or not np.all(np.isfinite(target_lon)):
        raise ValueError("Target coordinates must contain finite values.")

    # 2. Check coordinate spacing
    lat_diffs = np.diff(target_lat)
    lon_diffs = np.diff(target_lon)

    if not (np.all(lat_diffs > 0) or np.all(lat_diffs < 0)):
        raise ValueError("Latitude coordinates must be strictly monotonic.")

    if not (np.all(lon_diffs > 0) or np.all(lon_diffs < 0)):
        raise ValueError("Longitude coordinates must be strictly monotonic.")

    lat_res = float(np.mean(np.abs(lat_diffs)))
    lon_res = float(np.mean(np.abs(lon_diffs)))

    if not np.allclose(np.abs(lat_diffs), lat_res):
        raise ValueError("Latitude coordinates must be regularly spaced.")

    if not np.allclose(np.abs(lon_diffs), lon_res):
        raise ValueError("Longitude coordinates must be regularly spaced.")

    # 3. Validate land geometries
    if geometries is None:
        raise ValueError("No land geometries provided.")

    geom_list = list(geometries)

    shapes = [
        (geom, 1)
        for geom in geom_list
        if geom is not None and not getattr(geom, "is_empty", True)
    ]

    if not shapes:
        raise ValueError("No valid land geometries found.")

    # 4. Create geographical transformation
    north = float(target_lat.max()) + lat_res / 2
    west = float(target_lon.min()) - lon_res / 2

    transform = from_origin(
        west,
        north,
        lon_res,
        lat_res
    )

    # 5. Rasterize land polygons
    land_mask_top_to_bottom = rasterize(
        shapes=shapes,
        out_shape=(len(target_lat), len(target_lon)),
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8
    )

    # 6. Align mask with target latitude orientation
    if target_lat[0] < target_lat[-1]:
        land_mask = np.flipud(land_mask_top_to_bottom)
    else:
        land_mask = land_mask_top_to_bottom

    # 7. Convert land mask into ocean mask
    ocean_mask = (1 - land_mask).astype(np.uint8)

    # 8. Validate output
    if ocean_mask.shape != (81, 61):
        raise ValueError("Incorrect ocean mask dimensions.")

    if not set(np.unique(ocean_mask)).issubset({0, 1}):
        raise ValueError("Ocean mask must contain only 0 and 1.")

    if ocean_mask.sum() == 0:
        raise ValueError("Ocean mask contains no ocean pixels.")

    return ocean_mask