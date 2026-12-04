
import geopandas as gpd
from pathlib import Path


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
