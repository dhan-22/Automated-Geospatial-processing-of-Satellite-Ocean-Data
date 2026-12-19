"""
Visualization Module
Automated Geospatial Processing of Satellite Ocean Data

Creates comparative heatmaps of raw and processed ocean data
for the Bay of Bengal.
"""

import io
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from src.ingestion import load_ocean_dataset, slice_bay_of_bengal
from src.regrid import regrid_to_025, create_target_grid
from src.masking import (
    load_coastline_boundaries,
    create_binary_ocean_mask,
    apply_ocean_mask,
)


# ==========================================================
# 1. CONSTANTS
# ==========================================================

BAY_OF_BENGAL_EXTENT = {
    "min_lon": 80.0,
    "max_lon": 95.0,
    "min_lat": 5.0,
    "max_lat": 25.0
}

LATITUDE_ALIASES = ("latitude", "lat", "nav_lat")
LONGITUDE_ALIASES = ("longitude", "lon", "nav_lon")

EXPECTED_GRID_SHAPES = {
    0.25: (81, 61),
    0.5: (41, 31),
    0.1: (201, 151)
}


# ==========================================================
# 2. COORDINATE DETECTION
# ==========================================================

def resolve_lat_lon_names(da):
    """Identify latitude and longitude coordinates."""

    lat_name = next(
        (name for name in LATITUDE_ALIASES if name in da.coords),
        None
    )

    lon_name = next(
        (name for name in LONGITUDE_ALIASES if name in da.coords),
        None
    )

    if lat_name is None or lon_name is None:
        raise ValueError(
            f"Latitude or longitude coordinates not found. "
            f"Available coordinates: {list(da.coords)}"
        )

    return lat_name, lon_name


# ==========================================================
# 3. DATA PREPARATION
# ==========================================================

def prepare_data(da):
    """
    Prepare an Xarray DataArray for 2D visualization.

    Selects the first available time/depth index
    and retains only latitude and longitude dimensions.
    """

    if not isinstance(da, xr.DataArray):
        raise TypeError("Input must be an Xarray DataArray.")

    lat_name, lon_name = resolve_lat_lon_names(da)

    # Select the first index of all non-spatial dimensions
    extra_dims = [
        dim for dim in da.dims
        if dim not in (lat_name, lon_name)
    ]

    for dim in extra_dims:
        da = da.isel({dim: 0})

    # Arrange dimensions consistently
    da = da.transpose(lat_name, lon_name)

    # Sort coordinates in ascending order
    da = da.sortby(lat_name)
    da = da.sortby(lon_name)

    # Extract Bay of Bengal
    da = da.where(
        (da[lat_name] >= BAY_OF_BENGAL_EXTENT["min_lat"]) &
        (da[lat_name] <= BAY_OF_BENGAL_EXTENT["max_lat"]) &
        (da[lon_name] >= BAY_OF_BENGAL_EXTENT["min_lon"]) &
        (da[lon_name] <= BAY_OF_BENGAL_EXTENT["max_lon"]),
        drop=True
    )

    if da.size == 0:
        raise ValueError(
            "No data found in the Bay of Bengal region."
        )

    return da, lat_name, lon_name


# ==========================================================
# 4. VARIABLE IDENTIFICATION
# ==========================================================

def get_variable_info(da, variable_name=None):
    """Identify ocean variable, display label and units."""

    name = variable_name or da.name or "Ocean Variable"
    name_lower = name.lower()

    if name_lower == "thetao":
        label = "Sea Water Potential Temperature"
        cmap = "RdYlBu_r"

    elif name_lower in ("sst", "tos", "temperature"):
        label = "Sea Surface Temperature"
        cmap = "RdYlBu_r"

    elif name_lower in ("so", "sss", "sos", "salinity"):
        label = "Sea Water Salinity"
        cmap = "viridis"

    elif name_lower in ("u", "u10", "wind_u"):
        label = "Eastward Wind Component"
        cmap = "coolwarm"

    elif name_lower in ("v", "v10", "wind_v"):
        label = "Northward Wind Component"
        cmap = "coolwarm"

    elif name_lower in ("w", "wind_w"):
        label = da.attrs.get("long_name", "W Component")
        cmap = "coolwarm"

    else:
        label = name.replace("_", " ").title()
        cmap = "viridis"

    units = da.attrs.get("units", "Units not specified")

    return label, units, cmap


# ==========================================================
# 5. INVALID VALUE HANDLING
# ==========================================================

def clean_data(da):
    """Handle NaN, infinite and extremely large values."""

    values = da.astype(float)

    values = values.where(np.isfinite(values))
    values = values.where(np.abs(values) < 1e15)

    return values


# ==========================================================
# 6. GRID RESOLUTION VALIDATION
# ==========================================================

def validate_processed_grid(processed_da, resolution=0.25):
    """Validate the expected processed grid shape."""

    if resolution not in EXPECTED_GRID_SHAPES:
        raise ValueError(
            "Supported resolutions are 0.1, 0.25 and 0.5 degrees."
        )

    expected_shape = EXPECTED_GRID_SHAPES[resolution]

    if processed_da.shape != expected_shape:
        raise ValueError(
            f"Expected processed shape {expected_shape}, "
            f"but received {processed_da.shape}."
        )


# ==========================================================
# 7. COMPARATIVE HEATMAP
# ==========================================================

def plot_comparative_heatmaps(
    raw_da,
    processed_da,
    variable_name=None,
    title=None,
    resolution=0.25,
    cmap=None,
    figsize=(15, 6)
):
    """Generate side-by-side comparative heatmaps."""

    # Prepare both datasets
    raw, raw_lat, raw_lon = prepare_data(raw_da)

    processed, processed_lat, processed_lon = prepare_data(
        processed_da
    )

    # Validate processed grid
    validate_processed_grid(processed, resolution)

    # Identify variable information
    label, units, default_cmap = get_variable_info(
        raw,
        variable_name
    )

    if cmap is None:
        cmap = default_cmap

    # Clean invalid values
    raw_values = clean_data(raw).values
    processed_values = clean_data(processed).values

    # Extract valid values
    raw_valid = raw_values[np.isfinite(raw_values)]

    processed_valid = processed_values[
        np.isfinite(processed_values)
    ]

    if raw_valid.size == 0 or processed_valid.size == 0:
        raise ValueError(
            "Raw and processed datasets must both contain valid values."
        )

    # Common colour scale
    combined_values = np.concatenate(
        [raw_valid, processed_valid]
    )

    vmin = float(np.min(combined_values))
    vmax = float(np.max(combined_values))

    if vmin == vmax:
        vmin -= 0.5
        vmax += 0.5

    # Create figure
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figsize,
        constrained_layout=True
    )

    # RAW DATA
    raw_plot = axes[0].pcolormesh(
        raw[raw_lon].values,
        raw[raw_lat].values,
        raw_values,
        cmap=cmap,
        shading="auto",
        vmin=vmin,
        vmax=vmax
    )

    axes[0].set_title("Original Satellite Data")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    fig.colorbar(
        raw_plot,
        ax=axes[0],
        label=f"{label} ({units})"
    )

    # PROCESSED DATA
    processed_plot = axes[1].pcolormesh(
        processed[processed_lon].values,
        processed[processed_lat].values,
        processed_values,
        cmap=cmap,
        shading="auto",
        vmin=vmin,
        vmax=vmax
    )

    axes[1].set_title(
        f"Processed Data ({resolution}° Grid + Ocean Mask)"
    )

    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")

    fig.colorbar(
        processed_plot,
        ax=axes[1],
        label=f"{label} ({units})"
    )

    # GEOGRAPHICAL SETTINGS
    for ax in axes:

        ax.set_xlim(
            BAY_OF_BENGAL_EXTENT["min_lon"],
            BAY_OF_BENGAL_EXTENT["max_lon"]
        )

        ax.set_ylim(
            BAY_OF_BENGAL_EXTENT["min_lat"],
            BAY_OF_BENGAL_EXTENT["max_lat"]
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

    if title is None:
        title = f"{label} Comparison – Bay of Bengal"

    fig.suptitle(title, fontsize=15)

    return fig


# ==========================================================
# 8. FIGURE CLEANUP
# ==========================================================

def close_figure(fig):
    """Close a Matplotlib figure."""

    plt.close(fig)


# ==========================================================
# 9. PNG EXPORT
# ==========================================================

def fig_to_png_bytes(fig, dpi=150):
    """Convert Matplotlib figure into PNG bytes."""

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================================
# 10. COMPLETE DATA LOADING AND PROCESSING PIPELINE
# ==========================================================

def generate_comparison(
    file_path,
    variable_name,
    shapefile_path="data/vectors/ne_10m_land/ne_10m_land.shp"
):
    """
    Load raw ocean data, extract Bay of Bengal,
    regrid, apply ocean mask and generate comparison.
    """

    # 1. Load original dataset
    raw_da = load_ocean_dataset(
        file_path,
        variable_name
    )

    # 2. Extract Bay of Bengal
    bob_da = slice_bay_of_bengal(raw_da)

    # 3. Create fixed 0.25-degree grid
    target_grid = create_target_grid()

    # 4. Regrid original data
    regridded_da = regrid_to_025(
        bob_da,
        use_fixed_bob_grid=True
    )

    # 5. Load coastline boundaries
    boundaries = load_coastline_boundaries(
        shapefile_path
    )

    # 6. Create binary ocean mask
    binary_mask = create_binary_ocean_mask(
        boundaries.geometry,
        target_grid
    )

    # 7. Apply ocean mask
    processed_da = apply_ocean_mask(
        regridded_da,
        binary_mask
    )

    # 8. Generate comparative heatmaps
    fig = plot_comparative_heatmaps(
        bob_da,
        processed_da,
        variable_name=variable_name
    )

    return fig


# ==========================================================
# 11. GENERATE COMPARISONS FOR ALL DATASETS
# ==========================================================

def generate_all_comparisons():

    datasets = {
        "salinity": (
            "data/raw/sea _water_salinity(1).nc",
            "so"
        ),

        "ocean_temperature": (
            "data/raw/cmems_mod_glo_phy_my_0.083deg_P1D-m_1792344804309.nc",
            "thetao"
        ),

        "sea_floor_temperature": (
            "data/raw/sea_floor_temperature.nc",
            "thetao"
        ),

        "wind_u": (
            "data/raw/sea_surface_wind.nc",
            "u"
        ),

        "wind_v": (
            "data/raw/sea_surface_wind.nc",
            "v"
        ),

        "wind_w": (
            "data/raw/sea_surface_wind.nc",
            "w"
        )
    }

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    successful = []
    failed = []

    for name, (file_path, variable) in datasets.items():

        print(f"\nProcessing {name}...")

        fig = None

        try:

            fig = generate_comparison(
                file_path=file_path,
                variable_name=variable
            )

            output_path = output_dir / f"{name}_comparison.png"

            fig.savefig(
                output_path,
                dpi=150,
                bbox_inches="tight"
            )

            successful.append(name)

            print(f"SUCCESS: Saved {output_path}")

        except Exception as e:

            failed.append((name, str(e)))

            print(f"FAILED: {name}")
            print(f"Reason: {e}")

        finally:

            if fig is not None:
                close_figure(fig)

    # FINAL SUMMARY
    print("\n===================================")
    print("COMPARISON GENERATION SUMMARY")
    print("===================================")

    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    print("\nSuccessful datasets:")
    for name in successful:
        print("-", name)

    print("\nFailed datasets:")
    for name, error in failed:
        print(f"- {name}: {error}")

    print("\nCheck the data/processed folder.")