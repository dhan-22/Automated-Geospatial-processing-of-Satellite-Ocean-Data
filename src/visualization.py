"""
Visualization Module
Automated Geospatial Processing of Satellite Ocean Data

Creates comparative heatmaps of raw and processed ocean data
for the Bay of Bengal.
"""

import io
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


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
    """
    Identify latitude and longitude coordinates.
    Uses coordinate names and metadata.
    """

    lat_name = None
    lon_name = None

    for name in LATITUDE_ALIASES:
        if name in da.coords:
            coord = da.coords[name]

            if (
                coord.attrs.get("standard_name") == "latitude"
                or "north" in coord.attrs.get("units", "").lower()
                or name in ("latitude", "lat", "nav_lat")
            ):
                lat_name = name
                break

    for name in LONGITUDE_ALIASES:
        if name in da.coords:
            coord = da.coords[name]

            if (
                coord.attrs.get("standard_name") == "longitude"
                or "east" in coord.attrs.get("units", "").lower()
                or name in ("longitude", "lon", "nav_lon")
            ):
                lon_name = name
                break

    if lat_name is None or lon_name is None:
        raise ValueError(
            "Latitude or longitude coordinates were not found."
        )

    return lat_name, lon_name


# ==========================================================
# 3. DATA PREPARATION
# ==========================================================

def prepare_data(da):
    """
    Prepare raw or processed Xarray DataArray for plotting.
    """

    if not isinstance(da, xr.DataArray):
        raise TypeError("Input must be an Xarray DataArray.")

    lat_name, lon_name = resolve_lat_lon_names(da)

    # Remove singleton dimensions such as time and depth
    da = da.squeeze(drop=True)

    # Ensure only latitude and longitude dimensions remain
    if set(da.dims) != {lat_name, lon_name}:
        raise ValueError(
            "Data must contain only latitude and longitude "
            "dimensions after removing singleton dimensions."
        )

    # Arrange dimensions consistently
    da = da.transpose(lat_name, lon_name)

    # Sort coordinates in ascending order
    da = da.sortby(lat_name)
    da = da.sortby(lon_name)

    # Bay of Bengal boundaries
    min_lat = BAY_OF_BENGAL_EXTENT["min_lat"]
    max_lat = BAY_OF_BENGAL_EXTENT["max_lat"]
    min_lon = BAY_OF_BENGAL_EXTENT["min_lon"]
    max_lon = BAY_OF_BENGAL_EXTENT["max_lon"]

    # Select the study region
    da = da.where(
        (da[lat_name] >= min_lat) &
        (da[lat_name] <= max_lat) &
        (da[lon_name] >= min_lon) &
        (da[lon_name] <= max_lon),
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
    """
    Identify the ocean variable and obtain its display label and units.
    """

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
    """
    Handle NaN, infinite and extremely large invalid values.
    """

    values = da.astype(float)

    values = values.where(np.isfinite(values))

    values = values.where(np.abs(values) < 1e15)

    return values


# ==========================================================
# 6. GRID RESOLUTION VALIDATION
# ==========================================================

def validate_processed_grid(processed_da, resolution=0.25):
    """
    Validate the expected processed grid shape.
    """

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
    """
    Generate side-by-side comparative heatmaps.

    Parameters:
        raw_da:
            Original satellite DataArray.

        processed_da:
            Regridded and coastline-masked DataArray.

        variable_name:
            Name of the ocean variable.

        title:
            Optional overall figure title.

        resolution:
            Target grid resolution (0.1, 0.25 or 0.5).

        cmap:
            Optional custom Matplotlib colour map.

        figsize:
            Figure dimensions.

    Returns:
        Matplotlib Figure.
    """

    # Prepare raw and processed data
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
    raw_values = clean_data(raw)
    processed_values = clean_data(processed)

    # Extract valid values
    raw_array = raw_values.values
    processed_array = processed_values.values

    raw_valid = raw_array[np.isfinite(raw_array)]
    processed_valid = processed_array[
        np.isfinite(processed_array)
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

    # ------------------------------------------------------
    # RAW DATA HEATMAP
    # ------------------------------------------------------

    raw_plot = axes[0].pcolormesh(
        raw[raw_lon].values,
        raw[raw_lat].values,
        raw_array,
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

    # ------------------------------------------------------
    # PROCESSED DATA HEATMAP
    # ------------------------------------------------------

    processed_plot = axes[1].pcolormesh(
        processed[processed_lon].values,
        processed[processed_lat].values,
        processed_array,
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

    # ------------------------------------------------------
    # GEOGRAPHICAL DISPLAY SETTINGS
    # ------------------------------------------------------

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
    """
    Close a Matplotlib figure.
    """

    plt.close(fig)


# ==========================================================
# 9. PNG EXPORT
# ==========================================================

def fig_to_png_bytes(fig, dpi=150):
    """
    Convert a Matplotlib figure into PNG bytes.
    """

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer.getvalue()