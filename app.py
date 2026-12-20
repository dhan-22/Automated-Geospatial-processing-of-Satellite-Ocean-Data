import io
from pathlib import Path
import tempfile
import streamlit as st
import xarray as xr

# Safe imports so the UI still renders if teammate modules are WIP or named differently
try:
    from src.ingestion import load_ocean_dataset, slice_bay_of_bengal  # type: ignore
except ImportError:
    load_ocean_dataset = None
    slice_bay_of_bengal = None

try:
    from src.quality_check import inspect_dataset  # type: ignore
except ImportError:
    try:
        from quality_checky import inspect_dataset  # type: ignore
    except ImportError:
        inspect_dataset = None

try:
    from src.regrid import (  # type: ignore
        create_target_grid,
        regrid_to_025,
        regrid_to_quarter_degree,
    )
except ImportError:
    create_target_grid = None
    regrid_to_025 = None
    regrid_to_quarter_degree = None

try:
    from src.masking import (  # type: ignore
        apply_ocean_mask,
        create_binary_ocean_mask,
        load_coastline_boundaries,
    )
except ImportError:
    apply_ocean_mask = None
    create_binary_ocean_mask = None
    load_coastline_boundaries = None

try:
    from src.visualization import (  # type: ignore
        close_figure,
        fig_to_png_bytes,
        generate_all_comparisons,
        generate_comparison,
        plot_comparative_heatmaps,
    )
except ImportError:
    close_figure = None
    fig_to_png_bytes = None
    generate_all_comparisons = None
    generate_comparison = None
    plot_comparative_heatmaps = None


# ==========================================================
# PERSON 3: EXPORT ENGINE (.nc and .csv serialization)
# ==========================================================

def export_to_netcdf_bytes(processed_da: xr.DataArray) -> bytes:
    """Serialize a processed DataArray into in-memory NetCDF (.nc) bytes."""
    var_name = str(processed_da.name or "processed_variable")
    ds_out = processed_da.to_dataset(name=var_name)
    ds_out.attrs.update(
        {
            "title": "Processed Bay of Bengal Satellite Ocean Data",
            "grid_resolution": "0.25 deg x 0.25 deg (81 x 61)",
            "spatial_bounds": "5N-25N, 80E-95E",
        }
    )
    buffer = io.BytesIO()
    ds_out.to_netcdf(buffer, engine="scipy")
    buffer.seek(0)
    return buffer.getvalue()


def export_to_csv_bytes(processed_da: xr.DataArray) -> bytes:
    """Flatten a processed DataArray into a clean CSV (lat, lon, value) byte string."""
    var_name = str(processed_da.name or "value")
    df = processed_da.to_dataframe(name=var_name).reset_index()
    df_clean = df.dropna(subset=[var_name])
    return df_clean.to_csv(index=False).encode("utf-8")


# ==========================================================
# PAGE SETUP & SESSION STATE
# ==========================================================

st.set_page_config(
    page_title="Satellite Ocean Data Pipeline",
    page_icon="🌊",
    layout="wide",
)

st.title("Satellite Ocean Data — Geospatial Processing UI")
st.caption("Upload a NetCDF (`.nc`) file, inspect coordinate bounds, and trigger pipeline stages.")

if "dataset_loaded" not in st.session_state:
    st.session_state.dataset_loaded = False
if "bounds" not in st.session_state:
    st.session_state.bounds = None
if "loaded_arrays" not in st.session_state:
    st.session_state.loaded_arrays = {}
if "regridded_arrays" not in st.session_state:
    st.session_state.regridded_arrays = {}
if "masked_arrays" not in st.session_state:
    st.session_state.masked_arrays = {}
if "upload_heatmaps" not in st.session_state:
    st.session_state.upload_heatmaps = {}
if "last_errors" not in st.session_state:
    st.session_state.last_errors = []
if "base_filename" not in st.session_state:
    st.session_state.base_filename = "bay_of_bengal_output"

temp_nc_path: Path | None = None
processed_dir = Path("data/processed")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Pipeline Controls")

    uploaded_file = st.file_uploader("Upload NetCDF file (.nc)", type=["nc"])

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".nc") as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_nc_path = Path(tmp.name)

        try:
            with xr.open_dataset(temp_nc_path, engine="netcdf4") as ds:
                lat_name = next((c for c in ("latitude", "lat") if c in ds.coords), "lat")
                lon_name = next((c for c in ("longitude", "lon") if c in ds.coords), "lon")

                lat_min, lat_max = float(ds[lat_name].min()), float(ds[lat_name].max())
                lon_min, lon_max = float(ds[lon_name].min()), float(ds[lon_name].max())

                st.session_state.dataset_loaded = True
                st.session_state.base_filename = Path(uploaded_file.name).stem
                st.session_state.bounds = {
                    "lat_min": lat_min,
                    "lat_max": lat_max,
                    "lon_min": lon_min,
                    "lon_max": lon_max,
                    "dims": dict(ds.sizes),
                    "data_vars": list(ds.data_vars),
                }
        except Exception as exc:
            st.error(f"Could not read NetCDF coordinates: {exc}")

    available_vars = (
        st.session_state.bounds["data_vars"]
        if st.session_state.bounds and st.session_state.bounds["data_vars"]
        else [
            "analysed_sst",
            "sea_surface_temperature",
            "thetao",
            "sst",
            "salinity",
            "so",
            "sss",
        ]
    )

    target_resolution = st.selectbox(
        "Target Grid Resolution (degrees)",
        options=[0.25, 0.5, 0.1],
        index=0,
    )

    run_qa = st.checkbox("Run data quality checks", value=True)

    variables = st.multiselect(
        "Variables to process",
        options=available_vars,
        default=available_vars[: min(2, len(available_vars))],
    )

    st.divider()
    st.subheader("Trigger Actions")
    ingest_clicked = st.button("1. Ingest Dataset", use_container_width=True)
    qa_clicked = st.button("2. Run Quality Check", use_container_width=True)
    regrid_clicked = st.button("3. Regrid & Mask Ocean", use_container_width=True)
    comparisons_clicked = st.button("4. Generate Uploaded Comparisons", use_container_width=True)
    batch_clicked = st.button("Batch: All Preset Datasets", use_container_width=True)
    run_all_clicked = st.button("Run Full Pipeline", type="primary", use_container_width=True)

# --- Coordinate Boundaries Display ---
st.subheader("Coordinate Boundaries")
if st.session_state.bounds:
    b = st.session_state.bounds
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Min Latitude", f"{b['lat_min']:.3f}°")
    col2.metric("Max Latitude", f"{b['lat_max']:.3f}°")
    col3.metric("Min Longitude", f"{b['lon_min']:.3f}°")
    col4.metric("Max Longitude", f"{b['lon_max']:.3f}°")

    with st.expander("Dataset Metadata"):
        st.write("**Dimensions:**", b["dims"])
        st.write("**Variables:**", b["data_vars"])
else:
    st.info("Upload a `.nc` file from the sidebar to display coordinate boundaries.")

# --- Trigger Execution Feedback ---
st.subheader("Execution Log")
errors: list[str] = []


def require_file() -> bool:
    if temp_nc_path is None:
        st.warning("Please upload a `.nc` file first.")
        return False
    if not variables:
        st.warning("Select at least one variable to process.")
        return False
    return True


def run_regrid_and_mask() -> None:
  """Regrid ingested DataArrays and apply coastline land mask (stores exportable arrays)."""
  target_grid = (
      create_target_grid()
      if (create_target_grid and target_resolution == 0.25)
      else None
  )
  shp_path = Path("data/vectors/ne_10m_land/ne_10m_land.shp")
  boundaries = None

  if load_coastline_boundaries and shp_path.exists():
    try:
      boundaries = load_coastline_boundaries(str(shp_path))
    except Exception as exc:
      errors.append(f"Shapefile load failed ({shp_path}): {exc}")

  regridded = {}
  masked = {}

  for var, da in st.session_state.loaded_arrays.items():
    try:
      # Reduce any extra dimensions (time, depth) to first slice so 2D regrid/mask succeeds
      lat_name = next(
          (c for c in ("latitude", "lat", "nav_lat") if c in da.dims), None
      )
      lon_name = next(
          (c for c in ("longitude", "lon", "nav_lon") if c in da.dims), None
      )
      da_2d = da
      if lat_name and lon_name:
        for dim in [d for d in da.dims if d not in (lat_name, lon_name)]:
          da_2d = da_2d.isel({dim: 0})

      if target_grid is not None and regrid_to_quarter_degree:
        reg_da = regrid_to_quarter_degree(da_2d, target_grid)
      elif regrid_to_025:
        reg_da = regrid_to_025(
            da_2d, use_fixed_bob_grid=(target_resolution == 0.25)
        )
      else:
        reg_da = da_2d

      regridded[var] = reg_da

      # Apply ocean mask if shapefile & 0.25° grid are available
      if (
          boundaries is not None
          and create_binary_ocean_mask
          and apply_ocean_mask
          and target_resolution == 0.25
          and target_grid is not None
      ):
        mask = create_binary_ocean_mask(boundaries.geometry, target_grid)
        masked[var] = apply_ocean_mask(reg_da, mask)
      else:
        masked[var] = reg_da
    except Exception as exc:
      errors.append(f"Regrid/Mask failed for {var}: {exc}")

  st.session_state.regridded_arrays = regridded
  st.session_state.masked_arrays = masked

def build_upload_heatmaps() -> None:
  heatmaps: dict[str, bytes] = {}
  shp_path = Path("data/vectors/ne_10m_land/ne_10m_land.shp")
  boundaries = None

  if load_coastline_boundaries and shp_path.exists():
    try:
      boundaries = load_coastline_boundaries(str(shp_path))
    except Exception as exc:
      errors.append(f"Shapefile load failed ({shp_path}): {exc}")
  elif load_coastline_boundaries:
    errors.append(
        f"Shapefile not found at {shp_path}; plotting raw vs. regridded without"
        " ocean mask."
    )

  target_grid = create_target_grid() if create_target_grid else None

  for var in variables:
    fig = None
    try:
      if (
          boundaries is not None
          and target_grid is not None
          and generate_comparison
      ):
        fig = generate_comparison(
            file_path=str(temp_nc_path),
            variable_name=var,
            shapefile_path=str(shp_path),
        )
      elif plot_comparative_heatmaps:
        raw_da = (
            load_ocean_dataset(str(temp_nc_path), var)
            if load_ocean_dataset
            else xr.open_dataset(temp_nc_path, engine="netcdf4")[var]
        )
        bob_da = slice_bay_of_bengal(raw_da) if slice_bay_of_bengal else raw_da
        processed_da = st.session_state.masked_arrays.get(var)

        if processed_da is None:
          if (
              target_resolution == 0.25
              and regrid_to_quarter_degree
              and target_grid is not None
          ):
            processed_da = regrid_to_quarter_degree(bob_da, target_grid)
          elif regrid_to_025:
            processed_da = regrid_to_025(
                bob_da,
                use_fixed_bob_grid=(target_resolution == 0.25),
            )
          else:
            processed_da = bob_da

          if (
              boundaries is not None
              and create_binary_ocean_mask
              and apply_ocean_mask
              and target_resolution == 0.25
              and target_grid is not None
          ):
            mask = create_binary_ocean_mask(boundaries.geometry, target_grid)
            processed_da = apply_ocean_mask(processed_da, mask)

          st.session_state.masked_arrays[var] = processed_da

        fig = plot_comparative_heatmaps(
            bob_da,
            processed_da,
            variable_name=var,
            resolution=target_resolution,
        )
      else:
        errors.append(
            "Visualization helpers are unavailable in `src.visualization`."
        )
        continue

      if fig_to_png_bytes:
        heatmaps[var] = fig_to_png_bytes(fig)
      else:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        heatmaps[var] = buf.getvalue()
    except Exception as exc:
      errors.append(f"{var}: {exc}")
    finally:
      if fig is not None and close_figure:
        close_figure(fig)

  st.session_state.upload_heatmaps = heatmaps

  # --- Trigger Execution ---
if ingest_clicked or run_all_clicked:
  if require_file():
    arrays = {}
    for var in variables:
      try:
        da = (
            load_ocean_dataset(str(temp_nc_path), var)
            if load_ocean_dataset
            else xr.open_dataset(temp_nc_path, engine="netcdf4")[var]
        )
        if slice_bay_of_bengal:
          da = slice_bay_of_bengal(da)
        arrays[var] = da
      except Exception as exc:
        errors.append(f"Ingest failed for {var}: {exc}")
    st.session_state.loaded_arrays = arrays
    if arrays:
      st.success(f"Ingested {list(arrays.keys())} from `{uploaded_file.name}`.")

if qa_clicked or (run_all_clicked and run_qa):
  if require_file():
    if inspect_dataset and st.session_state.loaded_arrays:
      for var, da in st.session_state.loaded_arrays.items():
        try:
          report = inspect_dataset(da)
        except ValueError:
          report = inspect_dataset(da, valid_min=-1e9, valid_max=1e9)
        except Exception as exc:
          errors.append(f"QA failed for {var}: {exc}")
          continue
        st.json(report, expanded=False)
      st.success("Quality checks completed via `inspect_dataset`.")
    elif inspect_dataset:
      st.warning("Run Ingestion first so `inspect_dataset` has a `DataArray`.")

if regrid_clicked or run_all_clicked:
  if require_file():
    if st.session_state.loaded_arrays:
      run_regrid_and_mask()
      if st.session_state.masked_arrays:
        st.success(
            f"Regridded & masked {list(st.session_state.masked_arrays.keys())} "
            f"to {target_resolution}° target grid."
        )
    else:
      st.warning("Run Ingestion first so regridding has a `DataArray`.")

if comparisons_clicked or run_all_clicked:
  if require_file():
    with st.spinner("Generating heatmaps for your uploaded file..."):
      build_upload_heatmaps()
    if st.session_state.upload_heatmaps:
      st.success(
          f"Generated heatmaps for {list(st.session_state.upload_heatmaps.keys())}."
      )

if batch_clicked:
  if generate_all_comparisons:
    with st.spinner("Running preset batch comparisons from data/raw/..."):
      generate_all_comparisons()
    st.success("Batch comparisons completed via `generate_all_comparisons()`.")
  else:
    st.info("`src.visualization.generate_all_comparisons` not found.")

st.session_state.last_errors = errors
for err in errors:
  st.error(err)

# ==========================================================
# UPLOADED FILE HEATMAPS & PERSON 3 DOWNLOAD TRIGGERS
# ==========================================================

st.subheader("Comparative Heatmaps — Uploaded File")
if st.session_state.upload_heatmaps:
  for var, png_bytes in st.session_state.upload_heatmaps.items():
    st.image(
        png_bytes, caption=f"{var} — Raw vs. Processed", use_container_width=True
    )
else:
  st.info(
      "Upload a `.nc` file, select variables, and click **Run Full Pipeline** or"
      " **4. Generate Uploaded Comparisons**."
  )

st.subheader("Export Processed Datasets")
if st.session_state.masked_arrays:
  base_name = st.session_state.base_filename
  for var, processed_da in st.session_state.masked_arrays.items():
    st.markdown(f"**Variable: `{var}`** (Shape: `{processed_da.shape}`)")
    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
      nc_bytes = export_to_netcdf_bytes(processed_da)
      st.download_button(
          label=f"⬇️ Download {var} NetCDF (.nc)",
          data=nc_bytes,
          file_name=f"{base_name}_{var}_bob_masked.nc",
          mime="application/x-netcdf",
          key=f"dl_nc_{var}",
          use_container_width=True,
      )

    with dl_col2:
      csv_bytes = export_to_csv_bytes(processed_da)
      st.download_button(
          label=f"⬇️ Download {var} CSV (.csv)",
          data=csv_bytes,
          file_name=f"{base_name}_{var}_bob_masked.csv",
          mime="text/csv",
          key=f"dl_csv_{var}",
          use_container_width=True,
      )
else:
  st.info(
      "Run **3. Regrid & Mask Ocean** or **Run Full Pipeline** to unlock `.nc`"
      " and `.csv` downloads."
  )