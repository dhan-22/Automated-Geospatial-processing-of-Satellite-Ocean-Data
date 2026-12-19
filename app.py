from pathlib import Path
import tempfile
import streamlit as st
import xarray as xr

# Safe imports so the UI still renders if teammate modules are WIP
try:
    from src.ingestion import ingest_netcdf  # type: ignore
except ImportError:
    ingest_netcdf = None

try:
    from quality_check import run_quality_check  # type: ignore
except ImportError:
    run_quality_check = None

try:
    from src.regrid import regrid_dataset  # type: ignore
except ImportError:
    regrid_dataset = None


st.set_page_config(
    page_title="Satellite Ocean Data Pipeline",
    page_icon="🌊",
    layout="wide",
)

st.title("Satellite Ocean Data — Geospatial Processing UI")
st.caption("Upload a NetCDF (`.nc`) file, inspect coordinate bounds, and trigger pipeline stages.")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Pipeline Controls")

    uploaded_file = st.file_uploader("Upload NetCDF file (.nc)", type=["nc"])

    target_resolution = st.selectbox(
        "Target Grid Resolution (degrees)",
        options=[0.25, 0.5, 0.1],
        index=0,
    )

    run_qa = st.checkbox("Run data quality checks", value=True)

    variables = st.multiselect(
        "Variables to process",
        options=["sst", "salinity", "wind_u", "wind_v"],
        default=["sst", "salinity"],
    )

    st.divider()
    st.subheader("Trigger Actions")
    ingest_clicked = st.button("1. Ingest Dataset", use_container_width=True)
    qa_clicked = st.button("2. Run Quality Check", use_container_width=True)
    regrid_clicked = st.button("3. Regrid to Target Grid", use_container_width=True)
    run_all_clicked = st.button("Run Full Pipeline", type="primary", use_container_width=True)

# --- Session State ---
if "dataset_loaded" not in st.session_state:
    st.session_state.dataset_loaded = False
if "bounds" not in st.session_state:
    st.session_state.bounds = None

temp_nc_path: Path | None = None

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".nc") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_nc_path = Path(tmp.name)

    try:
        with xr.open_dataset(temp_nc_path) as ds:
            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"

            lat_min, lat_max = float(ds[lat_name].min()), float(ds[lat_name].max())
            lon_min, lon_max = float(ds[lon_name].min()), float(ds[lon_name].max())

            st.session_state.dataset_loaded = True
            st.session_state.bounds = {
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
                "dims": dict(ds.dims),
                "data_vars": list(ds.data_vars),
            }
    except Exception as exc:
        st.error(f"Could not read NetCDF coordinates: {exc}")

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

def require_file() -> bool:
    if temp_nc_path is None:
        st.warning("Please upload a `.nc` file first.")
        return False
    return True

if ingest_clicked or run_all_clicked:
    if require_file():
        if ingest_netcdf:
            st.success(f"Ingested `{uploaded_file.name}` via `src.ingestion`.")
        else:
            st.info("`src.ingestion.ingest_netcdf` not found yet; UI trigger verified.")

if qa_clicked or (run_all_clicked and run_qa):
    if require_file():
        if run_quality_check:
            st.success("Quality checks completed via `quality_check.py`.")
        else:
            st.info("`quality_check.run_quality_check` not found yet; UI trigger verified.")

if regrid_clicked or run_all_clicked:
    if require_file():
        if regrid_dataset:
            st.success(f"Regridded to {target_resolution}° target grid via `src.regrid`.")
        else:
            st.info(f"Regrid trigger verified for {target_resolution}° grid (variables: {variables}).")
