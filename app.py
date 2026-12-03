
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.express as px
import folium
import json
import matplotlib
import rasterio

from pathlib import Path
from affine import Affine
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    Resampling
)
from rasterio.transform import array_bounds
from folium.plugins import Fullscreen, MousePosition
from branca.colormap import LinearColormap


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Raniganj Mine Monitor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MAP_DIR = DATA_DIR / "maps"


# ==========================================
# CUSTOM UI
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
    color: #172b4d;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #0f766e;
}

.hero {
    background: linear-gradient(
        120deg, #102a43, #126b70
    );
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 32px;
}

.hero p {
    color: #d7f4f0;
    margin-top: 10px;
}

.section-card {
    background: white;
    padding: 20px;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD ACTUAL PROJECT DATA
# ==========================================

@st.cache_data
def load_data():

    with open(DATA_DIR / "statistics.json") as f:
        stats = json.load(f)

    with open(DATA_DIR / "reference_grid.json") as f:
        grid = json.load(f)

    with open(DATA_DIR / "raniganj_aoi.geojson") as f:
        aoi = json.load(f)

    bowls = pd.read_csv(
        DATA_DIR / "detected_bowls.csv"
    )

    risk_summary = pd.read_csv(
        DATA_DIR / "crack_risk_summary.csv"
    )

    with np.load(
        DATA_DIR / "deformation_data.npz",
        allow_pickle=False
    ) as f:

        arrays = {
            key: f[key]
            for key in f.files
        }

    return stats, grid, aoi, bowls, risk_summary, arrays


try:

    stats, grid, aoi, bowls, risk_summary, data = load_data()

except Exception as e:

    st.error("Unable to load project data.")
    st.write(str(e))
    st.info("Ensure the exported data folder is beside app.py.")
    st.stop()


velocity = data["velocity"]
displacement = data["displacement"]
coherence = data["coherence"]
timeseries = data["timeseries"]
dates = pd.to_datetime(data["dates"].astype(str), format="%Y%m%d")
bowl_map = data["bowl_map"]
crack_risk = data["crack_risk"]
reliable = data["reliable"].astype(bool)
aoi_mask = data["aoi_mask"].astype(bool)


# ==========================================
# GEOSPATIAL RASTER REPROJECTION
# ==========================================

@st.cache_data
def reproject_raster(array, categorical=False):

    source_transform = Affine(
        *grid["transform"][:6]
    )

    height, width = array.shape

    bounds = array_bounds(
        height,
        width,
        source_transform
    )

    dst_transform, dst_width, dst_height = (
        calculate_default_transform(
            grid["crs"],
            "EPSG:4326",
            width,
            height,
            *bounds
        )
    )

    destination = np.full(
        (dst_height, dst_width),
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=array.astype(np.float32),
        destination=destination,
        src_transform=source_transform,
        src_crs=grid["crs"],
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=(
            Resampling.nearest
            if categorical
            else Resampling.bilinear
        )
    )

    west, south, east, north = array_bounds(
        dst_height,
        dst_width,
        dst_transform
    )

    leaflet_bounds = [
        [south, west],
        [north, east]
    ]

    return destination, leaflet_bounds


# ==========================================
# CREATE COLOURED MAP OVERLAYS
# ==========================================

@st.cache_data
def continuous_overlay(array, cmap_name, vmin, vmax):

    raster, bounds = reproject_raster(array)

    valid = np.isfinite(raster)

    normalized = np.clip(
        (raster - vmin) / max(vmax - vmin, 1e-6),
        0,
        1
    )

    normalized = np.nan_to_num(normalized)

    cmap = matplotlib.colormaps[cmap_name]

    rgba = (cmap(normalized) * 255).astype(np.uint8)

    rgba[..., 3] = np.where(valid, 255, 0)

    return rgba, bounds


@st.cache_data
def risk_overlay():

    array = np.where(
        crack_risk > 0,
        crack_risk,
        np.nan
    )

    raster, bounds = reproject_raster(
        array,
        categorical=True
    )

    rgba = np.zeros(
        (*raster.shape, 4),
        dtype=np.uint8
    )

    colours = {
        1: [46, 204, 113, 255],
        2: [241, 196, 15, 255],
        3: [231, 76, 60, 255]
    }

    for level, colour in colours.items():
        rgba[raster == level] = colour

    return rgba, bounds


@st.cache_data
def bowl_overlay():

    array = np.where(
        bowl_map > 0,
        1,
        np.nan
    )

    raster, bounds = reproject_raster(
        array,
        categorical=True
    )

    rgba = np.zeros(
        (*raster.shape, 4),
        dtype=np.uint8
    )

    rgba[raster == 1] = [220, 38, 38, 255]

    return rgba, bounds


# ==========================================
# INTERACTIVE GIS MAP
# ==========================================

def create_map(
    layer="LOS Velocity",
    opacity=0.75,
    selected_bowl=None
):

    m = folium.Map(
        location=[23.66, 87.08],
        zoom_start=12,
        tiles=None,
        control_scale=True
    )

    folium.TileLayer(
        "OpenStreetMap",
        name="Street Map"
    ).add_to(m)

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/"
            "rest/services/World_Imagery/"
            "MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Esri World Imagery",
        name="Satellite Imagery"
    ).add_to(m)

    folium.GeoJson(
        aoi,
        name="Study Area",
        style_function=lambda feature: {
            "color": "#0f766e",
            "weight": 2,
            "fillOpacity": 0
        }
    ).add_to(m)

    if layer == "LOS Velocity":

        limit = max(
            float(np.nanpercentile(
                np.abs(velocity), 98
            )),
            0.001
        )

        image, bounds = continuous_overlay(
            velocity, "RdBu", -limit, limit
        )

        LinearColormap(
            ["#67001f", "#ffffff", "#053061"],
            vmin=-limit,
            vmax=limit,
            caption="LOS velocity (mm/year)"
        ).add_to(m)

    elif layer == "Cumulative Displacement":

        limit = max(
            float(np.nanpercentile(
                np.abs(displacement), 98
            )),
            0.001
        )

        image, bounds = continuous_overlay(
            displacement, "RdBu", -limit, limit
        )

        LinearColormap(
            ["#67001f", "#ffffff", "#053061"],
            vmin=-limit,
            vmax=limit,
            caption="LOS displacement (mm)"
        ).add_to(m)

    elif layer == "Temporal Coherence":

        image, bounds = continuous_overlay(
            np.where(aoi_mask, coherence, np.nan),
            "viridis",
            0,
            1
        )

        LinearColormap(
            ["#440154", "#21918c", "#fde725"],
            vmin=0,
            vmax=1,
            caption="Temporal coherence"
        ).add_to(m)

    elif layer == "Subsidence Bowls":

        image, bounds = bowl_overlay()

    else:

        image, bounds = risk_overlay()

    folium.raster_layers.ImageOverlay(
        image=image,
        bounds=bounds,
        opacity=opacity,
        name=layer,
        interactive=False
    ).add_to(m)

    marker_group = folium.FeatureGroup(
        name="Candidate Bowl Locations",
        show=True
    )

    for _, row in bowls.iterrows():

        bowl_id = int(row["bowl_id"])

        popup = f"""
        <b>Candidate Bowl B{bowl_id}</b><br>
        Area: {row['area_hectares']:.2f} ha<br>
        Mean LOS velocity:
        {row['mean_velocity_mm_year']:.2f} mm/year<br>
        Mean displacement:
        {row['mean_displacement_mm']:.2f} mm<br>
        Coherence:
        {row['mean_temporal_coherence']:.3f}
        """

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=8 if bowl_id == selected_bowl else 5,
            color=(
                "#2563eb"
                if bowl_id == selected_bowl
                else "#991b1b"
            ),
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.85,
            tooltip=f"Bowl B{bowl_id}",
            popup=folium.Popup(popup, max_width=300)
        ).add_to(marker_group)

    marker_group.add_to(m)

    m.fit_bounds(bounds)

    if selected_bowl is not None:

        selected = bowls[
            bowls["bowl_id"] == selected_bowl
        ].iloc[0]

        m.location = [
            selected["latitude"],
            selected["longitude"]
        ]

    Fullscreen().add_to(m)
    MousePosition().add_to(m)
    folium.LayerControl().add_to(m)

    return m


def display_map(m, height=600):

    components.html(
        m.get_root().render(),
        height=height,
        scrolling=False
    )


def show_map_image(filename):

    path = MAP_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)


def download_csv(df, filename, label):

    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("🌍 Mine Monitor")
    st.caption("Raniganj Coalfields | InSAR Analytics")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Deformation Explorer",
            "Subsidence Bowls",
            "Crack Susceptibility",
            "Time-Series Analysis",
            "Reports & Downloads",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Study Information")

    st.write("📍 Raniganj, West Bengal")
    st.write("🛰️ Sentinel-1")
    st.write("📅 Jan – May 2024")
    st.write("📐 40 m pixel spacing")
    st.write("📡 Ascending orbit")

    st.divider()

    st.caption(
        "Academic research prototype. "
        "Not an operational hazard warning system."
    )


# ==========================================
# OVERVIEW DASHBOARD
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>Raniganj Mine Monitor</h1>
        <p>
        Satellite-based ground deformation monitoring,
        subsidence bowl identification and surface
        crack susceptibility analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Candidate Bowls",
        stats["total_bowls"]
    )

    c2.metric(
        "Detected Bowl Area",
        f"{stats['bowl_area_hectares']:.2f} ha"
    )

    c3.metric(
        "Reliable Coverage",
        f"{stats['reliable_coverage']:.2f}%"
    )

    c4.metric(
        "High Susceptibility",
        f"{stats['high_susceptibility_hectares']:.2f} ha"
    )

    st.subheader("Study Area & Detected Regions")

    left, right = st.columns([3, 1])

    with left:

        display_map(
            create_map("LOS Velocity"),
            height=550
        )

    with right:

        st.metric(
            "Satellite Acquisitions",
            stats["acquisitions"]
        )

        st.metric(
            "Interferograms",
            stats["interferograms"]
        )

        st.metric(
            "Mean Temporal Coherence",
            f"{stats['mean_temporal_coherence']:.3f}"
        )

        st.metric(
            "Minimum LOS Velocity",
            f"{stats['min_velocity']:.2f} mm/yr"
        )

    st.subheader("Analysis Summary")

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            bowls.nlargest(10, "area_hectares"),
            x="bowl_id",
            y="area_hectares",
            title="Largest Candidate Subsidence Bowls",
            labels={
                "bowl_id": "Bowl ID",
                "area_hectares": "Area (ha)"
            },
            color_discrete_sequence=["#0f766e"]
        )

        fig.update_xaxes(type="category")
        fig.update_layout(template="plotly_white")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:

        fig = px.pie(
            risk_summary,
            names="susceptibility",
            values="area_hectares",
            hole=0.55,
            title="Assessed Crack Susceptibility",
            color="susceptibility",
            color_discrete_map={
                "Low": "#2ecc71",
                "Moderate": "#f1c40f",
                "High": "#e74c3c"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "Results represent relative LOS deformation "
        "and preliminary susceptibility screening, "
        "not confirmed mining-induced damage."
    )


# ==========================================
# DEFORMATION EXPLORER
# ==========================================

elif page == "Deformation Explorer":

    st.title("Deformation Explorer")

    st.write(
        "Explore satellite-derived ground deformation "
        "and reliability across the study area."
    )

    c1, c2 = st.columns([2, 1])

    with c1:

        layer = st.selectbox(
            "Select Map Layer",
            [
                "LOS Velocity",
                "Cumulative Displacement",
                "Temporal Coherence",
                "Subsidence Bowls",
                "Crack Susceptibility"
            ]
        )

    with c2:

        opacity = st.slider(
            "Overlay Opacity",
            0.0, 1.0, 0.75, 0.05
        )

    display_map(
        create_map(layer, opacity),
        height=650
    )

    if layer == "Crack Susceptibility":

        st.markdown(
            "🟢 Low · 🟡 Moderate · 🔴 High · "
            "Transparent: Unassessed"
        )

    elif layer == "Subsidence Bowls":

        st.markdown(
            "🔴 Candidate subsidence regions"
        )

    st.subheader("Scientific Map")

    map_files = {
        "LOS Velocity": "01_velocity_map.png",
        "Cumulative Displacement":
            "02_displacement_map.png",
        "Temporal Coherence":
            "03_temporal_coherence.png",
        "Subsidence Bowls":
            "04_subsidence_bowls.png",
        "Crack Susceptibility":
            "06_crack_susceptibility.png"
    }

    show_map_image(map_files[layer])

    st.caption(
        "Negative LOS values indicate movement away "
        "from the satellite. Positive values indicate "
        "movement toward the satellite. LOS movement "
        "is not equivalent to vertical displacement."
    )


# ==========================================
# SUBSIDENCE BOWL ANALYSIS
# ==========================================

elif page == "Subsidence Bowls":

    st.title("Subsidence Bowl Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric("Detected Candidates", len(bowls))

    c2.metric(
        "Total Area",
        f"{bowls['area_hectares'].sum():.2f} ha"
    )

    c3.metric(
        "Largest Candidate",
        f"{bowls['area_hectares'].max():.2f} ha"
    )

    selected_id = st.selectbox(
        "Select a Candidate Bowl",
        bowls["bowl_id"].astype(int).tolist(),
        format_func=lambda x: f"Bowl B{x}"
    )

    selected = bowls[
        bowls["bowl_id"] == selected_id
    ].iloc[0]

    left, right = st.columns([3, 1])

    with left:

        display_map(
            create_map(
                "Subsidence Bowls",
                selected_bowl=selected_id
            ),
            height=550
        )

    with right:

        st.subheader(f"Bowl B{selected_id}")

        st.metric(
            "Area",
            f"{selected['area_hectares']:.2f} ha"
        )

        st.metric(
            "Mean LOS Velocity",
            f"{selected['mean_velocity_mm_year']:.2f} mm/yr"
        )

        st.metric(
            "Mean Displacement",
            f"{selected['mean_displacement_mm']:.2f} mm"
        )

        st.metric(
            "Temporal Coherence",
            f"{selected['mean_temporal_coherence']:.3f}"
        )

        st.write(
            f"Latitude: {selected['latitude']:.6f}"
        )

        st.write(
            f"Longitude: {selected['longitude']:.6f}"
        )

    st.subheader("Detected Candidate Regions")

    min_area = st.slider(
        "Minimum area (hectares)",
        0.0,
        float(bowls["area_hectares"].max()),
        0.0
    )

    filtered = bowls[
        bowls["area_hectares"] >= min_area
    ].sort_values(
        "area_hectares",
        ascending=False
    )

    st.dataframe(
        filtered.round(4),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        filtered,
        "detected_bowls.csv",
        "Download Bowl Results"
    )

    show_map_image("04_subsidence_bowls.png")

    st.caption(
        "Candidate regions were identified using "
        "LOS velocity ≤ -30 mm/year, cumulative "
        "displacement ≤ -10 mm, temporal coherence "
        "≥ 0.7 and at least 10 connected pixels."
    )


# ==========================================
# CRACK SUSCEPTIBILITY
# ==========================================

elif page == "Crack Susceptibility":

    st.title("Surface Crack Susceptibility")

    st.write(
        "Relative susceptibility based on displacement "
        "gradients and proximity to detected bowls."
    )

    area = risk_summary.set_index(
        "susceptibility"
    )["area_hectares"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Low Susceptibility",
        f"{area.get('Low', 0):.2f} ha"
    )

    c2.metric(
        "Moderate Susceptibility",
        f"{area.get('Moderate', 0):.2f} ha"
    )

    c3.metric(
        "High Susceptibility",
        f"{area.get('High', 0):.2f} ha"
    )

    display_map(
        create_map("Crack Susceptibility"),
        height=600
    )

    st.markdown(
        "🟢 Low · 🟡 Moderate · 🔴 High · "
        "Transparent: Unassessed"
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.pie(
            risk_summary,
            names="susceptibility",
            values="area_hectares",
            hole=0.55,
            title="Susceptibility Distribution",
            color="susceptibility",
            color_discrete_map={
                "Low": "#2ecc71",
                "Moderate": "#f1c40f",
                "High": "#e74c3c"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:

        fig = px.bar(
            risk_summary,
            x="susceptibility",
            y="area_hectares",
            color="susceptibility",
            title="Area by Susceptibility Class",
            color_discrete_map={
                "Low": "#2ecc71",
                "Moderate": "#f1c40f",
                "High": "#e74c3c"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.dataframe(
        risk_summary,
        hide_index=True,
        use_container_width=True
    )

    tab1, tab2 = st.tabs([
        "Susceptibility Map",
        "Deformation Gradient"
    ])

    with tab1:
        show_map_image("06_crack_susceptibility.png")

    with tab2:
        show_map_image("05_deformation_gradient.png")

    st.warning(
        "The susceptibility index is heuristic, "
        "not a crack probability or a confirmed "
        "surface crack detection. Unassessed areas "
        "must not be interpreted as safe."
    )


# ==========================================
# TIME-SERIES ANALYSIS
# ==========================================

elif page == "Time-Series Analysis":

    st.title("Displacement Time-Series Analysis")

    selected_id = st.selectbox(
        "Select Candidate Bowl",
        bowls["bowl_id"].astype(int).tolist(),
        format_func=lambda x: f"Bowl B{x}"
    )

    region = (bowl_map == selected_id) & reliable

    if not region.any():

        st.warning("No reliable pixels in this region.")
        st.stop()

    values = timeseries[:, region]

    mean_series = np.nanmean(values, axis=1)
    median_series = np.nanmedian(values, axis=1)

    mean_series = mean_series - mean_series[0]
    median_series = median_series - median_series[0]

    series_df = pd.DataFrame({
        "Date": dates,
        "Mean LOS displacement (mm)": mean_series,
        "Median LOS displacement (mm)": median_series
    })

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Bowl",
        f"B{selected_id}"
    )

    c2.metric(
        "Final Mean Displacement",
        f"{mean_series[-1]:.2f} mm"
    )

    c3.metric(
        "Acquisition Dates",
        len(dates)
    )

    fig = px.line(
        series_df,
        x="Date",
        y=[
            "Mean LOS displacement (mm)",
            "Median LOS displacement (mm)"
        ],
        markers=True,
        title=f"Bowl B{selected_id} — LOS Displacement",
        labels={
            "value": "Relative displacement (mm)",
            "variable": "Statistic"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_layout(
        template="plotly_white",
        height=480
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Acquisition-wise Results")

    st.dataframe(
        series_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        series_df,
        f"bowl_B{selected_id}_timeseries.csv",
        "Download Time-Series Data"
    )

    st.caption(
        "The chart uses actual SBAS displacement "
        "values averaged across the selected "
        "candidate region. The region is fixed "
        "across dates; its boundary evolution "
        "is not tracked independently."
    )


# ==========================================
# REPORTS AND DOWNLOADS
# ==========================================

elif page == "Reports & Downloads":

    st.title("Reports & Downloads")

    st.subheader("Project Statistics")

    stats_df = pd.DataFrame(
        list(stats.items()),
        columns=["Parameter", "Value"]
    )

    stats_df["Value"] = stats_df["Value"].astype(str)

    st.dataframe(
        stats_df,
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        stats_df,
        "project_statistics.csv",
        "Download Project Statistics"
    )

    c1, c2 = st.columns(2)

    with c1:

        download_csv(
            bowls,
            "detected_bowls.csv",
            "Download All Bowl Data"
        )

    with c2:

        download_csv(
            risk_summary,
            "crack_risk_summary.csv",
            "Download Susceptibility Results"
        )

    st.subheader("Download Scientific Maps")

    for path in sorted(MAP_DIR.glob("*.png")):

        with st.expander(
            path.stem.replace("_", " ").title()
        ):

            st.image(
                str(path),
                use_container_width=True
            )

            st.download_button(
                "Download PNG",
                data=path.read_bytes(),
                file_name=path.name,
                mime="image/png",
                key=path.name
            )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About the Project")

    st.subheader(
        "Underground Coal Mining Subsidence Bowl "
        "Tracking and Surface Crack Prediction "
        "in Raniganj Coalfields"
    )

    st.write("""
    This academic prototype uses satellite radar
    interferometry to investigate ground deformation
    in the Raniganj coalfield study area.

    Sentinel-1 SAR acquisitions are processed using
    ASF HyP3 and MintPy SBAS time-series analysis.
    The resulting deformation maps are used to
    identify candidate subsidence regions and
    estimate relative surface crack susceptibility.
    """)

    st.subheader("Processing Workflow")

    st.code("""
Sentinel-1 SAR Data
        ↓
ASF HyP3 Interferogram Generation
        ↓
Raster Cropping and Quality Assessment
        ↓
MintPy SBAS Time-Series Inversion
        ↓
LOS Displacement and Velocity Maps
        ↓
Connected-Component Bowl Detection
        ↓
Gradient-Based Crack Susceptibility
        ↓
Interactive Streamlit Dashboard
    """, language="text")

    st.subheader("Dataset")

    st.write("""
    - Satellite: Sentinel-1
    - Orbit: Ascending, Path 85, Frame 73
    - Study period: 4 January – 27 May 2024
    - Acquisitions: 12
    - Interferograms: 21
    - Pixel spacing: 40 metres
    - Study area: Raniganj pilot region
    """)

    st.subheader("Data Sources")

    st.markdown("""
    - [Alaska Satellite Facility](https://asf.alaska.edu/)
    - [ASF Vertex](https://search.asf.alaska.edu/)
    - [HyP3](https://hyp3-docs.asf.alaska.edu/)
    - [MintPy](https://github.com/insarlab/MintPy)
    - [Copernicus Sentinel-1](https://dataspace.copernicus.eu/)
    """)

    st.subheader("Limitations")

    st.write("""
    - Ascending-orbit LOS deformation is not a direct
      measurement of vertical subsidence.
    - Reference-point stability has not been
      independently verified.
    - Advanced atmospheric and unwrapping corrections
      were omitted in this prototype.
    - Annualized velocity is estimated from a
      144-day observation period.
    - Candidate regions are not independently
      confirmed as mining-induced subsidence.
    - Individual surface cracks cannot be resolved
      directly at 40 m pixel spacing.
    - Susceptibility thresholds and weights are
      heuristic and require field validation.
    - Bowl boundary evolution and future crack
      occurrence are not independently predicted.
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Raniganj Mine Monitor |
    Sentinel-1 · HyP3 · MintPy · Streamlit
    <br>
    Academic Research Prototype
</div>
""", unsafe_allow_html=True)
