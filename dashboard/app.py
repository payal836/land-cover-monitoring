"""
dashboard/app.py — Streamlit Interactive Dashboard
=====================================================
Main entry point for the Environmental Monitoring Dashboard.
Connects all pipeline modules into a seamless, automated workflow.

Run with: streamlit run dashboard/app.py
"""

import os
import sys
import hashlib
import numpy as np
import streamlit as st
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

# ── Add project root to path ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.geolocation import get_location_info, get_bounding_box
from utils.visualization import (
    plot_land_cover_map, plot_transition_heatmap, plot_pie_chart,
    plot_urban_growth, plot_gauge, plot_green_cover_loss,
    plot_satellite_image, plot_metrics_summary, CLASS_COLORS, DISPLAY_NAMES
)
from utils.aqi import fetch_aqi_by_city, fetch_aqi_by_coords
from pipeline.preprocessing import preprocess_image
from pipeline.classification import (
    classify_image, load_model, classify_patches,
    reconstruct_map, compute_distribution, compute_grouped_distribution,
    class_map_to_rgb
)
from pipeline.transition_analysis import (
    full_transition_analysis, compute_class_changes
)
from pipeline.environmental_metrics import (
    compute_all_metrics, format_metrics_report
)

# ── Load API Keys ──
AQI_TOKEN = os.getenv("WAQI_API_KEY")


# ─────────────────────────── Page Configuration ─────────────────────

st.set_page_config(
    page_title="🌍 Environmental Monitoring Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── Custom CSS ──────────────────────────────

st.markdown("""
<style>
    /* Main app styling */
    .main { background-color: #0e1117; }

    /* Custom header */
    .dashboard-header {
        background: linear-gradient(135deg, #1a5276 0%, #2ecc71 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 25px;
        color: white;
        text-align: center;
    }
    .dashboard-header h1 {
        margin: 0;
        font-size: 2.2em;
        font-weight: 700;
    }
    .dashboard-header p {
        margin: 5px 0 0 0;
        opacity: 0.9;
        font-size: 1.1em;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1c2833 0%, #2c3e50 100%);
        border-radius: 10px;
        padding: 20px;
        border-left: 4px solid #2ecc71;
        margin-bottom: 10px;
    }
    .metric-card h3 {
        color: #2ecc71;
        margin: 0 0 10px 0;
        font-size: 1.1em;
    }
    .metric-value {
        font-size: 2em;
        font-weight: 700;
        color: white;
    }

    /* Status indicators */
    .status-good { color: #2ecc71; }
    .status-warning { color: #f1c40f; }
    .status-danger { color: #e74c3c; }

    /* Section headers */
    .section-header {
        border-bottom: 2px solid #2ecc71;
        padding-bottom: 8px;
        margin: 30px 0 15px 0;
        color: #ecf0f1;
    }

    /* Hide Streamlit menu items */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── Header ──────────────────────────────────

st.markdown("""
<div class="dashboard-header">
    <h1>🛰️ Dynamic Environmental Monitoring System</h1>
    <p>Satellite-Based Land Cover Analysis & Change Detection using EfficientNet-B0</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────── Sidebar ─────────────────────────────────

with st.sidebar:
    st.markdown("## 📍 Input Configuration")

    # Input method selection
    input_method = st.radio(
        "Location input method:",
        ["📌 Location Name", "🌐 Coordinates (Lat/Lon)"],
        index=0,
        help="Choose how to specify the area of interest"
    )

    if input_method == "📌 Location Name":
        location_name = st.text_input(
            "Location Name",
            value="Delhi, India",
            help="Enter a city, region, or landmark name"
        )
        use_coords = False
    else:
        col1, col2 = st.columns(2)
        with col1:
            lat = st.number_input("Latitude", value=28.6139, format="%.4f")
        with col2:
            lon = st.number_input("Longitude", value=77.2090, format="%.4f")
        location_name = f"({lat:.4f}, {lon:.4f})"
        use_coords = True

    st.markdown("---")
    st.markdown("## 📅 Time Period Selection")

    col1, col2 = st.columns(2)
    with col1:
        year_t1 = st.selectbox(
            "Period T1 (Before)",
            range(2016, 2025),
            index=0,
            help="Earlier time period"
        )
    with col2:
        year_t2 = st.selectbox(
            "Period T2 (After)",
            range(2016, 2026),
            index=7,
            help="Later time period"
        )

    st.markdown("---")
    st.markdown("## 🗺️ Region Settings")

    region_size = st.slider(
        "Region Size (km)",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
        help="Half-width of the analysis area"
    )

    patch_size = st.selectbox(
        "Patch Size",
        [64, 128, 224],
        index=0,
        help="Crop size before resizing to 64×64 for the model. Smaller (64) = research standard."
    )

    stride = st.selectbox(
        "Stride (overlap)",
        [16, 32, 64, 96, 112, 128, 224],
        index=0,
        help="Lower stride (16) = more overlap = research-grade dense mapping"
    )

    st.caption(
        "Smaller patches + overlap = better accuracy (more patches, slower run)."
    )

    st.markdown("---")

    # Data source selection
    st.markdown("## 🛰️ Data Source")
    use_demo = st.checkbox(
        "Demo Mode (synthetic data)",
        value=False,
        help="Use synthetic data instead of real satellite imagery"
    )

    if not use_demo:
        gee_project_id = st.text_input(
            "GEE Cloud Project ID",
            value=os.getenv("GEE_PROJECT_ID", ""),
            help="Your Google Cloud project ID with Earth Engine API enabled. "
                 "Find it at https://console.cloud.google.com/"
        )
    else:
        gee_project_id = ""

    st.markdown("---")

    # Run button
    run_pipeline = st.button(
        "🚀 Run Analysis",
        use_container_width=True,
        type="primary",
    )

    # Clear cache button
    if st.button("🗑️ Clear All Caches", use_container_width=True):
        st.cache_data.clear()
        # Also clear disk cache
        import shutil
        cache_dir = PROJECT_ROOT / "data" / "satellite_images"
        if cache_dir.exists():
            shutil.rmtree(str(cache_dir))
            cache_dir.mkdir(parents=True, exist_ok=True)
        st.success("✅ All caches cleared! Run analysis again.")

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; opacity: 0.6; font-size: 0.85em;">
        🌍 Environmental Monitoring v1.0<br>
        Powered by EfficientNet-B0<br>
        Data: Sentinel-2 / Landsat-8
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────── Pipeline Functions ──────────────────────

@st.cache_data(show_spinner=False)
def resolve_location(location_name, use_coords, lat=None, lon=None, region_size=10):
    """Resolve location to coordinates and bounding box."""
    if use_coords:
        return get_location_info(location_name, lat=lat, lon=lon, size_km=region_size)
    else:
        return get_location_info(location_name, size_km=region_size)


@st.cache_data(show_spinner=False)
def fetch_data(bbox, year, use_demo=False, project_id=None, _location_key=None):
    """Fetch satellite data for a given year."""
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    if use_demo:
        from pipeline.data_fetch import generate_demo_data
        seed_str = f"{bbox['min_lat']}_{bbox['min_lon']}_{year}"
        seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**31)
        return generate_demo_data(bbox, image_size=512, seed=seed)
    else:
        from pipeline.data_fetch import fetch_satellite_image
        image, metadata = fetch_satellite_image(
            bbox, start_date, end_date, use_cache=True,
            project_id=project_id, use_indices=True,
        )
        print(f"[DASHBOARD] Image shape: {image.shape}")
        return image, metadata


def run_classification(image, patch_size=128, stride=64):
    """Run classification on an image (no caching — must re-run per location)."""
    # FORCE HD Mode for Multispectral Model (13 bands)
    if image.ndim == 3 and image.shape[2] == 13:
        patch_size = 64
        stride = 16
        print(f"[APP] Forcing HD Mode for 13-band MS model (64px patches, 16px stride)")
        
    return classify_image(image, patch_size=patch_size, stride=stride)


# ─────────────────────────── Main Pipeline ───────────────────────────

if run_pipeline:
    try:
        # ── Step 1: Resolve Location ──
        with st.status("🔍 Resolving location...", expanded=True) as status:
            st.write("Geocoding location input...")

            if use_coords:
                location_info = resolve_location(
                    location_name, True, lat=lat, lon=lon, region_size=region_size
                )
            else:
                location_info = resolve_location(
                    location_name, False, region_size=region_size
                )

            bbox = location_info["bbox"]
            st.write(f"📍 **{location_info['name']}** — "
                     f"({location_info['latitude']:.4f}, {location_info['longitude']:.4f})")
            st.write(f"📐 Region: {region_size*2}×{region_size*2} km")
            status.update(label="✅ Location resolved!", state="complete")

        # ── Step 2: Fetch Data & Classify ──
        location_key = f"{bbox['min_lat']:.6f}_{bbox['min_lon']:.6f}_{bbox['max_lat']:.6f}_{bbox['max_lon']:.6f}"
        if use_demo:
            # ═══ DEMO MODE ═══
            # Generate synthetic imagery + classification directly
            # (synthetic blobs can't be classified by EfficientNet,
            #  so we generate class maps from location profiles)
            with st.status("🛰️ Generating demo data...", expanded=True) as status:
                st.write(f"Generating synthetic imagery for **{year_t1}** (T1)...")
                image_t1, meta_t1 = fetch_data(bbox, year_t1, True,
                                               project_id="",
                                               _location_key=location_key)
                st.write(f"  Source: {meta_t1.get('source', 'N/A')} | "
                         f"Shape: {image_t1.shape}")

                st.write(f"Generating synthetic imagery for **{year_t2}** (T2)...")
                image_t2, meta_t2 = fetch_data(bbox, year_t2, True,
                                               project_id="",
                                               _location_key=location_key)
                st.write(f"  Source: {meta_t2.get('source', 'N/A')} | "
                         f"Shape: {image_t2.shape}")
                status.update(label="✅ Demo data generated!", state="complete")

            with st.status("🧠 Generating classification...", expanded=True) as status:
                from pipeline.data_fetch import generate_demo_classification

                seed_str1 = f"{bbox['min_lat']}_{bbox['min_lon']}_{year_t1}_cls"
                seed_t1 = int(hashlib.md5(seed_str1.encode()).hexdigest(), 16) % (2**31)
                st.write(f"Classifying T1 ({year_t1})...")
                result_t1 = generate_demo_classification(bbox, year_t1,
                                                          image_size=image_t1.shape[0],
                                                          seed=seed_t1)
                st.write(f"  Classes found: {len(result_t1['distribution'])} | "
                         f"Avg confidence: {result_t1['confidence_mean']:.3f}")

                seed_str2 = f"{bbox['min_lat']}_{bbox['min_lon']}_{year_t2}_cls"
                seed_t2 = int(hashlib.md5(seed_str2.encode()).hexdigest(), 16) % (2**31)
                st.write(f"Classifying T2 ({year_t2})...")
                result_t2 = generate_demo_classification(bbox, year_t2,
                                                          image_size=image_t2.shape[0],
                                                          seed=seed_t2)
                st.write(f"  Classes found: {len(result_t2['distribution'])} | "
                         f"Avg confidence: {result_t2['confidence_mean']:.3f}")
                status.update(label="✅ Classification complete!", state="complete")

        else:
            # ═══ GEE MODE ═══
            # Fetch real satellite data + classify with EfficientNet
            with st.status(f"🛰️ Fetching satellite data...", expanded=True) as status:
                st.write(f"Fetching data for **{year_t1}** (T1)...")
                image_t1, meta_t1 = fetch_data(bbox, year_t1, False,
                                               project_id=gee_project_id,
                                               _location_key=location_key)
                st.write(f"  Source: {meta_t1.get('source', 'N/A')} | "
                         f"Shape: {image_t1.shape} | "
                         f"Range: [{np.nanmin(image_t1):.4f}, {np.nanmax(image_t1):.4f}]")

                st.write(f"Fetching data for **{year_t2}** (T2)...")
                image_t2, meta_t2 = fetch_data(bbox, year_t2, False,
                                               project_id=gee_project_id,
                                               _location_key=location_key)
                st.write(f"  Source: {meta_t2.get('source', 'N/A')} | "
                         f"Shape: {image_t2.shape} | "
                         f"Range: [{np.nanmin(image_t2):.4f}, {np.nanmax(image_t2):.4f}]")

                # ── Validate satellite data ──
                var_t1, var_t2 = np.var(image_t1), np.var(image_t2)
                st.write(f"  Variance T1: {var_t1:.4f} | Variance T2: {var_t2:.4f}")

                if var_t1 < 1e-4 or var_t2 < 1e-4:
                    st.warning("⚠️ **Warning: Image variance is very low. Invalid image data.**")
                if np.nanmean(image_t1) > 0.95 or np.nanmean(image_t2) > 0.95:
                    st.warning("⚠️ **Warning: Image appears completely white.**")

                 # Histogram Debug output
                with st.expander("📊 View Pixel Histograms (Debug)"):
                    import matplotlib.pyplot as plt
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
                    ax1.hist(image_t1.ravel(), bins=50, color='blue', alpha=0.7)
                    ax1.set_title(f"T1 Histogram (var={var_t1:.4f})")
                    ax2.hist(image_t2.ravel(), bins=50, color='blue', alpha=0.7)
                    ax2.set_title(f"T2 Histogram (var={var_t2:.4f})")
                    st.pyplot(fig)

                if np.nanmax(image_t1) < 1e-4 or np.nanmax(image_t2) < 1e-4:
                    st.error(
                        "❌ **Satellite data is blank (all pixel values ≈ 0).** "
                        "This usually means GEE authentication failed or the region has no imagery."
                    )
                    st.stop()

                status.update(label="✅ Data fetched and verified!", state="complete")

            # ── Check Model ──
            model_path = PROJECT_ROOT / "models" / "efficientnet_model.pth"
            if not model_path.exists():
                st.error(
                    "⚠️ **Model not found!** Please train the model first:\n\n"
                    "```\npython train_model.py\n```\n\n"
                    "The model will be saved to `models/efficientnet_model.pth`"
                )
                st.stop()

            # ── Classification ──
            with st.status("🧠 Running classification...", expanded=True) as status:
                if var_t1 < 1e-4 or var_t2 < 1e-4:
                    st.write("⚠️ Skipping prediction: Invalid image data (too low variance).")
                    st.stop()
                    
                st.write(f"Classifying T1 ({year_t1})...")
                result_t1 = run_classification(image_t1, patch_size, stride)
                st.write(f"  Classes found: {len(result_t1['distribution'])} | "
                         f"Avg confidence: {result_t1['confidence_mean']:.3f}")
                for name, pct in result_t1["distribution"].items():
                    if pct > 70.0:
                        st.warning(f"⚠️ **Warning**: Model is overgeneralizing. >70% pixels classified as **{name}** in T1.")

                st.write(f"Classifying T2 ({year_t2})...")
                result_t2 = run_classification(image_t2, patch_size, stride)
                st.write(f"  Classes found: {len(result_t2['distribution'])} | "
                         f"Avg confidence: {result_t2['confidence_mean']:.3f}")
                for name, pct in result_t2["distribution"].items():
                    if pct > 70.0:
                        st.warning(f"⚠️ **Warning**: Model is overgeneralizing. >70% pixels classified as **{name}** in T2.")
                
                # 🚀 ELITE RESEARCH UPGRADE: Temporal Consistency Enforcement
                # Ensures Urban areas are permanent and filters out classification noise
                from pipeline.classification import enforce_temporal_consistency
                result_t2["class_map"] = enforce_temporal_consistency(
                    result_t1["class_map"], 
                    result_t2["class_map"], 
                    result_t2["class_names"],
                    result_t2["confidence_map"]
                )
                
                status.update(label="✅ Classification complete!", state="complete")

        # ── Step 5: Transition Analysis ──
        with st.status("📊 Analyzing changes...", expanded=True) as status:
            st.write("Computing transition matrix...")
            transition = full_transition_analysis(
                result_t1["class_map"],
                result_t2["class_map"],
                result_t1["class_names"]
            )
            st.write(f"  Total area changed: {transition['total_changed_pct']:.1f}%")

            class_changes = compute_class_changes(
                result_t1["distribution"],
                result_t2["distribution"]
            )
            status.update(label="✅ Analysis complete!", state="complete")

        # ── Step 6: Environmental Metrics ──
        with st.status("🌱 Computing environmental metrics...", expanded=True) as status:
            st.write("Fetching real-time air quality data (AQI)...")
            # Fetch AQI based on input method
            if use_coords:
                AQI_real = fetch_aqi_by_coords(lat, lon, AQI_TOKEN)
            else:
                AQI_real = fetch_aqi_by_city(location_name, AQI_TOKEN)
            
            st.write(f"  Live AQI: {AQI_real}")
            
            st.write("Computing SSI, PRI, LDI, and other hybrid metrics...")
            metrics = compute_all_metrics(
                result_t1["distribution"],
                result_t2["distribution"],
                AQI_real=AQI_real,
                class_map_t2=result_t2["class_map"],
                image_t2=image_t2,
                class_names=result_t2["class_names"]
            )
            st.write(f"  Environmental Health Score: {metrics['environmental_health_score']}/100")
            status.update(label="✅ Metrics computed!", state="complete")

        # ══════════════════════════════════════════════════════════════
        # ██ DISPLAY RESULTS ██
        # ══════════════════════════════════════════════════════════════

        st.markdown("---")
        st.markdown("## 📊 Analysis Results")

        # ── Location Info Bar ──
        loc_col1, loc_col2, loc_col3, loc_col4 = st.columns(4)
        with loc_col1:
            st.metric("📍 Location", location_info["name"])
        with loc_col2:
            st.metric("📅 Period", f"{year_t1} → {year_t2}")
        with loc_col3:
            st.metric("💨 Real-Time AQI", metrics["aqi_real"])
        with loc_col4:
            health = metrics["environmental_health_score"]
            delta_color = "normal" if health >= 50 else "inverse"
            st.metric("🌱 Health Score", f"{health}/100")

        # ── Section 1: Satellite Images ──
        st.markdown("### 🛰️ Satellite Imagery")
        col1, col2 = st.columns(2)
        with col1:
            fig = plot_satellite_image(image_t1, f"T1: {year_t1}")
            st.pyplot(fig)
        with col2:
            fig = plot_satellite_image(image_t2, f"T2: {year_t2}")
            st.pyplot(fig)

        # ── Section 2: Land Cover Maps ──
        st.markdown("### 🗺️ Land Cover Classification Maps")
        col1, col2 = st.columns(2)
        with col1:
            fig = plot_land_cover_map(
                result_t1["class_map"],
                result_t1["class_names"],
                f"Land Cover — {year_t1}"
            )
            st.pyplot(fig)
        with col2:
            fig = plot_land_cover_map(
                result_t2["class_map"],
                result_t2["class_names"],
                f"Land Cover — {year_t2}"
            )
            st.pyplot(fig)

        # ── Section 3: Uncertainty Heatmaps (Elite Research Mode) ──
        # This highlights exactly where the model is confident vs. confused (Heatmap of Confusion)
        st.markdown("### 🧠 Uncertainty Heatmaps (Model Confidence)")
        st.caption("Dark/Purple = Model is Confused | Bright Yellow = Model is Certain")
        col1, col2 = st.columns(2)
        with col1:
            from utils.visualization import plot_confidence_map
            fig = plot_confidence_map(result_t1["confidence_map"], f"Uncertainty — {year_t1}")
            st.pyplot(fig)
        with col2:
            fig = plot_confidence_map(result_t2["confidence_map"], f"Uncertainty — {year_t2}")
            st.pyplot(fig)

        # ── Section 4: Distribution Pie Charts ──
        st.markdown("### 🥧 Land Cover Distribution")
        col1, col2 = st.columns(2)
        with col1:
            fig = plot_pie_chart(
                result_t1["distribution"],
                f"Distribution — {year_t1}"
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = plot_pie_chart(
                result_t2["distribution"],
                f"Distribution — {year_t2}"
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Section 4: Transition Heatmap ──
        st.markdown("### 🔄 Transition Analysis")
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = plot_transition_heatmap(
                transition["normalized_matrix"],
                result_t1["class_names"],
                f"Land Cover Transitions ({year_t1} → {year_t2})"
            )
            st.pyplot(fig)
        with col2:
            st.markdown("**Top Transitions:**")
            for i, t in enumerate(transition["major_transitions"][:5], 1):
                from_name = DISPLAY_NAMES.get(t["from_class"], t["from_class"])
                to_name = DISPLAY_NAMES.get(t["to_class"], t["to_class"])
                st.write(f"{i}. **{from_name}** → **{to_name}**: {t['percentage']:.1f}%")

            st.metric(
                "Total Area Changed",
                f"{transition['total_changed_pct']:.1f}%"
            )

        # ── Section 5: Environmental Metrics ──
        st.markdown("### 🌱 Environmental Metrics")

        # Gauge charts row
        col1, col2, col3 = st.columns(3)
        with col1:
            fig = plot_gauge(
                metrics["ssi_scalar"], "Sustainability Stress (SSI)",
                min_val=0, max_val=2.0
            )
            st.plotly_chart(fig, use_container_width=True)
            st.metric("SSI (Sustainability)", f"{metrics['ssi_scalar']:.4f}")

        with col2:
            # PRI scalar is already normalized [0, 1] in the hybrid framework
            pri_display = metrics["pri_scalar"] * 100
            fig = plot_gauge(
                pri_display, "Pollution Risk (PRI)",
                min_val=0, max_val=100,
                thresholds={"low": 33, "medium": 66, "high": 100}
            )
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Pollution Risk", f"{metrics['pri_scalar']:.4f}")

        with col3:
            ldi_display = metrics["ldi_scalar"] * 100
            fig = plot_gauge(
                ldi_display, "Land Degradation (LDI)",
                min_val=0, max_val=100,
                thresholds={"low": 33, "medium": 66, "high": 100}
            )
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Degradation Index", f"{metrics['ldi_scalar']:.4f}")

        # ── Section 6: Comparison Charts ──
        st.markdown("### 📈 Comparative Analysis")
        col1, col2 = st.columns(2)

        with col1:
            urban_exp = metrics["urban_expansion"]
            fig = plot_urban_growth(
                urban_exp["urban_t1"], urban_exp["urban_t2"],
                str(year_t1), str(year_t2)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = plot_green_cover_loss(
                result_t1["distribution"],
                result_t2["distribution"],
                str(year_t1), str(year_t2)
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Section 7: Detailed Class Changes Table ──
        st.markdown("### 📋 Detailed Class Changes")

        import pandas as pd
        changes_data = []
        for cls, data in class_changes.items():
            display_name = DISPLAY_NAMES.get(cls, cls)
            changes_data.append({
                "Class": display_name,
                f"T1 ({year_t1}) %": data["t1"],
                f"T2 ({year_t2}) %": data["t2"],
                "Change (pp)": data["change"],
                "Change (%)": data["change_pct"],
            })

        df = pd.DataFrame(changes_data)
        df = df.sort_values("Change (pp)", ascending=True)

        # Color the change column
        st.dataframe(
            df.style.background_gradient(
                subset=["Change (pp)"],
                cmap="RdYlGn_r",
                vmin=-20, vmax=20
            ).format(precision=2),
            use_container_width=True,
            hide_index=True,
        )

        # ── Section 8: Metrics Summary Report ──
        st.markdown("### 📝 Environmental Report")
        with st.expander("View Full Metrics Report", expanded=False):
            report = format_metrics_report(metrics)
            st.code(report)

        # ── Success banner ──
        st.success(
            f"✅ Analysis complete for **{location_info['name']}** "
            f"({year_t1} → {year_t2}). "
            f"Environmental Health Score: **{metrics['environmental_health_score']}/100**"
        )

    except FileNotFoundError as e:
        st.error(f"❌ **File Not Found:** {e}")
    except ConnectionError as e:
        st.error(f"❌ **Connection Error:** {e}")
    except ValueError as e:
        st.error(f"❌ **Input Error:** {e}")
    except Exception as e:
        st.error(f"❌ **Error:** {e}")
        st.exception(e)

else:
    # ── Welcome screen when pipeline hasn't been run ──
    st.markdown("""
    <div style="text-align: center; padding: 60px 20px; opacity: 0.7;">
        <h2>👈 Configure your analysis in the sidebar</h2>
        <p style="font-size: 1.2em;">
            Enter a location, select time periods, and click <b>Run Analysis</b>
            to start the environmental monitoring pipeline.
        </p>
        <br>
        <p style="font-size: 1em;">
            🔹 Supports any global location<br>
            🔹 Sentinel-2 & Landsat-8 satellite data<br>
            🔹 EfficientNet-B0 land cover classification<br>
            🔹 Temporal change detection & environmental metrics
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Quick info columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("🛰️ **Data**\nSentinel-2 / Landsat-8")
    with col2:
        st.info("🧠 **Model**\nEfficientNet-B0")
    with col3:
        st.info("📊 **Classes**\n4 Key Land Cover Types")
    with col4:
        st.info("🌱 **Metrics**\nSSI, PRI, LDI & more")
