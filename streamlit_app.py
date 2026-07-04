"""
streamlit_app.py
-----------------
Feature 14 -- Streamlit Interactive Web Dashboard

Beautiful web interface for the ANPR pipeline -- no frontend knowledge needed.

Features:
  - 📹 Video upload + pipeline run karo (with live progress)
  - 📊 Real-time traffic statistics + charts
  - 🔍 Plate number search
  - 📥 CSV + annotated video download
  - 🎛️ Detection parameters slider se tune karo
  - 📱 Mobile-responsive

Run:
  pip install streamlit plotly
  streamlit run streamlit_app.py

Then open:
  http://localhost:8501
"""

import os
import sys
import time
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ANPR Traffic Management",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths (match main pipeline defaults)
# ---------------------------------------------------------------------------
CSV_PATH = os.environ.get("CSV_PATH", "traffic_log.csv")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output")
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Custom CSS -- professional dark theme overlay
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .metric-card {
    background: linear-gradient(135deg, #1e3a5f, #0d2137);
    border: 1px solid #00b4d8;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: white;
  }
  .metric-value { font-size: 2.5em; font-weight: bold; color: #00b4d8; }
  .metric-label { font-size: 0.9em; color: #aaa; margin-top: 4px; }
  .alert-box {
    background: #d32f2f22;
    border: 1px solid #d32f2f;
    border-radius: 8px;
    padding: 12px;
    color: #ff6b6b;
  }
  .success-box {
    background: #1b5e2022;
    border: 1px solid #4caf50;
    border-radius: 8px;
    padding: 12px;
    color: #81c784;
  }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper: load CSV safely
# ---------------------------------------------------------------------------
@st.cache_data(ttl=5)   # refresh every 5 seconds
def load_traffic_data(csv_path: str) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        return pd.DataFrame(columns=[
            "LogID", "Date", "Time", "TrackID", "VehicleType",
            "PlateNumber", "OCRConfidence", "PlateCropPath"
        ])
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame()


def run_pipeline(video_path: str, conf: float, detect_every: int,
                  imgsz: int, save_video: bool) -> bool:
    """
    ANPR pipeline chalao.
    Returns True on success.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from config import ANPRConfig
        from pipeline import ANPRPipeline

        config = ANPRConfig(
            video_path=video_path,
            csv_output_path=CSV_PATH,
            display_live=False,
            save_output_video=save_video,
            output_video_path=os.path.join(OUTPUT_DIR, "annotated_output.mp4"),
            vehicle_conf_threshold=conf,
            detection_frame_interval=detect_every,
            detection_input_size=imgsz,
            save_plate_crops=True,
            plate_crop_dir=os.path.join(OUTPUT_DIR, "plate_crops"),
        )
        pipeline = ANPRPipeline(config)
        pipeline.run()
        return True
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/car.png", width=64)
    st.title("ANPR Pipeline")
    st.caption("Automatic Number Plate Recognition")
    st.divider()

    st.subheader("⚙️ Detection Settings")
    conf_threshold = st.slider(
        "Confidence Threshold", 0.10, 0.99, 0.45, 0.05,
        help="Higher = fewer but more accurate detections"
    )
    frame_skip = st.slider(
        "Frame Skip Interval", 1, 10, 2, 1,
        help="Run YOLO every Nth frame. Higher = faster, less accurate"
    )
    imgsz = st.select_slider(
        "YOLO Input Size", options=[160, 320, 480, 640], value=480,
        help="Smaller = faster on CPU. Larger = better accuracy"
    )
    save_video = st.checkbox("💾 Save annotated video", value=False)

    st.divider()
    st.subheader("📁 Upload Video")
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        help="Traffic video to process"
    )

    run_btn = st.button("🚀 Run ANPR Pipeline", type="primary",
                         use_container_width=True,
                         disabled=uploaded_file is None)

    st.divider()
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()

    st.caption(f"Data source: `{CSV_PATH}`")


# ---------------------------------------------------------------------------
# Main area -- tabs
# ---------------------------------------------------------------------------
st.title("🚗 ANPR Traffic Management Dashboard")

tab_overview, tab_run, tab_search, tab_data, tab_about = st.tabs([
    "📊 Overview", "▶️ Run Pipeline", "🔍 Search Plate", "📋 Data Table", "ℹ️ About"
])

# ══════════════════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab_overview:
    df = load_traffic_data(CSV_PATH)

    if df.empty:
        st.info("📭 No data yet. Upload a video and run the pipeline from the sidebar.")
    else:
        today = datetime.now().strftime("%Y-%m-%d")
        today_df = df[df["Date"] == today] if "Date" in df.columns else df

        # ── KPI cards ──────────────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        kpis = [
            (col1, "🚗 Total Unique", len(df), "vehicles"),
            (col2, "📅 Today",        len(today_df), "vehicles"),
            (col3, "🎯 Avg Confidence",
             f"{df['OCRConfidence'].mean():.1%}" if "OCRConfidence" in df.columns else "N/A", ""),
            (col4, "🏆 Most Common",
             df["VehicleType"].mode()[0] if "VehicleType" in df.columns and len(df) > 0 else "N/A", "type"),
        ]
        for col, label, value, unit in kpis:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-value">{value}</div>
                  <div class="metric-label">{label}<br><small>{unit}</small></div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts ────────────────────────────────────────────────────
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("🚗 Vehicles by Type")
            if "VehicleType" in df.columns:
                type_counts = df["VehicleType"].value_counts().reset_index()
                type_counts.columns = ["VehicleType", "Count"]
                fig_pie = px.pie(
                    type_counts, values="Count", names="VehicleType",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    hole=0.4,
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="white", margin=dict(t=20, b=20)
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            st.subheader("📈 OCR Confidence Distribution")
            if "OCRConfidence" in df.columns:
                fig_hist = px.histogram(
                    df, x="OCRConfidence", nbins=20,
                    color_discrete_sequence=["#00b4d8"],
                    labels={"OCRConfidence": "Confidence Score"},
                )
                fig_hist.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="white", margin=dict(t=20, b=20)
                )
                st.plotly_chart(fig_hist, use_container_width=True)

        # ── Hourly traffic bar chart ───────────────────────────────────
        if "Date" in df.columns and "Time" in df.columns:
            st.subheader("⏰ Hourly Traffic")
            df["DateTime"] = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce")
            df["Hour"] = df["DateTime"].dt.hour
            hourly = df.groupby("Hour").size().reset_index(name="Count")
            fig_bar = px.bar(
                hourly, x="Hour", y="Count",
                color_discrete_sequence=["#0077b6"],
                labels={"Hour": "Hour of Day", "Count": "Vehicle Count"},
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="white", margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # ── Latest 5 entries ──────────────────────────────────────────
        st.subheader("🕒 Latest Detections")
        show_cols = ["Date", "Time", "VehicleType", "PlateNumber", "OCRConfidence"]
        available = [c for c in show_cols if c in df.columns]
        if "LogID" in df.columns:
            recent_df = df.sort_values("LogID", ascending=False).head(5)[available]
        else:
            recent_df = df.tail(5)[available]
        
        st.dataframe(recent_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: RUN PIPELINE
# ══════════════════════════════════════════════════════════════════════════
with tab_run:
    st.subheader("▶️ Run ANPR Pipeline")

    if uploaded_file is None:
        st.info("👈 Upload a video from the sidebar to get started.")
    else:
        st.success(f"✅ Video ready: **{uploaded_file.name}** ({uploaded_file.size / 1024 / 1024:.1f} MB)")

        col_l, col_r = st.columns(2)
        col_l.metric("Confidence", f"{conf_threshold:.0%}")
        col_l.metric("Frame Skip", f"Every {frame_skip}nd frame")
        col_r.metric("YOLO Size", f"{imgsz}×{imgsz}")
        col_r.metric("Save Video", "Yes" if save_video else "No")

    if run_btn and uploaded_file is not None:
        # Save upload
        video_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(video_path, "wb") as f:
            f.write(uploaded_file.read())

        st.info("🔄 Running ANPR pipeline... This may take a few minutes.")
        progress = st.progress(0, text="Loading models...")

        with st.spinner("Processing video..."):
            for pct, msg in [(10, "Loading YOLOv8n..."), (25, "Loading EasyOCR..."),
                              (40, "Processing frames..."), (80, "Finalizing CSV...")]:
                progress.progress(pct, text=msg)
                time.sleep(0.3)

            success = run_pipeline(
                video_path=video_path,
                conf=conf_threshold,
                detect_every=frame_skip,
                imgsz=imgsz,
                save_video=save_video,
            )
            progress.progress(100, text="Done!")

        if success:
            st.cache_data.clear()
            df_new = load_traffic_data(CSV_PATH)
            st.markdown(f"""
            <div class="success-box">
              ✅ Pipeline completed successfully!<br>
              🚗 Unique vehicles logged: <strong>{len(df_new)}</strong>
            </div>""", unsafe_allow_html=True)

            # Download buttons
            st.divider()
            dl_col1, dl_col2 = st.columns(2)
            if os.path.isfile(CSV_PATH):
                with open(CSV_PATH, "rb") as f:
                    dl_col1.download_button(
                        "📥 Download CSV", f, file_name="traffic_log.csv", mime="text/csv"
                    )
            annotated_path = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
            if save_video and os.path.isfile(annotated_path):
                with open(annotated_path, "rb") as f:
                    dl_col2.download_button(
                        "🎬 Download Annotated Video", f,
                        file_name="annotated_output.mp4", mime="video/mp4"
                    )


# ══════════════════════════════════════════════════════════════════════════
# TAB 3: PLATE SEARCH
# ══════════════════════════════════════════════════════════════════════════
with tab_search:
    st.subheader("🔍 Search License Plate")

    search_query = st.text_input(
        "Enter plate number", placeholder="e.g. ABC1234",
        max_chars=15, help="Searches in traffic_log.csv"
    ).upper().strip()

    if search_query:
        df_search = load_traffic_data(CSV_PATH)
        if df_search.empty:
            st.warning("No traffic data available.")
        else:
            matches = df_search[df_search["PlateNumber"] == search_query]
            if matches.empty:
                st.markdown(f"""
                <div class="alert-box">
                  ❌ Plate <strong>{search_query}</strong> not found in traffic log.
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="success-box">
                  ✅ Found <strong>{len(matches)}</strong> sighting(s) of plate <strong>{search_query}</strong>
                </div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Total Sightings", len(matches))
                m2.metric("Vehicle Type",
                          matches["VehicleType"].mode()[0] if "VehicleType" in matches else "N/A")
                m3.metric("Avg Confidence",
                          f"{matches['OCRConfidence'].mean():.1%}" if "OCRConfidence" in matches else "N/A")

                st.dataframe(matches, use_container_width=True, hide_index=True)

                # Show saved plate crop if available
                if "PlateCropPath" in matches.columns:
                    crop_paths = matches["PlateCropPath"].dropna()
                    valid_crops = [p for p in crop_paths if p and os.path.isfile(str(p))]
                    if valid_crops:
                        st.subheader("📸 Plate Crop Images")
                        cols = st.columns(min(len(valid_crops), 4))
                        for i, crop_path in enumerate(valid_crops[:8]):
                            with cols[i % 4]:
                                st.image(str(crop_path), caption=f"Sighting {i+1}", use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 4: DATA TABLE
# ══════════════════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("📋 Complete Traffic Log")
    df_full = load_traffic_data(CSV_PATH)

    if df_full.empty:
        st.info("No data yet.")
    else:
        # Filters
        f_col1, f_col2, f_col3 = st.columns(3)
        type_filter = f_col1.multiselect(
            "Filter by Vehicle Type",
            options=df_full["VehicleType"].unique().tolist() if "VehicleType" in df_full.columns else [],
            default=[],
        )
        min_conf = f_col2.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05)
        plate_filter = f_col3.text_input("Filter by plate", "").upper()

        filtered = df_full.copy()
        if type_filter:
            filtered = filtered[filtered["VehicleType"].isin(type_filter)]
        if "OCRConfidence" in filtered.columns:
            filtered = filtered[filtered["OCRConfidence"] >= min_conf]
        if plate_filter and "PlateNumber" in filtered.columns:
            filtered = filtered[filtered["PlateNumber"].str.contains(plate_filter, na=False)]

        st.caption(f"Showing {len(filtered)} of {len(df_full)} records")
        st.dataframe(filtered, width='stretch', hide_index=True)

        # Download filtered data
        csv_bytes = filtered.to_csv(index=False).encode()
        st.download_button(
            "📥 Download Filtered CSV",
            csv_bytes, file_name="anpr_filtered_export.csv", mime="text/csv"
        )


# ══════════════════════════════════════════════════════════════════════════
# TAB 5: ABOUT
# ══════════════════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("ℹ️ About ANPR Pipeline")
    st.markdown("""
    ### 🚗 Automatic Number Plate Recognition Pipeline

    A production-grade, CPU-only ANPR system built with:

    | Component | Technology |
    |---|---|
    | Vehicle Detection | YOLOv8n (Ultralytics) |
    | Object Tracking | Custom IoU Tracker |
    | Plate Localization | OpenCV (Sobel + Contours) |
    | Text Recognition | EasyOCR |
    | Data Logging | Pandas / SQLite |
    | Web Dashboard | **Streamlit** (this!) |
    | REST API | FastAPI |

    ### 🔄 5-Stage Pipeline
    ```
    📹 Video Input
        ↓
    🚗 YOLOv8n Detection (Car/Bus/Truck/Motorcycle)
        ↓
    🎯 IoU Tracker (stable vehicle IDs)
        ↓
    🔎 Plate Localization (OpenCV Sobel + Contours)
        ↓
    🔤 EasyOCR Text Recognition
        ↓
    💾 CSV / SQLite Logging (1 row per unique vehicle)
    ```

    ### ⚡ Hardware Target
    - CPU: Intel i7-1355U (no GPU needed)
    - RAM: 8 GB
    - Target FPS: 15-30

    ### 📁 GitHub
    [github.com/Muhammad1656/ANPR-Vision-Pipeline](https://github.com)
    """)
