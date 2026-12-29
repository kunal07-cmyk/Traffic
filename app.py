"""
Traffic Violation Detection System
====================================
Detects: No-Helmet violations & 3-Seater (overcrowding) violations
Uses: YOLOv10 + Tesseract OCR for license plate recognition
UI: Streamlit video upload platform
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from PIL import Image
import base64

from detector import ViolationDetector
from plate_ocr import PlateOCR, is_tesseract_available

# ─── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TrafficGuard AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

:root {
    --primary: #FF3B30;
    --secondary: #FF9F0A;
    --accent: #30D158;
    --dark: #0A0A0F;
    --surface: #12121A;
    --surface2: #1C1C28;
    --border: #2A2A3A;
    --text: #E8E8F0;
    --muted: #6E6E8A;
}

* { font-family: 'Rajdhani', sans-serif; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }

.stApp { background: var(--dark); color: var(--text); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Header */
.app-header {
    background: linear-gradient(135deg, #0A0A0F 0%, #1a0a1f 50%, #0A0A0F 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        0deg, transparent, transparent 40px,
        rgba(255,59,48,0.03) 40px, rgba(255,59,48,0.03) 41px
    );
}
.app-title {
    font-size: 2.8rem; font-weight: 700; letter-spacing: 3px;
    background: linear-gradient(90deg, #FF3B30, #FF9F0A);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1;
}
.app-sub {
    color: var(--muted); font-size: 1rem; letter-spacing: 2px;
    text-transform: uppercase; margin-top: 6px;
}

/* Metric cards */
.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card.red { border-top: 3px solid var(--primary); }
.metric-card.amber { border-top: 3px solid var(--secondary); }
.metric-card.green { border-top: 3px solid var(--accent); }
.metric-number { font-size: 2.5rem; font-weight: 700; line-height: 1; }
.metric-label { color: var(--muted); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

/* Violation badge */
.violation-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.badge-helmet { background: rgba(255,59,48,0.2); color: #FF3B30; border: 1px solid rgba(255,59,48,0.4); }
.badge-seater { background: rgba(255,159,10,0.2); color: #FF9F0A; border: 1px solid rgba(255,159,10,0.4); }
.badge-both   { background: rgba(175,82,222,0.2); color: #BF5AF2; border: 1px solid rgba(175,82,222,0.4); }

/* Upload zone */
.upload-zone {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 48px;
    text-align: center;
    transition: border-color 0.3s;
}
.upload-zone:hover { border-color: var(--primary); }

/* Plate display */
.plate-box {
    background: #FFF8DC;
    border: 3px solid #333;
    border-radius: 8px;
    padding: 8px 20px;
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #111;
    letter-spacing: 4px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.5);
}

/* Table */
.stDataFrame { background: var(--surface2) !important; }

/* Progress bar override */
.stProgress > div > div { background: var(--primary) !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #FF3B30, #FF6B35) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    padding: 10px 28px !important;
    font-size: 1rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Status indicators */
.status-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 8px;
    animation: pulse 2s infinite;
}
.dot-red { background: var(--primary); }
.dot-green { background: var(--accent); }
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

/* Log entry */
.log-entry {
    background: var(--surface2);
    border-left: 3px solid var(--primary);
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin-bottom: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--muted);
}
</style>
""", unsafe_allow_html=True)

# ─── Initialize session state ────────────────────────────────────────────────────
if "violations" not in st.session_state:
    st.session_state.violations = []
if "processed_frames" not in st.session_state:
    st.session_state.processed_frames = 0
if "processing" not in st.session_state:
    st.session_state.processing = False
if "detector" not in st.session_state:
    st.session_state.detector = None
if "ocr" not in st.session_state:
    st.session_state.ocr = None

# ─── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models(model_path, confidence):
    detector = ViolationDetector(model_path=model_path, confidence=confidence)
    if not detector._model_loaded:
        raise RuntimeError(
            "YOLO could not load the selected model. Check that ultralytics is "
            "installed and the model file exists."
        )
    ocr = PlateOCR()
    return detector, ocr

# ─── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="app-title">🚦 TRAFFICGUARD AI</div>
    <div class="app-sub">YOLOv10 · Tesseract OCR · Real-time Violation Detection</div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 🤖 Model Settings")
    model_source = st.selectbox(
        "YOLOv10 Model",
        ["yolov10n.pt (Nano - Fast)", "yolov10s.pt (Small)", "yolov10m.pt (Medium)", "Custom Model"],
        help="Larger models are more accurate but slower"
    )
    model_map = {
        "yolov10n.pt (Nano - Fast)": "yolov10n.pt",
        "yolov10s.pt (Small)": "yolov10s.pt",
        "yolov10m.pt (Medium)": "yolov10m.pt",
    }

    custom_model_path = None
    if model_source == "Custom Model":
        custom_model_path = st.text_input("Model path (.pt file)", placeholder="/path/to/model.pt")

    confidence = st.slider("Detection Confidence", 0.1, 0.95, 0.45, 0.05)
    iou_threshold = st.slider("IoU Threshold (NMS)", 0.1, 0.9, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### 🎯 Violation Detection")

    detect_no_helmet = st.checkbox("🪖 No Helmet Violation", value=True)
    detect_3seater = st.checkbox("👥 3-Seater (Overcrowding) Violation", value=True)

    st.markdown("---")
    st.markdown("### 🔍 OCR Settings")
    ocr_enabled = st.toggle("Enable Plate OCR", value=True)
    ocr_lang = st.selectbox("OCR Language", ["eng", "ind", "hin"], index=0)
    plate_region_expand = st.slider("Plate ROI Expand (px)", 0, 50, 20)

    st.markdown("---")
    st.markdown("### 🎬 Processing")
    frame_skip = st.slider("Process every N frames", 1, 10, 2,
                           help="Higher = faster but may miss violations")
    output_fps = st.slider("Output Video FPS", 5, 30, 15)
    save_snapshots = st.checkbox("Save violation snapshots", value=True)

    st.markdown("---")
    st.markdown("### 📊 System Status")
    col1, col2 = st.columns(2)
    with col1:
        if is_tesseract_available():
            st.success("OCR available")
        else:
            st.warning("OCR unavailable")
    with col2:
        st.info("YOLO loads when analysis starts")

# ─── Main layout ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📹 Video Analysis", "📋 Violation Report", "📖 Documentation"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — VIDEO ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("### 📤 Upload Traffic Video")
        uploaded_file = st.file_uploader(
            "Drop your video file here",
            type=["mp4", "avi", "mov", "mkv", "m4v", "wmv"],
            help="Supported: MP4, AVI, MOV, MKV, M4V, WMV"
        )

        if uploaded_file:
            st.success(f"✅ **{uploaded_file.name}** — {uploaded_file.size / (1024*1024):.2f} MB")

            # Save uploaded file to temp path
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                tmp.write(uploaded_file.read())
                video_path = tmp.name

            cap_preview = cv2.VideoCapture(video_path)
            total_frames = int(cap_preview.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap_preview.get(cv2.CAP_PROP_FPS)
            width = int(cap_preview.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap_preview.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_preview.release()

            if total_frames <= 0 or width <= 0 or height <= 0:
                st.error("The uploaded file could not be read as a valid video.")
                st.stop()

            # Some video files do not report their FPS correctly.
            if fps <= 0:
                fps = float(output_fps)
            duration = total_frames / fps

            # Video info cards
            info_cols = st.columns(4)
            with info_cols[0]:
                st.metric("Duration", f"{duration:.1f}s")
            with info_cols[1]:
                st.metric("FPS", f"{fps:.0f}")
            with info_cols[2]:
                st.metric("Resolution", f"{width}×{height}")
            with info_cols[3]:
                st.metric("Frames", f"{total_frames:,}")

            # ✅ FIX: Read video as bytes so Streamlit can display it properly
            with open(video_path, "rb") as video_file:
                video_bytes = video_file.read()
            st.video(video_bytes)

            st.markdown("---")
            col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
            with col_btn1:
                analyze_btn = st.button("🔍 ANALYZE VIDEO", use_container_width=True)
            with col_btn2:
                clear_btn = st.button("🗑️ Clear Results", use_container_width=False)
            with col_btn3:
                if st.session_state.violations:
                    df_export = pd.DataFrame(st.session_state.violations)
                    csv = df_export.to_csv(index=False)
                    st.download_button("📥 Export CSV", csv, "violations.csv", "text/csv")

            if clear_btn:
                st.session_state.violations = []
                st.session_state.processed_frames = 0
                st.rerun()

            # ── Processing ──────────────────────────────────────────────────────
            if analyze_btn:
                st.session_state.violations = []

                # Load models
                with st.spinner("Loading YOLOv10 model..."):
                    model_path = custom_model_path if custom_model_path else model_map.get(model_source, "yolov10n.pt")
                    try:
                        detector, ocr = load_models(model_path, confidence)
                        detector.iou = iou_threshold
                        detector.detect_no_helmet = detect_no_helmet
                        detector.detect_3seater = detect_3seater
                    except Exception as e:
                        st.error(f"❌ Model load failed: {e}")
                        st.stop()

                st.success("✅ Models loaded successfully")

                # Setup output video
                output_temp = tempfile.NamedTemporaryFile(
                    delete=False, suffix="_violations.mp4"
                )
                out_path = output_temp.name
                output_temp.close()

                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    st.error("Could not reopen the uploaded video for processing.")
                    st.stop()

                out_w, out_h = width, height
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_writer = cv2.VideoWriter(
                    out_path, fourcc, output_fps, (out_w, out_h)
                )
                if not out_writer.isOpened():
                    cap.release()
                    st.error("Could not create the output video. Check the video codec.")
                    st.stop()

                # Progress UI
                progress_bar = st.progress(0)
                status_text = st.empty()
                live_frame = st.empty()
                stats_placeholder = st.empty()

                frame_idx = 0
                violation_count = 0
                snapshots_dir = tempfile.mkdtemp() if save_snapshots else None

                start_time = time.time()

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1
                    progress = frame_idx / total_frames
                    progress_bar.progress(min(progress, 1.0))

                    # Skip frames for speed
                    if frame_idx % frame_skip != 0:
                        out_writer.write(frame)
                        continue

                    elapsed = time.time() - start_time
                    fps_proc = frame_idx / elapsed if elapsed > 0 else 0
                    eta = (total_frames - frame_idx) / fps_proc if fps_proc > 0 else 0

                    status_text.markdown(
                        f"⚡ Processing frame **{frame_idx}/{total_frames}** "
                        f"| Speed: **{fps_proc:.1f} fps** "
                        f"| ETA: **{eta:.0f}s** "
                        f"| Violations found: **{violation_count}**"
                    )

                    # Detect violations
                    annotated, detections = detector.process_frame(frame.copy())

                    for det in detections:
                        # OCR on license plate region
                        plate_text = "UNDETECTED"
                        plate_img = None
                        if ocr_enabled and det.get("plate_roi") is not None:
                            plate_text, plate_img = ocr.extract_plate(
                                frame, det["plate_roi"],
                                expand=plate_region_expand,
                                lang=ocr_lang
                            )

                        violation_record = {
                            "Frame": frame_idx,
                            "Time (s)": round(frame_idx / fps, 2),
                            "Violation Type": det["violation"],
                            "Confidence": f"{det['confidence']:.2%}",
                            "License Plate": plate_text,
                            "Timestamp": datetime.now().strftime("%H:%M:%S"),
                            "BBox": str(det.get("bbox", "")),
                        }
                        st.session_state.violations.append(violation_record)
                        violation_count += 1

                        # Save snapshot
                        if save_snapshots and snapshots_dir:
                            snap_path = os.path.join(
                                snapshots_dir,
                                f"violation_{violation_count}_f{frame_idx}.jpg"
                            )
                            x1, y1, x2, y2 = det.get("bbox", (0, 0, 100, 100))
                            snap = frame[max(0, y1-20):y2+20, max(0, x1-20):x2+20]
                            if snap.size > 0:
                                cv2.imwrite(snap_path, snap)

                    # Show live preview (every 5th processed frame for performance)
                    if frame_idx % (frame_skip * 5) == 0:
                        preview_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        preview_pil = Image.fromarray(preview_rgb)
                        # Resize for display
                        dw = min(preview_pil.width, 700)
                        dh = int(preview_pil.height * dw / preview_pil.width)
                        preview_pil = preview_pil.resize((dw, dh), Image.LANCZOS)
                        live_frame.image(preview_pil, caption=f"Frame {frame_idx} — Live Detection", use_container_width=True)

                    out_writer.write(annotated)

                cap.release()
                out_writer.release()

                progress_bar.progress(1.0)
                status_text.markdown(f"✅ **Analysis complete!** {violation_count} violations detected.")

                # ✅ FIX: Read output video as bytes for download
                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    with open(out_path, "rb") as vf:
                        out_video_bytes = vf.read()
                    st.download_button(
                        "📥 Download Annotated Video",
                        out_video_bytes,
                        file_name=f"violations_{Path(uploaded_file.name).stem}.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )

    with col_right:
        st.markdown("### 📊 Live Statistics")

        total_v = len(st.session_state.violations)
        helmet_v = sum(1 for v in st.session_state.violations if "helmet" in v.get("Violation Type", "").lower())
        seater_v = sum(1 for v in st.session_state.violations if "seater" in v.get("Violation Type", "").lower() or "overcrowd" in v.get("Violation Type", "").lower())

        st.markdown(f"""
        <div class="metric-card red" style="margin-bottom:12px">
            <div class="metric-number" style="color:#FF3B30">{total_v}</div>
            <div class="metric-label">Total Violations</div>
        </div>
        <div class="metric-card amber" style="margin-bottom:12px">
            <div class="metric-number" style="color:#FF9F0A">{helmet_v}</div>
            <div class="metric-label">🪖 No-Helmet</div>
        </div>
        <div class="metric-card" style="border-top:3px solid #BF5AF2; margin-bottom:12px">
            <div class="metric-number" style="color:#BF5AF2">{seater_v}</div>
            <div class="metric-label">👥 3-Seater</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🪪 Recent Plates Detected")

        if st.session_state.violations:
            unique_plates = list(dict.fromkeys(
                v["License Plate"] for v in reversed(st.session_state.violations)
                if v["License Plate"] not in ("UNDETECTED", "", None)
            ))[:8]

            if unique_plates:
                for plate in unique_plates:
                    st.markdown(f'<div class="plate-box">{plate}</div>', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
            else:
                st.markdown("*No plates detected yet*")

            st.markdown("---")
            st.markdown("### 📝 Detection Log")
            for v in reversed(st.session_state.violations[-10:]):
                vtype = v["Violation Type"]
                badge_cls = "badge-helmet" if "helmet" in vtype.lower() else "badge-seater"
                st.markdown(f"""
                <div class="log-entry">
                    <span class="violation-badge {badge_cls}">{vtype}</span><br>
                    🕐 {v['Timestamp']} · Frame {v['Frame']}<br>
                    🚗 <strong>{v['License Plate']}</strong> · Conf: {v['Confidence']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Upload and analyze a video to see results here.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — VIOLATION REPORT
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📋 Full Violation Report")

    if st.session_state.violations:
        df = pd.DataFrame(st.session_state.violations)

        # Summary stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Violations", len(df))
        c2.metric("Unique Plates", df["License Plate"].nunique())
        c3.metric("No-Helmet Cases", len(df[df["Violation Type"].str.contains("helmet", case=False, na=False)]))
        c4.metric("3-Seater Cases", len(df[df["Violation Type"].str.contains("seater|overcrowd", case=False, na=False)]))

        st.markdown("---")

        # Filters
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            filter_type = st.multiselect("Filter by Violation Type", df["Violation Type"].unique().tolist())
        with col_f2:
            filter_plate = st.text_input("Search License Plate")

        filtered_df = df.copy()
        if filter_type:
            filtered_df = filtered_df[filtered_df["Violation Type"].isin(filter_type)]
        if filter_plate:
            filtered_df = filtered_df[filtered_df["License Plate"].str.contains(filter_plate, case=False, na=False)]

        st.dataframe(
            filtered_df.drop(columns=["BBox"], errors="ignore"),
            use_container_width=True,
            height=400,
        )

        # Export buttons
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            csv = filtered_df.to_csv(index=False)
            st.download_button("📥 Export CSV", csv, "traffic_violations.csv", "text/csv", use_container_width=True)
        with col_e2:
            json_str = filtered_df.to_json(orient="records", indent=2)
            st.download_button("📥 Export JSON", json_str, "traffic_violations.json", "application/json", use_container_width=True)

        # Chart
        if len(df) > 0:
            st.markdown("---")
            st.markdown("### 📈 Violations Over Time")
            time_df = df.copy()
            time_df["Minute"] = (time_df["Time (s)"] // 60).astype(int)
            chart_data = time_df.groupby(["Minute", "Violation Type"]).size().reset_index(name="Count")
            if not chart_data.empty:
                import plotly.express as px
                fig = px.bar(
                    chart_data, x="Minute", y="Count", color="Violation Type",
                    color_discrete_map={"No Helmet": "#FF3B30", "3-Seater": "#FF9F0A"},
                    template="plotly_dark",
                    labels={"Minute": "Time (minutes)", "Count": "Violations"},
                    title="Violations per Minute"
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_family="Rajdhani",
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No violations recorded yet. Analyze a video in the **Video Analysis** tab.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — DOCUMENTATION
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    ## 📖 System Documentation

    ### Architecture
    ```
    Video Input → Frame Extraction → YOLOv10 Detection → Violation Classification
                                                              ↓
                                    Violation Report ← Tesseract OCR ← License Plate ROI
    ```

    ### Detection Classes
    The system detects the following violation scenarios on two-wheelers (motorcycles/scooters):

    | Violation | Description | YOLO Classes Used |
    |-----------|-------------|-------------------|
    | **No Helmet** | Rider or pillion without helmet | `person`, `motorcycle`, custom `helmet` class |
    | **3-Seater** | More than 2 persons on a 2-wheeler | `person` count on `motorcycle` |

    ### YOLOv10 Integration
    - Uses [Ultralytics YOLOv10](https://github.com/THU-MIG/yolov10) via the `ultralytics` package
    - Pre-trained weights detect `person`, `motorcycle`, `car`, `truck`, `bus`
    - **For best accuracy**, fine-tune on a helmet/no-helmet dataset (e.g., [Helmet Detection Dataset](https://universe.roboflow.com/))

    ### License Plate OCR Pipeline
    ```
    Detected Vehicle BBox → Expanded ROI → Grayscale + Adaptive Threshold
                                                    ↓
                          OCR Result ← Tesseract PSM 7/8 ← Deskew + Denoise
    ```

    ### Installation
    ```bash
    pip install -r requirements.txt
    sudo apt install tesseract-ocr   # Ubuntu/Debian
    brew install tesseract           # macOS
    streamlit run app.py
    ```

    ### Training Custom Model
    For production accuracy, fine-tune YOLOv10 on your dataset:
    ```python
    from ultralytics import YOLOv10
    model = YOLOv10("yolov10n.pt")
    model.train(data="helmet_dataset.yaml", epochs=100, imgsz=640)
    ```

    ### Notes
    - Default model uses COCO classes; a custom-trained model is recommended for production
    - Tesseract accuracy improves with clearer, higher-resolution plate images
    - Set frame_skip=1 for maximum accuracy, higher for real-time processing
    """)