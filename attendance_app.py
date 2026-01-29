import os, time, datetime
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "1"

import cv2, numpy as np, streamlit as st
import pandas as pd
from ultralytics import YOLO
from deepface import DeepFace
from pathlib import Path
from io import BytesIO

ROOT = Path(__file__).resolve().parent
YOLO_WEIGHTS = str(ROOT / "yolov8s-face-lindevs.pt")

PAD        = 0.0
MIN_BOX    = 60

# Run detector every N frames (0 = every frame)
FRAME_SKIP = 2
skip_mod   = FRAME_SKIP + 1
frame_i    = -1
last_results = None

# ---- ArcFace k-NN params ----
K            = 5
SIM_THRESH   = 0.40
MARGIN       = 0.06
CLASS_MINSUM = 0.50

# ====== PAGE CONFIG ======
st.set_page_config(
    page_title="Intelligent Attendance Network",
    page_icon="📋",
    layout="wide"
)

# ====== CUSTOM CSS ======
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    .status-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    
    .toggle-container {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .in-badge {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(17, 153, 142, 0.4);
    }
    
    .out-badge {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(235, 51, 73, 0.4);
    }
    
    .idle-badge {
        background: linear-gradient(135deg, #4b6cb7 0%, #182848 100%);
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(75, 108, 183, 0.4);
    }
    
    .log-entry {
        background: rgba(255,255,255,0.05);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    
    .stats-card {
        background: linear-gradient(145deg, #232526 0%, #414345 100%);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .stats-number {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .stats-label {
        color: rgba(255,255,255,0.7);
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }
    
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }
    
    .stDownloadButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

# ====== HEADER ======
st.markdown("""
<div class="main-header">
    <h1>📋 Intelligent Attendance Network</h1>
    <p>Face Recognition-Powered Attendance Tracking System</p>
</div>
""", unsafe_allow_html=True)

# ====== LOAD GALLERY ======
G_PATH = "gallery_arcface.npz"
if not Path(G_PATH).exists():
    st.error(f"❌ {G_PATH} not found. Run build_gallery_arcface.py first.")
    st.stop()

G = np.load(G_PATH, allow_pickle=True)
G_VECS   = G["vecs"].astype(np.float32)
G_LABELS = G["labels"].tolist()
NAMES    = G["classes"].tolist()

@st.cache_resource
def load_yolo():
    return YOLO(YOLO_WEIGHTS)

@st.cache_resource
def warmup_arcface():
    DeepFace.build_model("ArcFace") 
    return True

DET = load_yolo()
warmup_arcface()

def embed_rgb_arcface(rgb):
    rep = DeepFace.represent(
        img_path=rgb,
        model_name="ArcFace",
        detector_backend="skip",
        enforce_detection=False
    )
    v = np.array(rep[0]["embedding"], dtype=np.float32)
    v /= (np.linalg.norm(v) + 1e-9)
    return v

def classify_knn(v_unit):
    sims = G_VECS @ v_unit
    idx = np.argpartition(-sims, K)[:K]
    idx = idx[np.argsort(-sims[idx])]
    top_sims   = sims[idx]
    top_labels = [G_LABELS[i] for i in idx]

    weights = np.clip(top_sims - (SIM_THRESH - 0.05), 0.0, 1.0)
    scores = {c: 0.0 for c in NAMES}
    for w, lbl in zip(weights, top_labels):
        scores[lbl] += float(w)

    order = sorted(scores.items(), key=lambda x: -x[1])
    (c1, s1) = order[0]
    (c2, s2) = order[1] if len(order) > 1 else (c1, 0.0)

    top1 = float(top_sims.max())
    if (top1 >= SIM_THRESH) and ((s1 - s2) >= MARGIN) and (s1 >= CLASS_MINSUM):
        return c1, top1
    return "Unknown", top1

def expand(x1,y1,x2,y2,w,h,pad=PAD):
    cx, cy = (x1+x2)/2, (y1+y2)/2
    bw, bh = (x2-x1)*(1+pad), (y2-y1)*(1+pad)
    nx1, ny1 = int(max(0, cx-bw/2)), int(max(0, cy-bh/2))
    nx2, ny2 = int(min(w-1, cx+bw/2)), int(min(h-1, cy+bh/2))
    return nx1, ny1, nx2, ny2

def center_square(img):
    h,w = img.shape[:2]
    s = min(h,w)
    y0 = (h - s)//2; x0 = (w - s)//2
    return img[y0:y0+s, x0:x0+s]

def open_cam():
    for be in [cv2.CAP_MSMF, cv2.CAP_ANY]:
        for idx in [0,1,2]:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened(): cap.release(); continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            cap.set(cv2.CAP_PROP_FPS,30); time.sleep(0.2)
            ok,_ = cap.read()
            if ok: return cap
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUY2'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            time.sleep(0.2); ok,_ = cap.read()
            if ok: return cap
            cap.release()
    return None

# ====== SESSION STATE INITIALIZATION ======
if "attendance_log" not in st.session_state:
    st.session_state.attendance_log = []
if "logged_in" not in st.session_state:
    st.session_state.logged_in = set()  # People who have logged IN
if "logged_out" not in st.session_state:
    st.session_state.logged_out = set()  # People who have logged OUT
if "mode" not in st.session_state:
    st.session_state.mode = None  # "IN", "OUT", or None
if "event_name" not in st.session_state:
    st.session_state.event_name = ""

# ====== UI LAYOUT ======
col_main, col_sidebar = st.columns([2, 1])

with col_sidebar:
    st.markdown("### ⚙️ Controls")
    
    # Event Input
    st.markdown("#### 📅 Event Details")
    event_name = st.text_input(
        "Event Name",
        value=st.session_state.event_name,
        placeholder="e.g., Team Meeting, Workshop",
        help="Enter the name of the event for attendance tracking"
    )
    st.session_state.event_name = event_name
    
    st.markdown("---")
    
    # Mode Toggles
    st.markdown("#### 🎯 Attendance Mode")
    
    col_in, col_out = st.columns(2)
    
    with col_in:
        in_mode = st.toggle("🟢 **CHECK IN**", key="in_toggle", value=(st.session_state.mode == "IN"))
        if in_mode:
            st.session_state.mode = "IN"
            if st.session_state.get("out_toggle", False):
                st.session_state.out_toggle = False
    
    with col_out:
        out_mode = st.toggle("🔴 **CHECK OUT**", key="out_toggle", value=(st.session_state.mode == "OUT"))
        if out_mode:
            st.session_state.mode = "OUT"
            if st.session_state.get("in_toggle", False):
                st.session_state.in_toggle = False
    
    # Handle both toggles off
    if not in_mode and not out_mode:
        st.session_state.mode = None
    
    # Display current mode
    if st.session_state.mode == "IN":
        st.markdown('<div class="in-badge">📥 CHECK IN MODE</div>', unsafe_allow_html=True)
    elif st.session_state.mode == "OUT":
        st.markdown('<div class="out-badge">📤 CHECK OUT MODE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="idle-badge">⏸️ IDLE</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Statistics
    st.markdown("#### 📊 Statistics")
    
    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.markdown(f"""
        <div class="stats-card">
            <div class="stats-number">{len(st.session_state.logged_in)}</div>
            <div class="stats-label">Checked In</div>
        </div>
        """, unsafe_allow_html=True)
    
    with stat_col2:
        st.markdown(f"""
        <div class="stats-card">
            <div class="stats-number">{len(st.session_state.logged_out)}</div>
            <div class="stats-label">Checked Out</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Clear logs button
    if st.button("🗑️ Clear All Logs", use_container_width=True):
        st.session_state.attendance_log = []
        st.session_state.logged_in = set()
        st.session_state.logged_out = set()
        st.rerun()

with col_main:
    # Camera Feed
    st.markdown("### 📹 Live Camera Feed")
    
    if st.session_state.mode is None:
        st.info("👆 Toggle **CHECK IN** or **CHECK OUT** mode to start the camera and begin attendance tracking.")
        frame_ph = st.empty()
    else:
        frame_ph = st.empty()
        
        # Open camera if mode is active
        if "cap" not in st.session_state:
            cap = open_cam()
            if not cap:
                st.error("❌ Camera open failed. Close other apps.")
                st.session_state.mode = None
            else:
                st.session_state.cap = cap

# ====== LIVE CAMERA LOOP ======
while st.session_state.mode is not None and "cap" in st.session_state:
    cap = st.session_state.cap
    ok, frame = cap.read()
    if not ok:
        st.warning("Failed to read frame.")
        break

    # Mirror (selfie)
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # Decide if we run YOLO this frame
    frame_i = (frame_i + 1) % skip_mod
    run_det = (frame_i == 0)

    if run_det:
        res = DET(
            frame,
            conf=0.20,
            iou=0.70,
            imgsz=960,
            max_det=50,
            verbose=False
        )[0]
        last_results = res.boxes if (res is not None and res.boxes is not None) else None

    # Draw & recognize
    if last_results is not None:
        xyxy = last_results.xyxy.cpu().numpy()
        confs = last_results.conf.cpu().numpy()
        
        for b in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[b].astype(int)
            x1, y1, x2, y2 = expand(x1, y1, x2, y2, w, h, PAD)

            bw, bh = x2 - x1, y2 - y1
            if bw < 40 or bh < 40:
                continue

            face_bgr = frame[y1:y2, x1:x2]
            if face_bgr.size == 0: 
                continue

            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            face_rgb = center_square(face_rgb)

            v = embed_rgb_arcface(face_rgb)
            name, top1 = classify_knn(v)

            # Log attendance if person is recognized and not already logged
            if name != "Unknown":
                current_mode = st.session_state.mode
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                if current_mode == "IN" and name not in st.session_state.logged_in:
                    st.session_state.logged_in.add(name)
                    st.session_state.attendance_log.append({
                        "Name": name,
                        "Status": "IN",
                        "Timestamp": timestamp,
                        "Event": st.session_state.event_name or "N/A",
                        "Confidence": f"{top1:.2f}"
                    })
                
                elif current_mode == "OUT" and name not in st.session_state.logged_out:
                    st.session_state.logged_out.add(name)
                    st.session_state.attendance_log.append({
                        "Name": name,
                        "Status": "OUT",
                        "Timestamp": timestamp,
                        "Event": st.session_state.event_name or "N/A",
                        "Confidence": f"{top1:.2f}"
                    })

            # Draw bounding box with mode-aware colors
            if name != "Unknown":
                if st.session_state.mode == "IN":
                    color = (0, 255, 0)  # Green for IN
                else:
                    color = (0, 165, 255)  # Orange for OUT
            else:
                color = (0, 0, 255)  # Red for Unknown
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Status indicator
            status_text = ""
            if name != "Unknown":
                if st.session_state.mode == "IN":
                    if name in st.session_state.logged_in:
                        status_text = " ✓ IN"
                else:
                    if name in st.session_state.logged_out:
                        status_text = " ✓ OUT"
            
            label = f"{name} {top1:.2f}{status_text}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 8, y1), (0, 0, 0), -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # Stream to UI
    _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    frame_ph.image(jpg.tobytes(), channels="BGR", output_format="JPEG", use_container_width=True)
    time.sleep(0.001)

# Release camera when not in use
if st.session_state.mode is None and "cap" in st.session_state:
    try: st.session_state.cap.release()
    except: pass
    st.session_state.pop("cap", None)

# ====== ATTENDANCE LOG SECTION ======
st.markdown("---")
st.markdown("### 📋 Attendance Log")

if st.session_state.attendance_log:
    # Create DataFrame
    df = pd.DataFrame(st.session_state.attendance_log)
    
    # Display statistics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📝 Total Entries", len(df))
    with col2:
        in_count = len(df[df["Status"] == "IN"])
        st.metric("📥 Check-Ins", in_count)
    with col3:
        out_count = len(df[df["Status"] == "OUT"])
        st.metric("📤 Check-Outs", out_count)
    with col4:
        unique_people = df["Name"].nunique()
        st.metric("👥 Unique People", unique_people)
    
    st.markdown("#### 📊 Log Preview")
    
    # Style the dataframe
    styled_df = df.style.apply(
        lambda x: ['background-color: rgba(17, 153, 142, 0.3)' if v == 'IN' 
                   else 'background-color: rgba(235, 51, 73, 0.3)' if v == 'OUT' 
                   else '' for v in x], 
        subset=['Status']
    )
    
    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        height=300
    )
    
    # Download section
    st.markdown("#### 💾 Download Attendance")
    
    col_dl1, col_dl2 = st.columns([1, 3])
    
    with col_dl1:
        # Generate CSV
        csv_buffer = BytesIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        # Generate filename with event name and date
        event_slug = st.session_state.event_name.replace(" ", "_").lower() if st.session_state.event_name else "attendance"
        date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{event_slug}_{date_str}.csv"
        
        st.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name=filename,
            mime="text/csv",
            use_container_width=True
        )
    
    with col_dl2:
        st.caption(f"📁 File will be saved as: **{filename}**")

else:
    st.info("🔍 No attendance records yet. Toggle a mode and face the camera to start logging.")

# ====== FOOTER ======
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255,255,255,0.5); padding: 1rem;">
    <p>🤖 Powered by YOLOv8 + ArcFace Face Recognition</p>
</div>
""", unsafe_allow_html=True)
