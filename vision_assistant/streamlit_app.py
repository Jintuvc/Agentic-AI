"""
Vision Assistant — Streamlit Frontend (no blinking)
====================================================
Run: streamlit run streamlit_app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import time
from PIL import Image

import streamlit as st
import streamlit.components.v1 as components

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vision Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load models & services (cached so they only load once) ────────────────────
@st.cache_resource
def load_services():
    from ultralytics import YOLO
    from core.shared_state import SharedState
    from memory.object_history import ObjectHistory
    from core.alert_manager import AlertManager
    from agent.claude_agent import GroqAgent
    from config import YOLO_MODEL_PATH
    from agent.tools import set_yolo_model

    model = YOLO(YOLO_MODEL_PATH)
    set_yolo_model(model)

    state   = SharedState()
    history = ObjectHistory()
    alerts  = AlertManager(state)
    agent   = GroqAgent(state, history)
    return model, state, history, alerts, agent


@st.cache_resource
def load_depth_estimator():
    from core.depth_estimator import DepthEstimator
    return DepthEstimator()


model, state, history, alert_mgr, agent = load_services()
depth_estimator = load_depth_estimator()

# ── Groq Vision: auto-discover classes from image ────────────────────────────
def auto_set_classes(pil_image):
    """Send image to Groq Vision → get object list → set YOLO classes."""
    import base64, io
    from groq import Groq
    from config import GROQ_API_KEY

    # Convert to base64
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
                {
                    "type": "text",
                    "text": (
                        "List every distinct object type visible in this image. "
                        "Reply with ONLY a comma-separated list of short object names, "
                        "nothing else. Example: person, car, bus, tree, traffic light"
                    ),
                },
            ],
        }],
        max_tokens=200,
    )

    raw = response.choices[0].message.content or ""
    classes = [c.strip().lower() for c in raw.split(",") if c.strip()]

    # Always include common household items so they're never missed
    _ALWAYS_DETECT = [
        "wardrobe", "cabinet", "closet",
        "clothes", "hanging clothes", "clothes hanger", "hanger",
        "light switch", "switch", "switchboard",
        "door", "window", "wall",
        "person", "bag", "shoes", "bottle", "phone", "mobile phone",
        "pillow", "curtain", "fan", "clock",
    ]
    merged = list(dict.fromkeys(classes + _ALWAYS_DETECT))  # preserve order, no duplicates

    if merged:
        model.set_classes(merged)

    return classes  # return only Groq-detected ones for display


# ── Colour palette ────────────────────────────────────────────────────────────
_PALETTE = [
    (34, 197, 94), (59, 130, 246), (239, 68, 68),
    (168, 85, 247), (234, 179, 8), (20, 184, 166),
]
def _colour(label): return _PALETTE[hash(label) % len(_PALETTE)]

# ── Detection function ────────────────────────────────────────────────────────
def run_detection(bgr_frame):
    from core.shared_state import Detection
    from config import DETECTION_CONFIDENCE, PROXIMITY_THRESHOLD, DANGEROUS_LABELS

    h, w   = bgr_frame.shape[:2]
    area   = max(h * w, 1)
    results = model(bgr_frame, conf=DETECTION_CONFIDENCE, verbose=False)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = r.names[int(box.cls)]
            conf  = float(box.conf)
            ratio = ((x2 - x1) * (y2 - y1)) / area
            detections.append(Detection(label, conf, (x1, y1, x2, y2), ratio))

            col = _colour(label)
            cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), col, 2)
            text = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(bgr_frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), col, -1)
            cv2.putText(bgr_frame, text, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    state.set_detections(bgr_frame, detections)
    history.record_all([d.label for d in detections])
    alerts = alert_mgr.check(detections)

    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    return rgb, detections, alerts


def speak_browser(text: str):
    """Inject JS to speak text via browser Web Speech API (no server dependency)."""
    safe = text.replace("'", "\\'").replace("\n", " ")
    components.html(
        f"""
        <script>
        (function(){{
            window.parent.speechSynthesis.cancel();
            var u = new window.parent.SpeechSynthesisUtterance('{safe}');
            u.rate = 1.05; u.pitch = 1.0;
            window.parent.speechSynthesis.speak(u);
        }})();
        </script>
        """,
        height=0,
    )


def listen_once() -> str:
    """Block until one voice phrase is recognized. Returns text or ''."""
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.8
    try:
        mic = sr.Microphone()
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=10)
        return recognizer.recognize_google(audio).strip()
    except Exception:
        return ""


def show_results(rgb, detections, alerts, depth_map=None):
    """Render detection image, depth map, table, and alerts in Streamlit."""
    from config import DANGEROUS_LABELS

    col1, col2 = st.columns([3, 2])

    with col1:
        st.image(rgb, caption="Detection Output", use_container_width=True)
        if depth_map is not None:
            depth_rgb = depth_estimator.colorize(depth_map)
            st.image(depth_rgb, caption="Depth Map (bright = close, dark = far)", use_container_width=True)

    with col2:
        if alerts:
            for a in alerts:
                st.error(a)
        else:
            st.success("No proximity alerts")

        if detections:
            st.markdown("**Detected Objects**")
            # Deduplicate: keep only the highest-confidence detection per label
            seen = {}
            for d in detections:
                if d.label not in seen or d.confidence > seen[d.label].confidence:
                    seen[d.label] = d
            unique_detections = sorted(seen.values(), key=lambda d: -d.confidence)

            rows = []
            for d in unique_detections:
                if depth_map is not None:
                    dv = depth_estimator.depth_at_bbox(depth_map, d.bbox)
                    prox_label = depth_estimator.proximity_label(dv)
                    prox_icon = {"Very Close": "🔴", "Close": "🟠", "Medium": "🟡", "Far": "🟢"}.get(prox_label, "🟢")
                    proximity = f"{prox_icon} {prox_label}"
                    distance = depth_estimator.estimate_meters(dv)
                else:
                    from config import PROXIMITY_THRESHOLD
                    proximity = "🔴 Very Close" if d.bbox_area_ratio > PROXIMITY_THRESHOLD else "🟢 Normal"
                    distance = "N/A"
                rows.append({
                    "Object": d.label,
                    "Confidence": f"{d.confidence:.0%}",
                    "Distance": distance,
                    "Proximity": proximity,
                    "Dangerous": "⚠️ Yes" if d.label.lower() in {x.lower() for x in DANGEROUS_LABELS} else "No",
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No objects detected.")


# ── Sidebar — AI Chat + Object Classes ───────────────────────────────────────
with st.sidebar:
    st.title("🤖 AI Assistant")
    st.caption("Ask anything about what the camera sees")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_query = st.chat_input("Ask: What is around me?")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.spinner("Thinking..."):
            reply = agent.run(user_query)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.markdown("### 🎤 Voice Mode")
    st.caption("Click the mic, speak your question, get a spoken answer.")

    if st.button("🎙️ Click to Speak", use_container_width=True, type="primary"):
        with st.spinner("Listening… speak now"):
            heard = listen_once()
        if heard:
            st.info(f"You said: *{heard}*")
            st.session_state.chat_history.append({"role": "user", "content": heard})
            with st.spinner("Thinking..."):
                reply = agent.run(heard)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            speak_browser(reply)
            st.rerun()
        else:
            st.warning("Could not hear anything. Try again.")


# ── Main area — 2 tabs ────────────────────────────────────────────────────────
st.title("🔍 Intelligent Vision Assistant")
st.caption("Real-time object detection · AI scene understanding · Memory & alerts")

tab1, tab2 = st.tabs(["📱  IP Webcam", "🖼️  Upload Photo"])

# ── Tab 1: IP Webcam ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("📱 Phone Camera (IP Webcam)")
    st.info(
        "**Setup:** Install **IP Webcam** app on your Android phone "
        "(or **DroidCam** / **iVCam**). Start the server in the app, "
        "then enter the URL shown on the phone screen below. "
        "Make sure phone and laptop are on the **same Wi-Fi**."
    )

    cam_url = st.text_input(
        "Phone camera URL",
        value=st.session_state.get("phone_cam_url", "http://192.168.1.x:8080"),
        placeholder="e.g. http://192.168.1.5:8080",
        key="phone_cam_url_input",
    )
    st.session_state["phone_cam_url"] = cam_url

    col_a, col_b, col_c = st.columns([2, 2, 2])
    with col_a:
        capture_btn = st.button("📸 Capture Once", use_container_width=True, type="primary")
        auto = st.checkbox("👁️ Live (motion-triggered)", key="phone_auto")
    with col_b:
        rotation = st.selectbox(
            "Rotate image",
            ["0° (no rotation)", "90° clockwise", "180°", "90° counter-clockwise"],
            index=0,
            key="phone_rotation",
        )
    with col_c:
        motion_sens = st.select_slider(
            "Motion sensitivity",
            options=["Low", "Medium", "High"],
            value="Medium",
            key="phone_motion_sens",
        )
        if st.button("🔄 Re-scan scene", key="phone_rescan"):
            st.session_state["phone_classes_set"] = False
            st.rerun()

    _ROT_MAP = {
        "0° (no rotation)":        None,
        "90° clockwise":           cv2.ROTATE_90_CLOCKWISE,
        "180°":                    cv2.ROTATE_180,
        "90° counter-clockwise":   cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    _SENS_MAP = {"Low": 0.08, "Medium": 0.03, "High": 0.01}

    def _fetch_frame(url):
        snap = url.rstrip("/") + "/shot.jpg"
        try:
            import requests
            r = requests.get(snap, timeout=3)
            if r.status_code == 200:
                arr = np.frombuffer(r.content, np.uint8)
                f = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if f is not None:
                    return f
        except Exception:
            pass
        try:
            cap = cv2.VideoCapture(url.rstrip("/") + "/video")
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, f = cap.read()
            cap.release()
            return f if ret else None
        except Exception:
            return None

    def _has_motion(prev, curr, threshold_pct):
        g1 = cv2.cvtColor(cv2.resize(prev, (320, 240)), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(curr, (320, 240)), cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(g1, g2)
        changed = np.sum(diff > 25)
        return (changed / diff.size) > threshold_pct

    if capture_btn or auto:
        if not cam_url or "192.168.1.x" in cam_url:
            st.warning("Enter the actual IP address shown in the IP Webcam app.")
        else:
            frame = _fetch_frame(cam_url)

            if frame is not None:
                rot_code = _ROT_MAP[rotation]
                if rot_code is not None:
                    frame = cv2.rotate(frame, rot_code)

                prev_frame = st.session_state.get("phone_prev_frame")
                motion = (
                    capture_btn
                    or prev_frame is None
                    or _has_motion(prev_frame, frame, _SENS_MAP[motion_sens])
                )

                if motion:
                    if capture_btn or not st.session_state.get("phone_classes_set", False):
                        pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        with st.spinner("AI scanning scene…"):
                            auto_set_classes(pil_frame)
                        st.session_state["phone_classes_set"] = True

                    rgb, dets, alerts = run_detection(frame)
                    with st.spinner("Estimating depth..."):
                        depth_map = depth_estimator.estimate(rgb)
                    state.set_depth_map(depth_map)
                    st.session_state["phone_prev_frame"]   = frame
                    st.session_state["phone_last_rgb"]     = rgb
                    st.session_state["phone_last_dets"]    = dets
                    st.session_state["phone_last_alerts"]  = alerts
                    st.session_state["phone_last_depth"]   = depth_map
                else:
                    # No motion — display stable, poll slowly to resume when motion returns
                    if "phone_last_rgb" in st.session_state:
                        show_results(
                            st.session_state["phone_last_rgb"],
                            st.session_state["phone_last_dets"],
                            st.session_state["phone_last_alerts"],
                            st.session_state.get("phone_last_depth"),
                        )
                    if auto:
                        time.sleep(3)
                        st.rerun()
                    # Exit here — don't fall through to fast rerun below
                    st.stop()

                if "phone_last_rgb" in st.session_state:
                    show_results(
                        st.session_state["phone_last_rgb"],
                        st.session_state["phone_last_dets"],
                        st.session_state["phone_last_alerts"],
                        st.session_state.get("phone_last_depth"),
                    )

                if auto:
                    time.sleep(0.4)
                    st.rerun()
            else:
                st.error(
                    f"Could not connect to phone camera at **{cam_url}**. "
                    "Check the URL, make sure the app is running, and both devices are on the same Wi-Fi."
                )

# ── Tab 2: Upload Photo ───────────────────────────────────────────────────────
with tab2:
    st.subheader("🖼️ Upload a Photo")

    uploaded = st.file_uploader(
        "Drag & drop or click to upload",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="photo_upload",
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        rgb_array = np.array(img)
        bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        with st.spinner("Asking AI what's in this image..."):
            classes = auto_set_classes(img)
        with st.spinner("Running detection..."):
            rgb, dets, alerts = run_detection(bgr)
        with st.spinner("Estimating depth..."):
            depth_map = depth_estimator.estimate(rgb_array)
        state.set_depth_map(depth_map)
        st.session_state["photo_rgb"]     = rgb
        st.session_state["photo_dets"]    = dets
        st.session_state["photo_alerts"]  = alerts
        st.session_state["photo_classes"] = classes
        st.session_state["photo_depth"]   = depth_map

    if "photo_rgb" in st.session_state:
        classes = st.session_state["photo_classes"]
        if classes:
            st.caption(f"AI detected object types: `{', '.join(classes)}`")
        show_results(
            st.session_state["photo_rgb"],
            st.session_state["photo_dets"],
            st.session_state["photo_alerts"],
            st.session_state.get("photo_depth"),
        )
