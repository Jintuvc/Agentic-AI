"""
Vision Assistant — Web Frontend
================================
Run: python app.py
Then open http://localhost:7860 in your browser.
"""

import cv2
import numpy as np
import tempfile
import os
import time
import gradio as gr
from collections import defaultdict

from core.shared_state import SharedState, Detection
from memory.object_history import ObjectHistory
from core.alert_manager import AlertManager
from agent.claude_agent import OllamaAgent
from config import YOLO_MODEL_PATH, DETECTION_CONFIDENCE, DANGEROUS_LABELS, PROXIMITY_THRESHOLD

# ── Initialise shared services ────────────────────────────────────────────────
print("Loading YOLO model...")
from ultralytics import YOLO
_model = YOLO(YOLO_MODEL_PATH)
print("Model ready.\n")

state    = SharedState()
history  = ObjectHistory()
alerts   = AlertManager(state)
agent    = OllamaAgent(state, history)

# ── Colour palette ────────────────────────────────────────────────────────────
_PALETTE = [
    (34, 197, 94), (59, 130, 246), (239, 68, 68),
    (168, 85, 247), (234, 179, 8), (20, 184, 166),
]
def _colour(label: str):
    return _PALETTE[hash(label) % len(_PALETTE)]

# ── Core detection logic (shared by all 3 modes) ──────────────────────────────
def detect(frame_bgr: np.ndarray):
    """Run YOLO on a BGR frame. Returns (annotated_rgb, detections, alert_msgs)."""
    h, w = frame_bgr.shape[:2]
    frame_area = max(h * w, 1)

    results = _model(frame_bgr, conf=DETECTION_CONFIDENCE, verbose=False)
    detections: list[Detection] = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = r.names[int(box.cls)]
            conf  = float(box.conf)
            ratio = ((x2 - x1) * (y2 - y1)) / frame_area
            detections.append(Detection(label, conf, (x1, y1, x2, y2), ratio))

            # Draw box
            col = _colour(label)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), col, 2)
            text = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame_bgr, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(frame_bgr, text, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Update shared state + history
    state.set_detections(frame_bgr, detections)
    history.record_all([d.label for d in detections])
    alert_msgs = alerts.check(detections)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb, detections, alert_msgs


def _det_table(detections: list[Detection]) -> list[list]:
    """Convert detections to a table-friendly list."""
    rows = []
    for d in detections:
        closeness = "Very Close" if d.bbox_area_ratio > PROXIMITY_THRESHOLD else "Normal"
        danger    = "⚠️ Yes" if d.label.lower() in {x.lower() for x in DANGEROUS_LABELS} else "No"
        rows.append([d.label, f"{d.confidence:.0%}", closeness, danger])
    return rows or [["—", "—", "—", "—"]]


def _ask(query: str, chat_history: list) -> tuple[list, str]:
    """Send query to Ollama agent, append to chat history."""
    if not query.strip():
        return chat_history, ""
    response = agent.run(query.strip())
    chat_history = chat_history + [[query, response]]
    return chat_history, ""


# ── Mode 1: Server-side webcam capture (no browser flickering) ────────────────
_cap = None  # persistent camera handle

def _get_camera():
    global _cap
    if _cap is None or not _cap.isOpened():
        _cap = cv2.VideoCapture(0)
    return _cap

def capture_and_detect():
    """Capture one frame from the server-side camera and run detection."""
    cap = _get_camera()
    ret, frame = cap.read()
    if not ret:
        return None, [["Camera not accessible", "", "", ""]], "Could not open camera."
    rgb, dets, alert_msgs = detect(frame)
    alert_text = "\n".join(alert_msgs) if alert_msgs else ""
    return rgb, _det_table(dets), alert_text


# ── Mode 2: Photo upload ──────────────────────────────────────────────────────
def analyse_photo(image):
    if image is None:
        return None, [], ""
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    rgb, dets, alert_msgs = detect(bgr)
    alert_text = "\n".join(alert_msgs) if alert_msgs else "No alerts."
    return rgb, _det_table(dets), alert_text


# ── Mode 3: Video upload ──────────────────────────────────────────────────────
def process_video(video_path, progress=gr.Progress()):
    if video_path is None:
        return None, []

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = tempfile.mktemp(suffix=".mp4")
    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    all_labels: dict[str, int] = defaultdict(int)
    frame_idx = 0
    skip = 3  # process every 3rd frame for speed

    last_dets: list[Detection] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip == 0:
            _, dets, _ = detect(frame.copy())
            last_dets = dets
            for d in dets:
                all_labels[d.label] += 1
        else:
            # Reuse last detections for drawing
            for d in last_dets:
                x1, y1, x2, y2 = d.bbox
                col = _colour(d.label)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, d.label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

        writer.write(frame)
        frame_idx += 1
        if total_frames > 0:
            progress(frame_idx / total_frames, desc=f"Processing frame {frame_idx}/{total_frames}")

    cap.release()
    writer.release()

    summary = [[lbl, count] for lbl, count in sorted(all_labels.items(), key=lambda x: -x[1])]
    return out_path, summary or [["No objects detected", ""]]


# ── Gradio UI ─────────────────────────────────────────────────────────────────
CSS = """
.gradio-container { max-width: 1200px !important; margin: auto; }
.alert-box textarea { color: #ef4444 !important; font-weight: 600; }
#title { text-align: center; margin-bottom: 8px; }
#subtitle { text-align: center; color: #6b7280; margin-bottom: 24px; }
.tab-nav button { font-size: 15px !important; padding: 10px 20px !important; }
"""

DET_HEADERS = ["Object", "Confidence", "Proximity", "Dangerous?"]

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="sky", neutral_hue="slate"),
    css=CSS,
    title="Vision Assistant",
) as demo:

    # ── Header ────────────────────────────────────────────────────────────────
    gr.Markdown("# 🔍 Intelligent Vision Assistant", elem_id="title")
    gr.Markdown(
        "Real-time object detection · AI scene understanding · Memory & alerts",
        elem_id="subtitle",
    )

    with gr.Tabs():

        # ── Tab 1: Webcam ─────────────────────────────────────────────────────
        with gr.TabItem("📷  Live Webcam"):
            gr.Markdown("Uses your **PC camera** directly — no browser permission needed.")
            with gr.Row():
                with gr.Column(scale=1):
                    webcam_capture_btn = gr.Button("📸  Capture & Detect", variant="primary", size="lg")
                    auto_cb = gr.Checkbox(label="🔄 Auto-refresh every 2 seconds", value=False)
                with gr.Column(scale=3):
                    webcam_out = gr.Image(label="Detection Output", height=400)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Detected Objects")
                    webcam_table = gr.Dataframe(
                        headers=DET_HEADERS,
                        datatype=["str", "str", "str", "str"],
                        interactive=False,
                        wrap=True,
                    )
                with gr.Column():
                    webcam_alert = gr.Textbox(
                        label="⚠️ Alerts",
                        lines=3,
                        interactive=False,
                        elem_classes=["alert-box"],
                    )

            gr.Markdown("### Ask the AI about what it sees")
            with gr.Row():
                webcam_chat = gr.Chatbot(height=220, label="Conversation")
            with gr.Row():
                webcam_q   = gr.Textbox(placeholder='e.g. "What is around me?" or "Is anything dangerous?"',
                                         scale=5, show_label=False)
                webcam_btn = gr.Button("Ask", variant="primary", scale=1)

            # Auto-refresh timer (Gradio 4.x)
            webcam_timer = gr.Timer(value=2.0, active=False)

            # Events
            webcam_capture_btn.click(
                fn=capture_and_detect,
                outputs=[webcam_out, webcam_table, webcam_alert],
            )
            auto_cb.change(
                fn=lambda checked: gr.Timer(active=checked),
                inputs=[auto_cb],
                outputs=[webcam_timer],
            )
            webcam_timer.tick(
                fn=capture_and_detect,
                outputs=[webcam_out, webcam_table, webcam_alert],
            )
            webcam_btn.click(
                fn=_ask,
                inputs=[webcam_q, webcam_chat],
                outputs=[webcam_chat, webcam_q],
            )
            webcam_q.submit(
                fn=_ask,
                inputs=[webcam_q, webcam_chat],
                outputs=[webcam_chat, webcam_q],
            )

        # ── Tab 2: Photo ──────────────────────────────────────────────────────
        with gr.TabItem("🖼️  Upload Photo"):
            with gr.Row():
                with gr.Column():
                    photo_in  = gr.Image(sources=["upload", "clipboard"],
                                          label="Upload or paste a photo", height=360)
                    photo_btn = gr.Button("Analyse Photo", variant="primary", size="lg")

                with gr.Column():
                    photo_out   = gr.Image(label="Detection Result", height=360)
                    photo_alert = gr.Textbox(label="⚠️ Alerts", lines=2,
                                              interactive=False, elem_classes=["alert-box"])

            gr.Markdown("### Detected Objects")
            photo_table = gr.Dataframe(
                headers=DET_HEADERS,
                datatype=["str", "str", "str", "str"],
                interactive=False,
            )

            gr.Markdown("### Ask the AI about this photo")
            with gr.Row():
                photo_chat = gr.Chatbot(height=200, label="Conversation")
            with gr.Row():
                photo_q   = gr.Textbox(placeholder='e.g. "Summarise the scene" or "What objects are close?"',
                                        scale=5, show_label=False)
                photo_qbtn = gr.Button("Ask", variant="primary", scale=1)

            # Events
            photo_btn.click(
                fn=analyse_photo,
                inputs=[photo_in],
                outputs=[photo_out, photo_table, photo_alert],
            )
            photo_in.upload(          # auto-analyse on upload
                fn=analyse_photo,
                inputs=[photo_in],
                outputs=[photo_out, photo_table, photo_alert],
            )
            photo_qbtn.click(
                fn=_ask,
                inputs=[photo_q, photo_chat],
                outputs=[photo_chat, photo_q],
            )
            photo_q.submit(
                fn=_ask,
                inputs=[photo_q, photo_chat],
                outputs=[photo_chat, photo_q],
            )

        # ── Tab 3: Video ──────────────────────────────────────────────────────
        with gr.TabItem("🎥  Upload Video"):
            with gr.Row():
                with gr.Column():
                    video_in  = gr.Video(sources=["upload"], label="Upload Video")
                    video_btn = gr.Button("Process Video", variant="primary", size="lg")

                with gr.Column():
                    video_out = gr.Video(label="Processed Video (with detections)")

            gr.Markdown("### Objects Found in Video")
            video_table = gr.Dataframe(
                headers=["Object", "Total Detections"],
                datatype=["str", "number"],
                interactive=False,
            )

            gr.Markdown("### Ask the AI about the video")
            with gr.Row():
                video_chat = gr.Chatbot(height=200, label="Conversation")
            with gr.Row():
                video_q    = gr.Textbox(placeholder='e.g. "What was in the video?" or "Were there any people?"',
                                         scale=5, show_label=False)
                video_qbtn = gr.Button("Ask", variant="primary", scale=1)

            # Events
            video_btn.click(
                fn=process_video,
                inputs=[video_in],
                outputs=[video_out, video_table],
            )
            video_qbtn.click(
                fn=_ask,
                inputs=[video_q, video_chat],
                outputs=[video_chat, video_q],
            )
            video_q.submit(
                fn=_ask,
                inputs=[video_q, video_chat],
                outputs=[video_chat, video_q],
            )

    # ── Footer ────────────────────────────────────────────────────────────────
    gr.Markdown(
        "<center style='color:#9ca3af;font-size:13px;margin-top:16px'>"
        "Powered by YOLOv8 · Ollama · Gradio"
        "</center>"
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,       # auto-opens browser
    )
