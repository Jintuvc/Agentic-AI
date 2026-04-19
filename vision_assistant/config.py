import os
from dotenv import load_dotenv
load_dotenv()

# --- Groq (free, fast cloud API) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = "llama-3.3-70b-versatile"  # supports tool calling

# --- Detection ---
YOLO_MODEL_PATH = "yolov8x-worldv2.pt"  # YOLO-World: detects ANY object by name
CAMERA_INDEX = 0
DETECTION_CONFIDENCE = 0.10  # lower = catches more objects
FRAME_SKIP = 2

# No hardcoded classes — Groq Vision auto-detects what's in each image.

# --- Alerts ---
PROXIMITY_THRESHOLD = 0.25   # raised — only alert when object is very large in frame
ALERT_COOLDOWN_SECONDS = 20.0  # longer gap between repeat alerts
DANGEROUS_LABELS = {
    "knife", "gun", "scissors", "fire hydrant",
    "car", "truck", "bus", "motorcycle",
}

# --- Memory ---
HISTORY_MAXLEN = 10_000
HISTORY_DEFAULT_WINDOW_SECONDS = 300  # 5 minutes

# --- MCP Server ---
MCP_HOST = "127.0.0.1"
MCP_PORT = 8765

# --- Voice ---
TTS_RATE = 160        # words per minute
TTS_VOLUME = 0.9
STT_TIMEOUT = 5       # seconds to wait for speech start
STT_PHRASE_LIMIT = 10  # max seconds per phrase
