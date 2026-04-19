# Intelligent Vision Assistant — Setup Guide

## Prerequisites
- Python 3.10+
- Webcam
- Microphone
- Speakers
- Windows 10/11

## Installation

### 1. Install PyAudio (Windows — must do this first)
PyAudio requires a pre-built wheel on Windows:
```
pip install pipwin
pipwin install pyaudio
```
Or download the wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio and install:
```
pip install pyaudio‑0.2.14‑cp311‑cp311‑win_amd64.whl
```

### 2. Install all other dependencies
```
pip install -r requirements.txt
```

> **GPU acceleration (optional):** If you have an NVIDIA GPU, install the CUDA version of PyTorch before installing ultralytics:
> ```
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 3. Set your API key
Copy `.env.example` to `.env` and add your Anthropic API key:
```
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Run
```
python main.py
```

YOLOv8n weights (~6MB) are downloaded automatically on first run.

---

## Usage

| Action | What happens |
|--------|-------------|
| Speak: *"What is around me?"* | Lists all currently detected objects |
| Speak: *"What did you see earlier?"* | Reports recent object history |
| Speak: *"Is anything dangerous nearby?"* | Checks for dangerous objects |
| Speak: *"How close is the person?"* | Proximity check |
| Press **Q** in camera window | Quit |
| **Ctrl+C** in terminal | Quit |

### Automatic alerts (no voice needed)
- Any object occupying >15% of the frame: *"Warning! person is very close."*
- Dangerous object appears: *"Alert! Dangerous object detected: knife."*

---

## MCP Server (for Claude Code)

While `main.py` is running, the MCP server is accessible at `http://127.0.0.1:8765/sse`.

To use it from Claude Code, the `.mcp.json` file in this directory is already configured.
Run Claude Code from within this folder and the server will be auto-discovered.

Available MCP tools:
- `vision_get_current_scene` — what is visible right now
- `vision_query_history` — object history (filter by label, time window)
- `vision_get_proximity_alerts` — objects that are very close
- `vision_get_scene_summary` — full structured scene summary
- `vision_check_dangerous` — dangerous object check

---

## Configuration

Edit `config.py` to tune:

| Setting | Default | Description |
|---------|---------|-------------|
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Swap to `yolov8s.pt` or `yolov8m.pt` for better accuracy |
| `CAMERA_INDEX` | `0` | Change if you have multiple cameras |
| `PROXIMITY_THRESHOLD` | `0.15` | Fraction of frame area to trigger close alert |
| `ALERT_COOLDOWN_SECONDS` | `10` | Minimum seconds between repeat alerts |
| `FRAME_SKIP` | `2` | Run detection every N frames (lower = slower but more responsive) |
| `DANGEROUS_LABELS` | see config | Set of YOLO class names to flag as dangerous |

---

## Architecture

```
Camera
  └── DetectionThread (YOLOv8)
        ├── SharedState (thread-safe)
        ├── ObjectHistory (timestamped log)
        └── AlertManager → tts_queue

VoiceInputThread (mic) → query_queue
  └── AgentThread → Claude API (tool_use)
        ├── get_current_scene
        ├── get_object_history
        ├── check_proximity_alerts
        ├── get_scene_summary
        └── check_dangerous_objects
              └── tts_queue

TTSThread → pyttsx3 → speakers

MCPServerThread (asyncio SSE)
  └── Exposes same tools via MCP protocol

DisplayThread → OpenCV window
```
