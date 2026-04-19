"""
Intelligent Real-Time Vision Assistant
=======================================
Combines YOLOv8 object detection, Claude AI agent (with tool use),
voice interaction, object memory, proximity alerts, and an MCP server.

Usage:
    python main.py

Press Q in the camera window or Ctrl+C in the terminal to exit.
"""

import sys
import time

# ── Core imports ─────────────────────────────────────────────────────────────
from core.shared_state import SharedState
from memory.object_history import ObjectHistory
from core.alert_manager import AlertManager
from core.detection_thread import DetectionThread
from core.display_thread import DisplayThread
from voice.stt import VoiceInputThread
from voice.tts import TTSThread
from agent.claude_agent import AgentThread
from mcp_server.server import MCPServerThread


def main():
    print("=" * 55)
    print("  Intelligent Vision Assistant  |  Starting up...")
    print("=" * 55)

    # ── Shared state & services ───────────────────────────────────────────────
    state = SharedState()
    history = ObjectHistory()
    alert_manager = AlertManager(state)

    # ── Threads ───────────────────────────────────────────────────────────────
    threads = [
        TTSThread(state),
        DetectionThread(state, history, alert_manager),
        DisplayThread(state),
        VoiceInputThread(state),
        AgentThread(state, history),
        MCPServerThread(state, history),
    ]

    for t in threads:
        t.start()
        time.sleep(0.1)  # stagger slightly to avoid race on COM init

    print("\n[Main] All threads started.")
    print("[Main] Speak a query or ask: 'What is around me?'")
    print("[Main] Press Q in the camera window or Ctrl+C here to quit.\n")

    # ── Main thread: wait for shutdown signal ─────────────────────────────────
    try:
        while not state.shutdown_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Main] Keyboard interrupt received.")
    finally:
        state.shutdown_event.set()
        print("[Main] Shutdown signal sent. Waiting for threads to stop...")

        # Give daemon threads a moment to clean up
        for t in threads:
            t.join(timeout=3.0)

        print("[Main] Goodbye.")


if __name__ == "__main__":
    main()
