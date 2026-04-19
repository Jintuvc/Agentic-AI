"""Text-to-speech via pyttsx3 (Windows SAPI5). Runs on its own thread."""

from __future__ import annotations
import threading
import queue
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.shared_state import SharedState


class TTSThread(threading.Thread):
    """Owns the pyttsx3 engine. All speech is enqueued to tts_queue."""

    def __init__(self, shared_state: "SharedState"):
        super().__init__(name="TTSThread", daemon=True)
        self._state = shared_state
        self._engine = None

    def run(self):
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass  # pythoncom not required on all Windows setups

        import pyttsx3
        from config import TTS_RATE, TTS_VOLUME

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", TTS_RATE)
        self._engine.setProperty("volume", TTS_VOLUME)

        print("[TTS] Engine ready.")

        while not self._state.shutdown_event.is_set():
            try:
                text = self._state.tts_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if text:
                print(f"[TTS] Speaking: {text}")
                try:
                    self._engine.say(text)
                    self._engine.runAndWait()
                except Exception as e:
                    print(f"[TTS] Error: {e}")

        try:
            import pythoncom
            pythoncom.CoUninitialize()
        except Exception:
            pass

        print("[TTS] Thread stopped.")
