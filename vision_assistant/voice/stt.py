"""Speech-to-text via SpeechRecognition. Runs on its own thread."""

from __future__ import annotations
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.shared_state import SharedState


class VoiceInputThread(threading.Thread):
    """Continuously listens for voice queries and enqueues them."""

    def __init__(self, shared_state: "SharedState"):
        super().__init__(name="VoiceInputThread", daemon=True)
        self._state = shared_state

    def run(self):
        import speech_recognition as sr
        from config import STT_TIMEOUT, STT_PHRASE_LIMIT

        recognizer = sr.Recognizer()
        recognizer.pause_threshold = 0.8  # shorter pause = faster response

        print("[STT] Calibrating microphone for ambient noise...")
        try:
            mic = sr.Microphone()
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=1.5)
        except Exception as e:
            print(f"[STT] Microphone error: {e}")
            print("[STT] Voice input disabled.")
            return

        print("[STT] Listening for voice queries...")
        self._state.tts_queue.put("Vision assistant ready. Speak to interact.")

        while not self._state.shutdown_event.is_set():
            try:
                with mic as source:
                    audio = recognizer.listen(
                        source,
                        timeout=STT_TIMEOUT,
                        phrase_time_limit=STT_PHRASE_LIMIT,
                    )

                text = recognizer.recognize_google(audio)
                if text:
                    print(f"[STT] Heard: {text}")
                    self._state.query_queue.put(text.lower())

            except sr.WaitTimeoutError:
                pass  # No speech detected, keep listening
            except sr.UnknownValueError:
                pass  # Could not understand audio
            except sr.RequestError as e:
                print(f"[STT] API error: {e}")
            except Exception as e:
                if not self._state.shutdown_event.is_set():
                    print(f"[STT] Unexpected error: {e}")

        print("[STT] Thread stopped.")
