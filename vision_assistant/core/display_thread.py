"""Display thread: renders OpenCV window with bounding boxes."""

from __future__ import annotations
import threading
import time
import cv2
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.shared_state import SharedState


# Colour palette for bounding boxes (BGR)
_COLOURS = [
    (0, 255, 0), (0, 200, 255), (255, 100, 0),
    (200, 0, 255), (0, 255, 200), (255, 200, 0),
]


def _colour_for(label: str) -> tuple:
    return _COLOURS[hash(label) % len(_COLOURS)]


class DisplayThread(threading.Thread):
    def __init__(self, shared_state: "SharedState"):
        super().__init__(name="DisplayThread", daemon=True)
        self._state = shared_state

    def run(self):
        window_name = "Vision Assistant"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

        while not self._state.shutdown_event.is_set():
            frame = self._state.get_latest_frame()
            detections = self._state.get_current_detections()

            if frame is None:
                time.sleep(0.03)
                continue

            # Draw bounding boxes
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                colour = _colour_for(det.label)
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                label_text = f"{det.label} {det.confidence:.2f}"
                # Label background
                (tw, th), _ = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
                )
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
                cv2.putText(
                    frame, label_text,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
                )

            # HUD: object count
            count_text = f"Objects: {len(detections)}"
            cv2.putText(
                frame, count_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )

            # Instructions
            cv2.putText(
                frame, "Press Q to quit | Speak to interact",
                (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            # Q or window close → shutdown
            if key == ord("q"):
                self._state.shutdown_event.set()
                break

            # Detect window close via property
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                self._state.shutdown_event.set()
                break

        cv2.destroyAllWindows()
        print("[Display] Window closed.")
