"""Checks detections for proximity and dangerous-object conditions."""

from __future__ import annotations
from typing import List, TYPE_CHECKING

from config import PROXIMITY_THRESHOLD, ALERT_COOLDOWN_SECONDS, DANGEROUS_LABELS

if TYPE_CHECKING:
    from core.shared_state import Detection, SharedState


class AlertManager:
    def __init__(self, shared_state: "SharedState"):
        self._state = shared_state

    def check(self, detections: List["Detection"]) -> List[str]:
        """
        Evaluate detections for alert conditions.
        Fires alerts (enqueues TTS messages) for any new conditions not on cooldown.
        Returns list of alert messages that were fired.
        """
        fired: List[str] = []

        for det in detections:
            label = det.label

            # Proximity alert
            if det.bbox_area_ratio >= PROXIMITY_THRESHOLD:
                key = f"proximity:{label}"
                if self._state.check_and_mark_alert(key, ALERT_COOLDOWN_SECONDS):
                    msg = f"Warning! {label} is very close."
                    self._state.tts_queue.put(msg)
                    fired.append(msg)

            # Dangerous object alert
            if label.lower() in {d.lower() for d in DANGEROUS_LABELS}:
                key = f"dangerous:{label}"
                if self._state.check_and_mark_alert(key, ALERT_COOLDOWN_SECONDS * 2):
                    msg = f"Alert! Dangerous object detected: {label}."
                    self._state.tts_queue.put(msg)
                    fired.append(msg)

        return fired
