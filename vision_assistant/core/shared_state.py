"""Thread-safe shared state between all system components."""

from __future__ import annotations
import threading
import queue
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple            # (x1, y1, x2, y2) in pixels
    bbox_area_ratio: float # bbox_area / frame_area  (0.0–1.0)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self):
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "bbox_area_ratio": round(self.bbox_area_ratio, 4),
            "timestamp": self.timestamp,
        }


class SharedState:
    """Central, thread-safe state store for the vision assistant."""

    def __init__(self):
        self._lock = threading.RLock()

        # Camera / detection state
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_detections: List[Detection] = []
        self._frame_width: int = 640
        self._frame_height: int = 480

        # Inter-thread communication queues
        self.query_queue: queue.Queue[str] = queue.Queue()
        self.tts_queue: queue.Queue[str] = queue.Queue()

        # Alert cooldown tracking  { alert_key -> last_fired_ts }
        self.alert_cooldowns: Dict[str, float] = {}

        # Graceful shutdown signal
        self.shutdown_event = threading.Event()

    # ------------------------------------------------------------------ #
    #  Write accessors (called by DetectionThread)                         #
    # ------------------------------------------------------------------ #

    def set_detections(self, frame: np.ndarray, detections: List[Detection]):
        with self._lock:
            self._latest_frame = frame
            self._latest_detections = detections
            if frame is not None:
                self._frame_height, self._frame_width = frame.shape[:2]

    def set_depth_map(self, depth_map):
        with self._lock:
            self._depth_map = depth_map

    def get_depth_map(self):
        with self._lock:
            return getattr(self, "_depth_map", None)

    # ------------------------------------------------------------------ #
    #  Read accessors — return copies so callers never hold the lock       #
    # ------------------------------------------------------------------ #

    def get_current_detections(self) -> List[Detection]:
        with self._lock:
            return list(self._latest_detections)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_frame_size(self) -> tuple:
        with self._lock:
            return self._frame_width, self._frame_height

    def get_current_labels(self) -> List[str]:
        with self._lock:
            return [d.label for d in self._latest_detections]

    # ------------------------------------------------------------------ #
    #  Alert cooldown helpers                                              #
    # ------------------------------------------------------------------ #

    def check_and_mark_alert(self, key: str, cooldown: float) -> bool:
        """Atomically check cooldown and mark as fired. Returns True if alert should fire."""
        with self._lock:
            now = time.time()
            last = self.alert_cooldowns.get(key, 0)
            if (now - last) < cooldown:
                return False
            self.alert_cooldowns[key] = now
            return True
