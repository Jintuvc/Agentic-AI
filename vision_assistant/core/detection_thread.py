"""Detection thread: captures camera frames and runs YOLOv8 inference."""

from __future__ import annotations
import threading
import time
import cv2
from typing import TYPE_CHECKING

from config import (
    YOLO_MODEL_PATH, CAMERA_INDEX, DETECTION_CONFIDENCE, FRAME_SKIP
)
from core.shared_state import Detection, SharedState
from core.alert_manager import AlertManager
from memory.object_history import ObjectHistory

if TYPE_CHECKING:
    pass


class DetectionThread(threading.Thread):
    def __init__(
        self,
        shared_state: SharedState,
        history: ObjectHistory,
        alert_manager: AlertManager,
    ):
        super().__init__(name="DetectionThread", daemon=True)
        self._state = shared_state
        self._history = history
        self._alerts = alert_manager

    def run(self):
        # Import here to avoid long startup time at module level
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(4)

        print("[Detection] Loading YOLO model...")
        model = YOLO(YOLO_MODEL_PATH)
        print("[Detection] Model loaded. Starting camera...")

        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print(f"[Detection] ERROR: Cannot open camera index {CAMERA_INDEX}")
            self._state.shutdown_event.set()
            return

        frame_count = 0
        last_detections = []

        while not self._state.shutdown_event.is_set():
            ret, frame = cap.read()
            if not ret:
                print("[Detection] WARNING: Failed to read frame.")
                time.sleep(0.05)
                continue

            frame_count += 1

            if frame_count % FRAME_SKIP == 0:
                h, w = frame.shape[:2]
                frame_area = h * w

                results = model(frame, conf=DETECTION_CONFIDENCE, verbose=False)
                detections: list[Detection] = []

                for r in results:
                    names = r.names
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        area = (x2 - x1) * (y2 - y1)
                        ratio = area / frame_area if frame_area > 0 else 0.0
                        det = Detection(
                            label=names[int(box.cls)],
                            confidence=float(box.conf),
                            bbox=(int(x1), int(y1), int(x2), int(y2)),
                            bbox_area_ratio=ratio,
                        )
                        detections.append(det)

                last_detections = detections
                self._state.set_detections(frame, detections)

                # Record to history
                self._history.record_all([d.label for d in detections])

                # Check alerts
                self._alerts.check(detections)
            else:
                # On skipped frames, still update the frame (for smooth display)
                self._state.set_detections(frame, last_detections)

        cap.release()
        print("[Detection] Camera released.")
