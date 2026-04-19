"""
Depth Anything V2 - metric depth estimator.
Uses HuggingFace transformers — no timm compatibility issues.
Model: Depth-Anything-V2-Metric-Indoor-Small (trained on indoor scenes, outputs metres).
"""

from __future__ import annotations
import numpy as np
import cv2
import torch
from PIL import Image


class DepthEstimator:
    """Wraps Depth Anything V2 for single-image metric depth estimation."""

    MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.MODEL_ID)
        self.model.to(self.device).eval()

    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        """
        Run metric depth estimation on an RGB image (H x W x 3, uint8).
        Returns a depth map (H x W, float32) with values in METRES.
        """
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted = outputs.predicted_depth  # (1, H', W')

        # Resize back to original image size
        depth = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        # Scale correction: Depth Anything V2 tends to overestimate in small/medium
        # indoor rooms. Factor ~0.55 aligns with typical bedroom ground-truth measurements.
        depth = depth * 0.55

        return depth.astype(np.float32)

    def colorize(self, depth: np.ndarray) -> np.ndarray:
        """Convert metric depth map to a colourised RGB image (PLASMA colormap).
        Bright = close, dark = far."""
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-6:
            # Invert so bright = close
            normalised = 1.0 - (depth - d_min) / (d_max - d_min)
        else:
            normalised = np.zeros_like(depth)
        depth_uint8 = (normalised * 255).astype(np.uint8)
        coloured = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_PLASMA)
        return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)

    def depth_at_bbox(self, depth: np.ndarray, bbox: tuple) -> float:
        """Return mean depth (metres) inside a bounding box (x1,y1,x2,y2)."""
        x1, y1, x2, y2 = bbox
        h, w = depth.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        region = depth[y1:y2, x1:x2]
        return float(region.mean()) if region.size > 0 else 0.0

    def proximity_label(self, metres: float) -> str:
        if metres < 1.0:   return "Very Close"
        elif metres < 2.0: return "Close"
        elif metres < 4.0: return "Medium"
        else:              return "Far"

    def estimate_meters(self, metres: float) -> str:
        if metres < 1000:
            return f"~{metres:.1f} m"
        return f"~{metres / 1000:.2f} km"
