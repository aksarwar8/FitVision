"""Independent, frame-based gym equipment detection."""

from .detector import CLASSES, Box, Detection, DetectionConfig, Detector, YoloXDetector, draw_detections

__all__ = ["CLASSES", "Box", "Detection", "DetectionConfig", "Detector", "YoloXDetector", "draw_detections"]
