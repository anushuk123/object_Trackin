"""YOLOv8 detection wrapper module."""

from __future__ import annotations

from typing import List

import numpy as np
from ultralytics import YOLO

import config


class YOLODetector:
    """Wrapper around Ultralytics YOLOv8 for person detection."""

    def __init__(self, model_path: str, device: str) -> None:
        """Initialize YOLO model and execution device."""
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, frame: np.ndarray) -> List[List[float]]:
        """Detect objects in a frame and return [x1, y1, x2, y2, conf, class_id]."""
        if frame is None:
            return []

        try:
            results = self.model.predict(
                source=frame,
                conf=config.CONFIDENCE_THRESHOLD,
                iou=config.IOU_THRESHOLD,
                classes=config.TARGET_CLASSES,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            if self.device == "cuda":
                # Graceful fallback when CUDA runtime is unavailable/misconfigured.
                self.device = "cpu"
                results = self.model.predict(
                    source=frame,
                    conf=config.CONFIDENCE_THRESHOLD,
                    iou=config.IOU_THRESHOLD,
                    classes=config.TARGET_CLASSES,
                    device=self.device,
                    verbose=False,
                )
            else:
                raise RuntimeError(f"YOLO inference failed: {exc}") from exc

        detections: List[List[float]] = []
        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        for bbox, confidence, class_id in zip(xyxy, confs, classes):
            if int(class_id) not in config.TARGET_CLASSES:
                continue
            if float(confidence) < config.CONFIDENCE_THRESHOLD:
                continue
            x1, y1, x2, y2 = bbox.tolist()
            detections.append(
                [float(x1), float(y1), float(x2), float(y2), float(confidence), float(class_id)]
            )
        return detections
