"""Frame annotation utilities for tracked sports subjects."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import supervision as sv

import config


class VideoAnnotator:
    """Annotates frames with tracked boxes, IDs, and trajectories."""

    def __init__(self) -> None:
        """Initialize reusable supervision annotators and color palette."""
        self.palette = sv.ColorPalette.DEFAULT
        self.box_annotator = sv.BoxAnnotator(thickness=config.BOX_THICKNESS)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=config.TEXT_SCALE,
            text_thickness=config.TEXT_THICKNESS,
            text_position=sv.Position.TOP_LEFT,
        )

    def annotate(self, frame: np.ndarray, tracked_objects: List[List[int]]) -> np.ndarray:
        """Draw tracked boxes and ID labels on a frame."""
        if frame is None or not tracked_objects:
            return frame

        xyxy = np.array([obj[:4] for obj in tracked_objects], dtype=np.float32)
        tracker_ids = np.array([obj[4] for obj in tracked_objects], dtype=int)
        class_ids = np.zeros(len(tracked_objects), dtype=int)
        confidences = np.ones(len(tracked_objects), dtype=np.float32)

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids,
            tracker_id=tracker_ids,
        )
        labels = [f"ID {track_id}" for track_id in tracker_ids]

        annotated_frame = self.box_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections,
            labels=labels,
        )
        return annotated_frame

    def draw_trajectory(
        self,
        frame: np.ndarray,
        track_history: Dict[int, List[Tuple[int, int]]],
    ) -> np.ndarray:
        """Draw motion trails for each tracked ID using recent center points."""
        if frame is None:
            return frame

        for track_id, points in track_history.items():
            if len(points) < 2:
                continue
            color = self.palette.by_idx(track_id).as_bgr()
            recent_points = points[-config.TRAJECTORY_LENGTH :]
            for idx in range(1, len(recent_points)):
                cv2.line(
                    frame,
                    recent_points[idx - 1],
                    recent_points[idx],
                    color=color,
                    thickness=2,
                )
        return frame

    def create_heatmap_overlay(
        self,
        frame_shape: Tuple[int, int, int],
        all_centers: List[Tuple[int, int]],
    ) -> np.ndarray:
        """Create a normalized color heatmap image from all tracked centers."""
        height, width = frame_shape[0], frame_shape[1]
        heatmap = np.zeros((height, width), dtype=np.float32)

        for cx, cy in all_centers:
            if 0 <= cx < width and 0 <= cy < height:
                heatmap[cy, cx] += 1.0

        if float(heatmap.max()) > 0:
            heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=18, sigmaY=18)
            heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)

        return cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)

    def save_heatmap(
        self,
        output_path: str,
        base_frame: np.ndarray,
        all_centers: List[Tuple[int, int]],
    ) -> None:
        """Save heatmap overlay blended with a representative video frame."""
        if base_frame is None or len(all_centers) == 0:
            return

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        color_heatmap = self.create_heatmap_overlay(base_frame.shape, all_centers)
        overlay = cv2.addWeighted(
            base_frame,
            1.0 - config.HEATMAP_ALPHA,
            color_heatmap,
            config.HEATMAP_ALPHA,
            0,
        )
        cv2.imwrite(output_path, overlay)

    def save_active_ids_plot(self, output_path: str, active_ids_per_frame: List[int]) -> None:
        """Save a matplotlib plot of active tracked IDs over processed frames."""
        if len(active_ids_per_frame) == 0:
            return

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 4))
        plt.plot(active_ids_per_frame, color="tab:blue", linewidth=1.5)
        plt.title("Active Tracked IDs Per Processed Frame")
        plt.xlabel("Processed Frame Index")
        plt.ylabel("Active IDs")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
