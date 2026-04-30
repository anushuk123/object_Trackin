"""ByteTrack tracker wrapper module."""

from __future__ import annotations

from typing import List

import numpy as np
import supervision as sv

import config


class ByteTracker:
    """Wrapper for ByteTrack to maintain persistent object IDs."""

    def __init__(self) -> None:
        """Initialize ByteTrack with configurable thresholds."""
        self.tracker = sv.ByteTrack(
            track_activation_threshold=config.TRACKER_THRESH,
            minimum_matching_threshold=config.TRACKER_MATCH_THRESH,
            lost_track_buffer=config.TRACKER_BUFFER,
            frame_rate=30,
        )

    def update(self, detections: List[List[float]], frame: np.ndarray) -> List[List[int]]:
        """Update tracker state and return [x1, y1, x2, y2, track_id] entries."""
        if frame is None:
            return []

        if detections:
            dets = np.asarray(detections, dtype=np.float32)
        else:
            dets = np.empty((0, 6), dtype=np.float32)

        det_obj = sv.Detections(
            xyxy=dets[:, :4] if len(dets) else np.empty((0, 4), dtype=np.float32),
            confidence=dets[:, 4] if len(dets) else np.empty((0,), dtype=np.float32),
            class_id=dets[:, 5].astype(int) if len(dets) else np.empty((0,), dtype=int),
        )
        tracks = self.tracker.update_with_detections(det_obj)
        tracked_objects: List[List[int]] = []

        if tracks is None or len(tracks) == 0 or tracks.tracker_id is None:
            return tracked_objects

        for bbox, track_id in zip(tracks.xyxy, tracks.tracker_id):
            x1, y1, x2, y2 = bbox.tolist()
            tracked_objects.append([int(x1), int(y1), int(x2), int(y2), int(track_id)])

        return tracked_objects
