"""Video input/output helper utilities."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2


def read_video(path: str) -> Tuple[cv2.VideoCapture, Dict[str, float]]:
    """Open a video and return capture handle with metadata."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise ValueError(f"Invalid FPS from video file: {path}")

    metadata: Dict[str, float] = {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
    }
    return cap, metadata


def create_writer(output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create a video writer with mp4v codec."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create output writer at: {output_path}")
    return writer


def write_frame(writer: cv2.VideoWriter, frame) -> None:
    """Write a single frame to an opened video writer."""
    if frame is None:
        raise ValueError("Cannot write an empty frame.")
    writer.write(frame)


def release_all(cap: cv2.VideoCapture, writer: cv2.VideoWriter) -> None:
    """Safely release capture and writer resources."""
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
