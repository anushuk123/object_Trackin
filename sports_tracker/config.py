"""Global configuration for the sports tracking pipeline."""

from __future__ import annotations

import torch


VIDEO_PATH = "input/video.mp4"
OUTPUT_PATH = "outputs/annotated_output.mp4"
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.4
IOU_THRESHOLD = 0.5
TARGET_CLASSES = [0]
FRAME_SKIP = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ByteTrack tuning parameters.
TRACKER_THRESH = 0.25
TRACKER_MATCH_THRESH = 0.8
TRACKER_BUFFER = 30

# Visualization parameters.
TRAJECTORY_LENGTH = 30
BOX_THICKNESS = 2
TEXT_SCALE = 0.6
TEXT_THICKNESS = 2

# Optional analytics outputs.
HEATMAP_OUTPUT_PATH = "outputs/heatmap_overlay.png"
COUNT_PLOT_OUTPUT_PATH = "outputs/active_ids_over_time.png"
HEATMAP_ALPHA = 0.45
