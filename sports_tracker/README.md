# Sports Multi-Object Tracker

This project provides a complete computer vision pipeline for sports/event footage.  
It detects people with YOLOv8, tracks them with ByteTrack, and writes an annotated output video with persistent IDs and motion trails.

## Installation

1. Create and activate a Python 3.11+ environment (Python 3.14 supported).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How To Run

From inside the `sports_tracker` directory:

```bash
python main.py
```

Optional CLI overrides:

```bash
python main.py --input input/video.mp4 --output outputs/annotated_output.mp4 --model yolov8n.pt --frame-skip 1
```

Additional generated artifacts:
- `outputs/heatmap_overlay.png` (spatial movement heatmap)
- `outputs/active_ids_over_time.png` (active tracked IDs per processed frame)

## Config Options

All core parameters are centralized in `config.py`:
- `VIDEO_PATH`, `OUTPUT_PATH`, `MODEL_PATH`
- `CONFIDENCE_THRESHOLD`, `IOU_THRESHOLD`
- `TARGET_CLASSES`, `FRAME_SKIP`, `DEVICE`
- ByteTrack and visualization parameters (`TRACKER_*`, `TRAJECTORY_LENGTH`, etc.)

## Why YOLOv8 + ByteTrack

- **YOLOv8:** fast and strong real-time object detector with easy deployment.
- **ByteTrack:** reliable MOT baseline that keeps IDs stable by associating both high- and low-confidence detections.
- Combined, they give a practical balance of speed and tracking stability for sports-style video.
- Tracker integration uses `supervision`'s ByteTrack implementation for better compatibility with recent Python versions.

## Assumptions

- Input footage contains visible persons represented by COCO class `0`.
- Camera resolution/FPS are readable by OpenCV.
- The environment can run PyTorch (CPU or CUDA).

## Limitations

- Long full occlusions can still cause ID switches.
- Severe motion blur or distant subjects may lower detection quality.
- Similar-looking uniforms in dense scenes can reduce identity consistency.

## Sample Output Screenshots

- Add screenshots of annotated frames here.
- Example placeholders:
  - `outputs/sample_frame_01.jpg`
  - `outputs/sample_frame_02.jpg`
