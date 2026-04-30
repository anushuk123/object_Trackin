"""Entry point for multi-object detection and persistent ID tracking."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, List, Set, Tuple

import cv2
from tqdm import tqdm

import config
from annotator import VideoAnnotator
from detector import YOLODetector
from tracker import ByteTracker
from video_utils import create_writer, read_video, release_all, write_frame


def parse_args() -> argparse.Namespace:
    """Parse optional CLI args while keeping config defaults."""
    parser = argparse.ArgumentParser(description="Sports multi-object tracker pipeline")
    parser.add_argument("--input", default=config.VIDEO_PATH, help="Path to input video")
    parser.add_argument("--output", default=config.OUTPUT_PATH, help="Path to output video")
    parser.add_argument("--model", default=config.MODEL_PATH, help="Path/name of YOLO model")
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=config.FRAME_SKIP,
        help="Process every Nth frame (1 means process all)",
    )
    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    """Create parent directory for a file path if it does not exist."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def center_of_box(box: List[int]) -> Tuple[int, int]:
    """Compute center point from [x1, y1, x2, y2, track_id]."""
    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
    return (x1 + x2) // 2, (y1 + y2) // 2


def run_pipeline(args: argparse.Namespace) -> None:
    """Run full detection -> tracking -> annotation pipeline."""
    if args.frame_skip < 1:
        raise ValueError("--frame-skip must be >= 1")

    print("Initializing pipeline...")
    print(f"Input video: {args.input}")
    print(f"Output video: {args.output}")
    print(f"Model: {args.model} on {config.DEVICE}")

    ensure_parent_dir(args.output)
    cap, metadata = read_video(args.input)
    writer = create_writer(
        output_path=args.output,
        fps=float(metadata["fps"]),
        width=int(metadata["width"]),
        height=int(metadata["height"]),
    )

    detector = YOLODetector(model_path=args.model, device=config.DEVICE)
    tracker = ByteTracker()
    annotator = VideoAnnotator()

    track_history: DefaultDict[int, List[Tuple[int, int]]] = defaultdict(list)
    all_centers: List[Tuple[int, int]] = []
    active_ids_per_frame: List[int] = []
    seen_ids: Set[int] = set()
    detections_per_processed_frame: List[int] = []
    last_valid_frame = None

    total_frames = int(metadata["total_frames"])
    progress = tqdm(total=total_frames, desc="Processing frames", unit="frame")
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None:
                print(f"Skipping bad frame at index {frame_index}")
                frame_index += 1
                progress.update(1)
                continue

            if frame_index % args.frame_skip != 0:
                frame_index += 1
                progress.update(1)
                continue

            detections = detector.detect(frame)
            tracked_objects = tracker.update(detections, frame)
            last_valid_frame = frame.copy()

            detections_per_processed_frame.append(len(tracked_objects))
            active_ids_per_frame.append(len(tracked_objects))

            for obj in tracked_objects:
                track_id = int(obj[4])
                seen_ids.add(track_id)
                center = center_of_box(obj)
                track_history[track_id].append(center)
                all_centers.append(center)

            annotated = annotator.annotate(frame, tracked_objects)
            annotated = annotator.draw_trajectory(annotated, track_history)
            write_frame(writer, annotated)

            frame_index += 1
            progress.update(1)
    finally:
        progress.close()
        release_all(cap, writer)
        cv2.destroyAllWindows()

    annotator.save_heatmap(
        output_path=config.HEATMAP_OUTPUT_PATH,
        base_frame=last_valid_frame,
        all_centers=all_centers,
    )
    annotator.save_active_ids_plot(
        output_path=config.COUNT_PLOT_OUTPUT_PATH,
        active_ids_per_frame=active_ids_per_frame,
    )

    avg_detections = (
        sum(detections_per_processed_frame) / len(detections_per_processed_frame)
        if detections_per_processed_frame
        else 0.0
    )

    print("\nPipeline complete.")
    print(f"Total unique IDs seen: {len(seen_ids)}")
    print(f"Average detections per processed frame: {avg_detections:.2f}")
    print(f"Annotated video saved to: {args.output}")
    print(f"Heatmap saved to: {config.HEATMAP_OUTPUT_PATH}")
    print(f"Active-ID plot saved to: {config.COUNT_PLOT_OUTPUT_PATH}")


def main() -> None:
    """Program entry point with top-level exception handling."""
    args = parse_args()
    try:
        run_pipeline(args)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
    except Exception as exc:
        print(f"[ERROR] Unexpected failure: {exc}")
        raise


if __name__ == "__main__":
    main()
