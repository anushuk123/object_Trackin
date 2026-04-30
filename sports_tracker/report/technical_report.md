# Technical Report: Sports Multi-Object Tracking

## 1. Objective
- Build a robust pipeline for person detection and persistent identity tracking in sports/event video.
- Output an annotated video with per-subject IDs and motion trajectories.

## 2. System Design
- **Detector:** YOLOv8 (`ultralytics`) constrained to COCO class `person`.
- **Tracker:** ByteTrack (`boxmot`) for robust ID persistence through short occlusions and missed detections.
- **Visualization:** `supervision` + OpenCV for boxes, labels, and trajectory overlays.

## 3. Data Flow
1. Read input video frame-by-frame.
2. Run YOLO detection with configured confidence/IoU thresholds.
3. Pass detections to ByteTrack to assign/recover persistent IDs.
4. Annotate tracked outputs and write to output video.
5. Collect summary metrics (unique IDs, average detections per frame).

## 4. Configuration Used
- Model: `yolov8n.pt`
- Confidence threshold: `0.4`
- IoU threshold: `0.5`
- Target classes: `[0]` (`person`)
- Frame skip: `1`
- Device: CUDA if available, else CPU

## 5. Runtime Notes
- CUDA fallback to CPU is supported in detection if GPU inference fails.
- Bad/empty frames are skipped with warnings.
- Output directory is auto-created if missing.

## 6. Results
- **Output video path:** `outputs/annotated_output.mp4`
- **Total unique IDs seen:** _(populate after run)_
- **Average detections per processed frame:** _(populate after run)_

## 7. Limitations
- Identity switches may still occur during long full occlusions or heavy crowding.
- Fast camera pans and severe motion blur reduce detector quality.
- Similar uniforms can challenge appearance-agnostic tracking updates.

## 8. Next Improvements
- Add configurable re-identification embeddings for long-occlusion recovery.
- Add court/field homography for spatially consistent trajectories.
- Tune ByteTrack thresholds per sport and camera style.
