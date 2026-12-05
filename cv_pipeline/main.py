"""Main CPU Vehicle Analytics Pipeline.

Mirrors the NVIDIA DeepStream pipeline stages cleanly on CPU:
1. Video Ingestion: Reads live RTSP stream from MediaMTX (or local MP4 fallback).
2. Primary Detector (PGIE): YOLOv8n on CPU detects vehicles (car, motorcycle, bus, truck).
3. Multi-Object Tracker (nvtracker): SORT-style tracker assigns persistent vehicle_id.
4. Secondary Classifier (SGIE): HSV color classifier runs on cropped vehicle boxes.
5. Line-Crossing Probe: Detects boundary crossings, prevents duplicate counts,
   enqueues async PostgreSQL inserts, and serves a live annotated MJPEG stream.
"""

import argparse
from collections import Counter, defaultdict
import logging
import os
import threading
import time
from typing import Dict, Optional, Set

import cv2
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from ultralytics import YOLO

from color_classifier import classify_vehicle_color
from config import (
    DETECTION_CONFIDENCE,
    LINE_Y_RATIO,
    SHOW_WINDOW,
    STREAM_HOST,
    STREAM_PORT,
    TRACKER_IOU_THRESHOLD,
    TRACKER_MAX_AGE,
    TRACKER_MIN_HITS,
    VEHICLE_CLASS_IDS,
    VIDEO_SOURCE,
    YOLO_IMG_SIZE,
    YOLO_MODEL_PATH,
)
from db_worker import AsyncDBWorker
from tracker import VehicleTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cv_pipeline")

# Shared latest JPEG frame for the live dashboard video player
_frame_lock = threading.Lock()
_latest_jpeg: Optional[bytes] = None

# FastAPI micro-server for live annotated MJPEG stream
stream_app = FastAPI(title="CV Pipeline Annotated Video Stream")
stream_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@stream_app.get("/health")
def stream_health():
    return {"status": "ok", "has_frame": _latest_jpeg is not None}


def _mjpeg_generator():
    while True:
        with _frame_lock:
            frame_bytes = _latest_jpeg
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.04)  # ~25 FPS cap for browser streaming


@stream_app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def start_stream_server() -> None:
    """Start the MJPEG live video server in a background daemon thread."""
    config = uvicorn.Config(
        stream_app,
        host=STREAM_HOST,
        port=STREAM_PORT,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="MJPEGStreamServer", daemon=True)
    thread.start()
    logger.info("Annotated video stream available at http://localhost:%s/video_feed", STREAM_PORT)


def open_video_capture(source: str) -> cv2.VideoCapture:
    """Open RTSP stream (using TCP for stability) or local video file."""
    if source.startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return cap


def run_pipeline(source: str) -> None:
    """Execute the end-to-end CPU detection, tracking, color, and counting pipeline."""
    global _latest_jpeg
    logger.info("Loading primary vehicle detector (%s) on CPU...", YOLO_MODEL_PATH)
    model = YOLO(YOLO_MODEL_PATH)

    tracker = VehicleTracker(
        max_age=TRACKER_MAX_AGE,
        min_hits=TRACKER_MIN_HITS,
        iou_threshold=TRACKER_IOU_THRESHOLD,
    )

    db_worker = AsyncDBWorker()
    db_worker.start()
    start_stream_server()

    # Tracking state for line-crossing & color smoothing
    previous_cy: Dict[int, float] = {}
    counted_ids: Set[int] = set()
    color_history: Dict[int, Counter] = defaultdict(Counter)
    session_counts = {"total": 0, "inbound": 0, "outbound": 0}

    is_local_file = not source.startswith(("rtsp://", "http://", "https://"))
    cap = open_video_capture(source)

    logger.info("Ingesting video from: %s", source)

    try:
        while True:
            if not cap.isOpened():
                logger.warning("Stream not open (%s). Retrying in 3s...", source)
                time.sleep(3.0)
                cap = open_video_capture(source)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                if is_local_file:
                    # Loop local MP4 continuously just like FFmpeg -stream_loop -1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    previous_cy.clear()
                    counted_ids.clear()
                    continue
                logger.warning("Lost RTSP frame. Reconnecting in 2s...")
                cap.release()
                time.sleep(2.0)
                cap = open_video_capture(source)
                continue

            frame_h, frame_w = frame.shape[:2]
            line_y = int(frame_h * LINE_Y_RATIO)

            # 1. Primary Inference (Vehicle Detection on CPU)
            results = model.predict(
                frame,
                imgsz=YOLO_IMG_SIZE,
                conf=DETECTION_CONFIDENCE,
                classes=list(VEHICLE_CLASS_IDS),
                device="cpu",
                verbose=False,
            )

            detections = []
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                    detections.append((int(x1), int(y1), int(x2), int(y2), float(conf)))

            # 2. Multi-Object Tracking (SORT) -> Persistent vehicle_id
            active_tracks = tracker.update(detections)

            # 3. Secondary Classifier (Color) + 4. Line-Crossing Probe
            for trk in active_tracks:
                x1, y1, x2, y2 = [int(v) for v in trk.bbox]
                vid = trk.track_id
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                # Run secondary color classifier on cropped vehicle box
                instant_color = classify_vehicle_color(frame, (x1, y1, x2, y2))
                color_history[vid][instant_color] += 1
                stable_color = color_history[vid].most_common(1)[0][0]

                # Check boundary line crossing (each vehicle_id counted at most once)
                if vid in previous_cy and vid not in counted_ids:
                    prev_y = previous_cy[vid]
                    direction = None
                    if prev_y < line_y <= cy:
                        direction = "inbound"
                    elif prev_y > line_y >= cy:
                        direction = "outbound"

                    if direction is not None:
                        counted_ids.add(vid)
                        session_counts["total"] += 1
                        session_counts[direction] += 1
                        db_worker.enqueue_event(
                            vehicle_id=vid,
                            color=stable_color,
                            direction=direction,
                            confidence=trk.confidence,
                        )

                previous_cy[vid] = cy

                # Draw bounding box, ID, and classified color
                box_color = (0, 220, 120) if vid in counted_ids else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(frame, (int(cx), int(cy)), 4, box_color, -1)

                label = f"ID {vid} | {stable_color}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), box_color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 15, 15),
                    2,
                )

            # Draw counting boundary line and live session banner
            cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 80, 255), 3)
            cv2.putText(
                frame,
                f"COUNTING LINE | Total: {session_counts['total']} (In: {session_counts['inbound']} / Out: {session_counts['outbound']})",
                (15, max(30, line_y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255),
                2,
            )

            # Encode latest annotated frame for React live video stream
            ok_jpg, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_jpg:
                with _frame_lock:
                    _latest_jpeg = buffer.tobytes()

            if SHOW_WINDOW:
                cv2.imshow("Vehicle Analytics Pipeline (CPU)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Throttle slightly for local files so playback resembles real-time FPS
            if is_local_file:
                time.sleep(0.01)

    except KeyboardInterrupt:
        logger.info("Pipeline stopped by user.")
    finally:
        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()
        db_worker.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU Real-Time Vehicle Analytics Pipeline")
    parser.add_argument(
        "--source",
        default=VIDEO_SOURCE,
        help="RTSP URL (e.g., rtsp://localhost:8554/traffic) or local MP4 path",
    )
    args = parser.parse_args()
    run_pipeline(args.source)
