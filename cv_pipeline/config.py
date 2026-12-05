"""Central configuration for the CPU Vehicle Analytics Pipeline."""

import os


# Video Source: defaults to MediaMTX RTSP stream; can be overridden with a local MP4 path.
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "rtsp://localhost:8554/traffic")

# Primary Detector (PGIE equivalent) settings
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", "0.35"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "416"))
# COCO class IDs for vehicles: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASS_IDS = {2, 3, 5, 7}

# Multi-Object Tracker (SORT) settings
TRACKER_MAX_AGE = int(os.getenv("TRACKER_MAX_AGE", "15"))
TRACKER_MIN_HITS = int(os.getenv("TRACKER_MIN_HITS", "2"))
TRACKER_IOU_THRESHOLD = float(os.getenv("TRACKER_IOU_THRESHOLD", "0.25"))

# Line-Crossing Boundary (ratio of frame height, 0.0 = top, 1.0 = bottom)
LINE_Y_RATIO = float(os.getenv("LINE_Y_RATIO", "0.55"))

# PostgreSQL Connection Settings
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "vehicle_analytics")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

# Live Annotated Video Stream Server (for React Dashboard Bonus)
STREAM_HOST = os.getenv("STREAM_HOST", "0.0.0.0")
STREAM_PORT = int(os.getenv("STREAM_PORT", "8001"))

# Optional OpenCV desktop window (set SHOW_WINDOW=1 to display locally)
SHOW_WINDOW = os.getenv("SHOW_WINDOW", "0") == "1"
