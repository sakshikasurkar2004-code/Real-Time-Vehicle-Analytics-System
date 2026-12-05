# Real-Time Vehicle Analytics Pipeline (CPU Edition)

An end-to-end computer vision analytics pipeline that ingests a live RTSP video stream via **MediaMTX**, runs real-time vehicle detection, multi-object tracking (**SORT**), cropped bounding-box **color classification**, and **line-crossing counting** on **CPU**, persists events asynchronously to **PostgreSQL**, and visualizes live metrics, annotated video, and recent detections on a **React.js** dashboard.

---

## Architecture Overview

```text
[MP4 Traffic Video]
        │  (FFmpeg -stream_loop -1)
        ▼
[MediaMTX Video Broker]  ──── RTSP (:8554/traffic) ────► [VLC Verification]
        │
        ▼
[CPU Vision Pipeline (cv_pipeline/main.py)]
  ├── 1. Video Ingestion       (OpenCV + FFmpeg TCP RTSP reader)
  ├── 2. Primary Detector      (YOLOv8n on CPU -> car, motorcycle, bus, truck)
  ├── 3. Multi-Object Tracker  (SORT IoU + Hungarian assignment -> persistent vehicle_id)
  ├── 4. Secondary Classifier  (HSV color classifier on cropped vehicle bounding boxes)
  └── 5. Line-Crossing Probe   (Counts inbound/outbound once per ID + MJPEG stream :8001)
        │
        │  (Non-blocking queue -> AsyncDBWorker thread)
        ▼
[PostgreSQL Database (:5432)]  (table: vehicle_events)
        │
        ▼
[FastAPI Backend (:8000)]  ──► [React.js Dashboard (:5173)]
```

### DeepStream-to-CPU Component Mapping

Because NVIDIA DeepStream SDK (`nvstreammux`, `nvinfer`, `nvtracker`) requires an NVIDIA CUDA/TensorRT GPU, this implementation runs on **standard CPU** while preserving the exact same pipeline stages and design principles:

| Pipeline Stage | NVIDIA DeepStream Equivalent | CPU Implementation in This Repo |
| --- | --- | --- |
| Video Broker | MediaMTX + FFmpeg | `mediamtx/mediamtx.yml` + `docker-compose.yml` |
| Stream Mux / Ingestion | `nvstreammux` | `open_video_capture()` in `cv_pipeline/main.py` |
| Primary Vehicle Detector (PGIE) | `nvinfer` (TrafficCamNet / YOLO) | `YOLOv8n` (`device="cpu"`) in `cv_pipeline/main.py` |
| Multi-Object Tracker | `nvtracker` (NvDCF / SORT) | `VehicleTracker` (SORT IoU + velocity) in `cv_pipeline/tracker.py` |
| Secondary Color Classifier (SGIE) | `nvinfer` (`Secondary_CarColor`) | `classify_vehicle_color()` on cropped boxes in `cv_pipeline/color_classifier.py` |
| Line-Crossing Analytics | `nvdsanalytics` / Pad Probe | Boundary crossing check + `counted_ids` set in `cv_pipeline/main.py` |
| Async Data Persistence | DeepStream Probe + DB/ZMQ | `AsyncDBWorker` (`queue.Queue` + daemon thread) in `cv_pipeline/db_worker.py` |

---

## Project Structure

```text
.
├── docker-compose.yml            # PostgreSQL 15 + MediaMTX + FFmpeg RTSP publisher
├── database/
│   └── init.sql                  # vehicle_events table schema & indexes
├── mediamtx/
│   ├── mediamtx.yml              # RTSP (:8554), HLS (:8888), WebRTC (:8889) config
│   └── videos/                   # Place traffic.mp4 here
├── cv_pipeline/
│   ├── requirements.txt          # ultralytics, opencv-python, scipy, psycopg2-binary, fastapi
│   ├── config.py                 # Thresholds, line position, DB & stream settings
│   ├── tracker.py                # SORT-style multi-object tracker
│   ├── color_classifier.py       # Cropped-box HSV color classifier
│   ├── db_worker.py              # Asynchronous PostgreSQL queue worker
│   └── main.py                   # End-to-end CV pipeline + MJPEG stream (:8001)
├── backend/
│   ├── requirements.txt          # fastapi, uvicorn, psycopg2-binary
│   └── main.py                   # REST API (/api/stats, /api/events, /api/health)
└── frontend/
    ├── package.json              # React + Vite
    └── src/App.jsx               # Live metrics, color breakdown, video & event table
```

---

## Prerequisites

1. **Docker Desktop** (runs PostgreSQL, MediaMTX, and FFmpeg RTSP publisher without needing local `psql` or `ffmpeg` installs).
2. **Python 3.13** (64-bit) with virtual environment `.venv`.
3. **Node.js 18+** and **npm** (for the React dashboard).
4. *(Optional)* **VLC Media Player** to verify the raw RTSP stream at `rtsp://localhost:8554/traffic`.

---

## Installation Steps

### 1. Add a Sample Traffic Video
Download any traffic `.mp4` video (e.g., from Pexels or Pixabay) and save it as:
```text
mediamtx/videos/traffic.mp4
```

### 2. Python Virtual Environment Setup
From the project root:
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r cv_pipeline\requirements.txt
```
*(The backend uses the same packages already included in `cv_pipeline/requirements.txt`.)*

### 3. Frontend Setup
```powershell
cd frontend
npm install
cd ..
```

---

## Execution Commands (Run Order)

### Step 1: Start PostgreSQL, MediaMTX, and FFmpeg RTSP Stream
```powershell
docker compose up -d
```
- **PostgreSQL** starts on `localhost:5432` (database: `vehicle_analytics`, user/pass: `postgres`/`postgres`) and automatically runs `database/init.sql`.
- **MediaMTX** starts on `localhost:8554` (RTSP), `8888` (HLS), and `8889` (WebRTC).
- **FFmpeg** loops `mediamtx/videos/traffic.mp4` into `rtsp://mediamtx:8554/traffic`.

Verify RTSP stream in **VLC**: `Media -> Open Network Stream -> rtsp://localhost:8554/traffic`.

### Step 2: Start the CPU Computer Vision Pipeline (Terminal 1)
```powershell
.\.venv\Scripts\python.exe cv_pipeline\main.py
```
> **Quick local-file test (without RTSP):**  
> `.\.venv\Scripts\python.exe cv_pipeline\main.py --source mediamtx\videos\traffic.mp4`

The live annotated video stream (bounding boxes, IDs, colors, and counting line) is served at `http://localhost:8001/video_feed`.

### Step 3: Start the FastAPI Backend (Terminal 2)
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000 --reload
```
API endpoints:
- `GET http://localhost:8000/api/health`
- `GET http://localhost:8000/api/stats`
- `GET http://localhost:8000/api/events?limit=25`

### Step 4: Start the React Dashboard (Terminal 3)
```powershell
cd frontend
npm run dev
```
Open **http://localhost:5173** in your browser.

---

## Pipeline Configuration Details

All pipeline parameters can be configured via `cv_pipeline/config.py` or environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `VIDEO_SOURCE` | `rtsp://localhost:8554/traffic` | RTSP stream URL or local MP4 path |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Primary vehicle detector weights (auto-downloaded on first run) |
| `DETECTION_CONFIDENCE` | `0.35` | Minimum confidence threshold for primary detections |
| `YOLO_IMG_SIZE` | `416` | Inference resolution (lower = faster CPU FPS, higher = better small-car recall) |
| `TRACKER_MAX_AGE` | `15` | Frames a track survives without detection before removal |
| `TRACKER_MIN_HITS` | `2` | Minimum matched frames before a track is confirmed |
| `TRACKER_IOU_THRESHOLD` | `0.25` | Minimum IoU overlap to associate detection to existing track |
| `LINE_Y_RATIO` | `0.55` | Horizontal counting line position (`0.0` top to `1.0` bottom) |
| `SHOW_WINDOW` | `0` | Set to `1` to also open a local OpenCV desktop preview window |

---

## Database Schema (`database/init.sql`)

```sql
CREATE TABLE IF NOT EXISTS vehicle_events (
    id SERIAL PRIMARY KEY,
    vehicle_id INTEGER NOT NULL,
    color VARCHAR(50) NOT NULL,
    direction VARCHAR(20) NOT NULL,
    confidence REAL DEFAULT 0.0,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```
