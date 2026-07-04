<div align="center">

# 🚘 ANPR Pipeline
### Production-Grade Automatic Number Plate Recognition for CPU-Only Edge Hardware

*A 5-stage, real-time vehicle detection → plate localization → OCR → logging pipeline,
purpose-built to hit 15–30 FPS on a laptop CPU with no GPU and 8GB of RAM.*

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7+-FF6F00?style=for-the-badge&logoColor=white)](https://github.com/JaidedAI/EasyOCR)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CPU--Only-success?style=for-the-badge)](#-hardware-target)

</div>

---

## 📖 Overview

This project is a fully modular, object-oriented ANPR system that turns a raw traffic video into a
structured `traffic_log.csv` of every unique vehicle and its license plate — without a GPU, and
without ever loading more than one vehicle/plate into memory at a time.

It was designed against a specific, unforgiving hardware budget (see below), which shaped almost
every architectural decision in this repo: nano-weight models only, aggressive but principled frame
skipping, a hand-rolled lightweight tracker instead of a heavy re-identification network, and
multi-frame OCR consensus instead of trusting any single video frame's read.

### 🎯 Hardware Target

| Spec | Value |
|---|---|
| CPU | Intel i7-1355U (no discrete GPU) |
| RAM | 8 GB |
| Target throughput | 15–30 FPS |
| Inference mode | 100% CPU |

---

## ✨ VIP Features

| Feature | What it does |
|---|---|
| 🧠 **Multi-class vehicle detection** | YOLOv8n restricted to 4 COCO classes (Car, Motorcycle, Bus, Truck) — filtering happens *inside* YOLO's NMS, not in a slower Python loop after. |
| 🎯 **Self-contained plate localization** | Classical OpenCV (Sobel edge + Otsu + morphological closing + contour geometry) finds the plate inside each vehicle ROI — no second `.pt` model to source, license, or keep in sync. |
| 🗳️ **Temporal-consensus OCR** | A single OCR pass on a small, motion-blurred crop is unreliable. Each tracked vehicle accumulates votes across frames and is only logged once the *same* reading recurs — dramatically cutting false positives. |
| 🪪 **Lightweight IoU tracker** | A ~100-line, dependency-free multi-object tracker gives every vehicle a stable ID across frames — the mechanism that makes "log once per vehicle" and "skip OCR on already-confirmed vehicles" both possible. |
| ⚡ **Adaptive frame-skipping** | YOLO runs every *N*th frame (configurable); OCR runs even less often, gated per-track. Compute is spent where it matters, not on every pixel of every frame. |
| 🧾 **Evidence-grade logging** | Every confirmed read is written immediately (crash-safe) to CSV with a timestamp, confidence score, and an optional saved crop image for audit purposes. |
| 🖥️ **Headless-ready** | `--no-display` runs with zero GUI dependency, for deployment on a server or Raspberry Pi-class box. |
| 🛡️ **Fails loudly, not silently** | Missing video files, unreadable plates, corrupted crops, and model-load failures all produce clear, actionable error messages instead of stack traces or silent wrong answers. |
| ✅ **Actually tested** | Ships with a real test suite (`tests/`) — synthetic-data unit tests for every classical-CV/logic component, plus an end-to-end pipeline integration test. See [Testing & Validation](#-testing--validation). |

---

## 🏗️ Tech Stack & Architecture

| Layer | Technology | Role |
|---|---|---|
| Video I/O | OpenCV (`cv2.VideoCapture`) | Frame-by-frame ingestion, error-checked |
| Vehicle Detection | Ultralytics **YOLOv8n** | Nano-architecture object detector, CPU inference at reduced input resolution |
| Object Tracking | Custom **greedy IoU tracker** | Cross-frame vehicle identity (stdlib + NumPy only) |
| Plate Localization | OpenCV (Sobel / Otsu / morphology / contours) | Classical CV region-of-interest extraction |
| OCR | **EasyOCR** (CRNN-based) | Deep-learning text recognition on the plate crop |
| Text Normalization | Python `re` | Alphanumeric filtering + length-plausibility check |
| Data Logging | **Pandas** + **SQLite** | CSV writer + queryable relational database |
| Alert System | **smtplib** + **Twilio** | Email + SMS alerts for blocklisted plates |
| REST API | **FastAPI** + **Uvicorn** | HTTP endpoints for web/mobile integration |
| Web Dashboard | **Streamlit** + **Plotly** | Interactive traffic management UI |
| Containerization | **Docker** + **Docker Compose** | One-command production deployment |
| Config | Python `dataclass` | Single source of truth for every tunable |
| CLI | `argparse` | Flags for every operational knob (see [CLI Reference](#-cli-reference)) |

---

## ⚙️ How It Works — The 5-Stage Pipeline

```mermaid
flowchart TD
    A["📹 Step 1 — The Eye<br/>VideoStream reads frame-by-frame"] --> B
    B["🚗 Step 2 — The Tracker<br/>YOLOv8n detects Car/Motorcycle/Bus/Truck"] --> C
    C["🪪 IoU Tracker<br/>assigns/updates a stable vehicle ID"] --> D
    D{"New reading needed?<br/>(not yet logged, not exhausted,<br/>OCR-interval elapsed)"}
    D -- no --> H["🖼️ Draw overlay + HUD"]
    D -- yes --> E["🔎 Step 3 — The Sniper<br/>PlateLocalizer: Sobel→Otsu→morphology→contours"]
    E --> F["🔤 Step 4 — The Reader<br/>EasyOCR reads the plate crop"]
    F --> G["🗳️ Vote recorded on the Track<br/>(needs N matching reads to confirm)"]
    G -- confirmed --> I["💾 Step 5 — The Database<br/>DataLogger appends ONE row to traffic_log.csv"]
    G -- not yet confirmed --> H
    I --> H
    H --> A
```

1. **The Eye — `video_stream.py`**
   `VideoStream` wraps `cv2.VideoCapture` with fail-fast validation (a missing `test_video.mp4`
   raises a clear `VideoSourceError` before a single frame is processed, not a confusing crash three
   stages downstream) and exposes frames via simple iteration.

2. **The Tracker — `vehicle_detector.py` + `tracker.py`**
   YOLOv8n runs at a reduced `imgsz` (480 by default, vs. the 640 default) with class filtering
   baked into the inference call itself. A custom **greedy IoU tracker** then matches this frame's
   boxes against last frame's tracked vehicles — this is what turns "a detection" into "*the same
   car* I saw two frames ago," which the rest of the pipeline depends on.

3. **The Sniper — `plate_localizer.py`**
   Inside each vehicle's ROI: bilateral filter (denoise, keep edges) → Sobel-X gradient (plates are
   dense with vertical character strokes) → Otsu threshold → morphological closing (fuse
   character-edge blobs into one plate-shaped blob) → contour filtering by aspect ratio, area, and
   vertical position. The single best-scoring contour is cropped, with a small padding margin.

4. **The Reader — `ocr_engine.py`**
   The plate crop is upsampled (small crops are enlarged toward ~220px wide — EasyOCR's recognizer
   struggles on postage-stamp-sized text) and contrast-enhanced with CLAHE, *without* hard
   binarization (which tends to hurt EasyOCR's deep recognizer more than it helps). Results are
   filtered by confidence and by `utils.clean_plate_text()` (uppercase, alphanumeric-only, plausible
   length window).

5. **The Database — `data_logger.py`**
   Each OCR reading is a **vote** on the vehicle's `Track`. Only once the same cleaned reading
   recurs `ocr_confirmation_votes` times (default: 2) is it logged — once — to `traffic_log.csv`,
   immediately flushed to disk (not batched), with an optional saved crop image as evidence.

---

## 🚀 Getting Started (How to Run Locally)

### 1. Clone / download and enter the project folder
```bash
https://github.com/Muhammad1656/ANPR-Vision-Pipeline.git
cd Muhammad1656/ANPR-Vision-Pipeline
```

### 2. Create a virtual environment (strongly recommended)
```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install PyTorch (CPU build) first, then the rest
`ultralytics` and `easyocr` both depend on PyTorch. Installing it from PyTorch's dedicated CPU
index **first** avoids pip silently resolving a multi-GB CUDA build you don't need on this hardware:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 4. Place your test video
Drop your video in the project root and name it `test_video.mp4` (or point `--video` at any path):
```
anpr_pipeline/
├── test_video.mp4   ← put your video here
├── main.py
└── ...
```

### 5. Run it
```bash
# Basic run, live preview window, press 'q' to quit
python main.py --video test_video.mp4

# Headless (server / no GUI), also save an annotated copy of the video
python main.py --video test_video.mp4 --no-display --save-video

# Live webcam instead of a file
python main.py --video 0
```

> **First-run note:** the first launch downloads `yolov8n.pt` (~6 MB) and EasyOCR's recognition
> weights (~50–100 MB) automatically. This needs an internet connection once; every run after that
> is fully offline.

### What you'll get
```
anpr_pipeline/
├── traffic_log.csv              ← one row per unique vehicle (see Output Format below)
└── output/
    ├── annotated_output.mp4     ← only if --save-video was passed
    └── plate_crops/             ← evidence images, one per logged vehicle
```

---

## 🎛️ CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--video` | `test_video.mp4` | Input video path, or a webcam index (e.g. `0`) |
| `--csv-out` | `traffic_log.csv` | Output CSV path |
| `--no-display` | off | Run headless (no `cv2.imshow` window) |
| `--save-video` | off | Save an annotated copy to `output/annotated_output.mp4` |
| `--conf` | `0.45` | YOLO vehicle detection confidence threshold |
| `--detect-every` | `2` | Run YOLO every Nth frame (frame-skip interval) |
| `--imgsz` | `480` | YOLO inference resolution — lower is faster, less accurate |
| `--no-plate-crops` | off | Disable saving individual plate crop images |
| `--verbose` | off | DEBUG-level logging |

Every other tunable (OCR confirmation votes, track TTL, plate aspect-ratio bounds, etc.) lives in
`config.py`'s `ANPRConfig` dataclass — see the inline comments there for what each one controls.

---

## 📊 Output Format

`traffic_log.csv` columns:

| Column | Example | Notes |
|---|---|---|
| `LogID` | `1` | Auto-incrementing, resumes correctly across restarts |
| `Date` | `2026-07-02` | |
| `Time` | `14:32:07` | |
| `TrackID` | `7` | Internal tracker ID, useful for cross-referencing the saved crop |
| `VehicleType` | `Car` | One of Car / Motorcycle / Bus / Truck |
| `PlateNumber` | `ABC1234` | Cleaned, uppercase, alphanumeric only |
| `OCRConfidence` | `0.87` | EasyOCR's confidence for the winning reading |
| `PlateCropPath` | `output/plate_crops/track7_....jpg` | Empty string if crop-saving was disabled |

---

## 🧠 Engineering Decisions (Design Rationale)

**Why classical OpenCV for plate localization instead of a second YOLO model?**
A second `.pt` file means a second thing to source, license-check, and keep compatible with your
plate format. Plates are also a geometrically predictable target (bright, high vertical-edge-density
rectangle in a narrow aspect-ratio band) — exactly the regime where a few milliseconds of Sobel +
contour analysis holds up well against a learned detector. The `PlateLocalizer.locate()` method is a
swappable strategy, so a fine-tuned plate-YOLO model can be dropped in later without touching
`pipeline.py`.

**Why a hand-rolled tracker instead of DeepSORT/ByteTrack?**
Those add their own re-identification networks — more weights, more RAM, more CPU, for a problem
that a ~100-line greedy IoU matcher solves adequately at the vehicle counts typical of traffic
footage. It's O(tracks × detections), which is negligible next to YOLO/OCR inference time.

**Why vote-based OCR confirmation instead of trusting one frame?**
A single OCR pass on a small, motion-blurred crop is unreliable, but the *same* misread rarely
recurs, while the correct reading does. Requiring `N` matching reads before logging (default 2)
meaningfully improves real-world accuracy for close to zero extra engineering complexity.

**Why is `clean_plate_text()` country-agnostic?**
It's deliberately a generic alphanumeric + length filter rather than a hard-coded regional format,
so the repo isn't silently wrong for a plate format not listed. If you know your deployment's
format in advance (e.g. many Pakistani plates run 3 letters + 3–4 digits), tighten the regex in
`utils.py` — the comment there shows exactly where. **Known limitation surfaced by our own test
suite:** a large, confidently-read watermark/text near the plate (e.g. a country or city name) can
occasionally win over the actual plate number under the generic filter if it happens to score
higher confidence — a case where a format-specific regex directly helps.

**Why immediate (not batched) CSV writes?**
Traffic logs are exactly the kind of data you don't want to lose to a crash or a killed process.
Unique-vehicle events are infrequent relative to per-frame rate, so per-event disk I/O is not a
bottleneck.

---

## ✅ Testing & Validation

This isn't "trust me" code — `tests/` ships with a real suite, runnable with plain `python`, no
`pytest` required:

```bash
python tests/test_core_logic.py               # utils, tracker, plate localizer, data logger
python tests/test_detector_and_ocr_mocked.py   # YOLO/EasyOCR post-processing & selection logic
python tests/test_pipeline_integration.py      # full pipeline, real tracker+logger, end-to-end
```

| Test file | What it proves |
|---|---|
| `test_core_logic.py` | IoU math, plate-text cleaning, missing-video error handling, tracker ID persistence + TTL pruning + max-track cap, plate localization against a synthetic plate image (IoU ≥ 0.3 vs. ground truth), CSV writing + LogID resumption across restarts |
| `test_detector_and_ocr_mocked.py` | Box-clipping/class-mapping logic against real `torch.Tensor` outputs; OCR confidence filtering, exception safety, and empty-crop short-circuiting |
| `test_pipeline_integration.py` | **The core requirement, proven end-to-end:** a single simulated vehicle tracked across 24 frames produces **exactly one** `traffic_log.csv` row — not 24 — while OCR is attempted only a handful of times, not once per frame |

> **Why detector/OCR tests mock the model boundary:** downloading real YOLOv8n / EasyOCR weights
> needs outbound internet access, which sandboxed CI/build environments often restrict. The tests
> mock at the model **output** boundary — using real `torch.Tensor` objects shaped exactly like
> YOLO's actual output — so all of *this project's* logic (box clipping, class mapping, confidence
> filtering, vote counting, CSV dedup) is genuinely exercised. The model weights themselves are a
> mature, independently-maintained artifact used by millions of deployments; on your machine, with
> normal internet access, `main.py` downloads and runs them for real on first launch.

---

## 🔮 Future Enhancements

- **Threaded/async video I/O** — overlap frame decoding with inference for a further FPS gain
- **ONNX export** (`yolov8n.onnx` via `model.export(format="onnx")`) — typically faster CPU inference than the native PyTorch path
- **Fine-tuned plate-detector model** — swap into `PlateLocalizer`'s strategy interface for higher recall on steep camera angles
- **Region-specific plate regex** — tighten `clean_plate_text()` in `utils.py` for your country's plate format
- **Multi-camera fan-in** — one `DataLogger`, multiple `VideoStream` + tracker pairs
- **Speed detection** — calculate vehicle speed from pixel movement across frames
- **Vehicle re-identification** — match the same vehicle across multiple cameras using visual features
- **Traffic congestion alerts** — detect and alert when vehicle density exceeds a threshold

---

---

## 🔔 Feature 4 — Email & SMS Alerts (`alerts.py`)

Automatically sends an email (and optional SMS) when a **blocklisted** plate is detected.

### Setup
**Step 1:** Enable Gmail App Password
1. Google Account → Security → 2-Step Verification → **App Passwords**
2. Select "Mail" → Generate → copy the 16-digit password

**Step 2:** Set environment variables (never hardcode credentials!)
```bash
# Windows
set ALERT_EMAIL=your_gmail@gmail.com
set ALERT_PASSWORD=xxxx xxxx xxxx xxxx
set ALERT_RECIPIENT=admin@yourorg.com

# Mac/Linux
export ALERT_EMAIL=your_gmail@gmail.com
export ALERT_PASSWORD="xxxx xxxx xxxx xxxx"
export ALERT_RECIPIENT=admin@yourorg.com
```

**Step 3:** Add plates to `blocked_plates.csv`
```csv
PlateNumber,Reason,AddedDate
ABC1234,Stolen vehicle,2026-01-01
XYZ999,Expired registration,2026-02-15
```



### Standalone test
```bash
python alerts.py
# Creates sample blocked_plates.csv and shows what an alert would contain
```

### Optional SMS (Twilio)
```bash
pip install twilio
# Free trial at https://console.twilio.com
set TWILIO_SID=ACxxxxxxxxxxxxxxxx
set TWILIO_TOKEN=your_auth_token
set TWILIO_FROM=+1234567890
set ALERT_PHONE=+923001234567
```

---

## 🗄️ Feature 5 — SQLite Database (`database.py`)

Replaces the flat CSV with a proper relational database — same interface, much more power.

### Why use this instead of CSV?
| Feature | CSV | SQLite |
|---|---|---|
| Query by plate | Slow (full scan) | Fast (`SELECT WHERE`) |
| Analytics | Manual | Built-in (`GROUP BY`, `AVG`) |
| Duplicate safety | Manual dedup | `UNIQUE` constraint |
| Scale | ~10k rows OK | Millions of rows |
| Export to CSV | IS the CSV | `db.export_to_csv()` |





### Standalone test
```bash
python database.py
# Runs full insert/query/export test with real data
```

---

## 🐳 Feature 11 — Docker Deployment (`Dockerfile` + `docker-compose.yml`)

Run the entire system in an isolated container — no "it works on my machine" problems.

### Prerequisites
Install Docker: https://docs.docker.com/get-docker/

### Quick start (single container)
```bash
# 1. Build the image
docker build -t anpr-pipeline .

# 2. Create a videos/ folder and put your video there
mkdir videos
cp your_video.mp4 videos/test_video.mp4

# 3. Run it
docker run \
  -v $(pwd)/videos:/data/input \
  -v $(pwd)/output:/data/output \
  anpr-pipeline
```

### Full stack (pipeline + API + dashboard together)
```bash
# Start everything with one command
docker-compose up

# Access:
#   API:       http://localhost:8000/docs
#   Dashboard: http://localhost:8501

# Stop everything
docker-compose down
```

### Custom video file
```bash
VIDEO_FILE=my_traffic.mp4 docker-compose up
```

### Rebuild after code changes
```bash
docker-compose up --build
```

---

## 🌐 Feature 13 — FastAPI REST Server (`api_server.py`)

Exposes the pipeline as a proper HTTP API — any web app, mobile app, or `curl` command can use it.

### Run the server
```bash
pip install fastapi uvicorn python-multipart
python api_server.py
```

Then open **http://localhost:8000/docs** — interactive Swagger UI, test every endpoint from your browser!

### Key Endpoints

| Method | URL | What it does |
|---|---|---|
| `POST` | `/process-video/` | Upload video → pipeline runs in background |
| `GET` | `/job/{job_id}` | Check pipeline job progress |
| `GET` | `/statistics/` | Live traffic stats (total, by type, confidence) |
| `GET` | `/detections/` | Recent detections list |
| `GET` | `/search/{plate}` | Search specific plate number |
| `GET` | `/download/csv/` | Download traffic_log.csv |
| `GET` | `/health/` | Server health check |

### Usage examples
```bash
# Upload a video and start processing
curl -X POST -F "file=@test_video.mp4" http://localhost:8000/process-video/
# Returns: {"job_id": "20260703_143205_123456", "status_url": "/job/..."}

# Poll for job completion
curl http://localhost:8000/job/20260703_143205_123456

# Get live statistics
curl http://localhost:8000/statistics/

# Search a specific plate
curl http://localhost:8000/search/ABC1234

# Download the CSV
curl http://localhost:8000/download/csv/ -o traffic_log.csv
```

### Custom host/port
```bash
python api_server.py --host 0.0.0.0 --port 9000
```

---

## 📊 Feature 14 — Streamlit Dashboard (`streamlit_app.py`)

A beautiful, interactive web dashboard — no frontend knowledge needed.

### Run the dashboard
```bash
pip install streamlit plotly
streamlit run streamlit_app.py
# Opens automatically at http://localhost:8501
```

### What you get

| Tab | Contents |
|---|---|
| 📊 **Overview** | KPI cards (total vehicles, today's count, avg confidence, most common type), pie chart, confidence histogram, hourly traffic bar chart, latest 5 detections |
| ▶️ **Run Pipeline** | Upload video, tune parameters (confidence, frame skip, YOLO size), run pipeline with live progress bar, download results |
| 🔍 **Search Plate** | Search any plate number, see all sightings + saved crop images |
| 📋 **Data Table** | Full traffic log with filter by type, confidence, plate; export filtered CSV |
| ℹ️ **About** | Architecture overview, tech stack table |

### Share with your team
```bash
# Accessible from other machines on the same network
streamlit run streamlit_app.py --server.address 0.0.0.0
# Access from any device: http://YOUR_IP:8501
```

---

## 📁 Project Structure

```
anpr_pipeline/
│
├── 🚀 CORE PIPELINE
│   ├── main.py                 # CLI entry point
│   ├── config.py               # ANPRConfig — every tunable in one place
│   ├── pipeline.py             # Orchestrator: frame loop, OCR gating, drawing
│   ├── video_stream.py         # Step 1 — video ingestion
│   ├── vehicle_detector.py     # Step 2 — YOLOv8n vehicle detection
│   ├── tracker.py              # Cross-frame vehicle identity (IoU tracker)
│   ├── plate_localizer.py      # Step 3 — OpenCV plate localization
│   ├── ocr_engine.py           # Step 4 — EasyOCR text recognition
│   ├── data_logger.py          # Step 5 — CSV logging + crop evidence
│   └── utils.py                # IoU math, text cleaning, drawing helpers
│
├── 🔔 EXTENSIONS
│   ├── alerts.py               # Feature 4  — Email + SMS alert system
│   ├── database.py             # Feature 5  — SQLite database (replaces CSV)
│   ├── Dockerfile              # Feature 11 — Docker container
│   ├── docker-compose.yml      # Feature 11 — Full stack orchestration
│   ├── api_server.py           # Feature 13 — FastAPI REST API
│   └── streamlit_app.py        # Feature 14 — Interactive web dashboard
│
├── 🧪 TESTS
│   └── tests/
│       ├── test_core_logic.py
│       ├── test_detector_and_ocr_mocked.py
│       └── test_pipeline_integration.py
│
└── 📄 CONFIG
    ├── requirements.txt        # All dependencies (core + extensions)
    ├── blocked_plates.csv      # Blocklist for alert system (auto-created)
    ├── .gitignore
    ├── LICENSE
    └── README.md
```

---

## 📄 License

Released under the [MIT License](LICENSE).
