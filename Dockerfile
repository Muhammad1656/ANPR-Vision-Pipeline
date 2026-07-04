# ============================================================================
# Dockerfile
# ============================================================================
# Production-grade CPU-only ANPR Pipeline container
#
# Build:
#   docker build -t anpr-pipeline .
#
# Run (basic):
#   docker run -v $(pwd)/videos:/data/input \
#              -v $(pwd)/output:/data/output \
#              anpr-pipeline
#
# Run with custom video name:
#   docker run -v $(pwd)/videos:/data/input \
#              -v $(pwd)/output:/data/output \
#              -e VIDEO_FILE=my_traffic.mp4  \
#              anpr-pipeline
#
# Run headless + save annotated video:
#   docker run -v $(pwd)/videos:/data/input \
#              -v $(pwd)/output:/data/output \
#              anpr-pipeline \
#              python main.py --video /data/input/test_video.mp4 \
#                             --no-display --save-video \
#                             --csv-out /data/output/traffic_log.csv
# ============================================================================

# ------ Base image ----------------------------------------------------------
# python:3.11-slim -- small base, no GPU drivers wasted (CPU-only target)
FROM python:3.11-slim

# Metadata
LABEL maintainer="Muhammad"
LABEL description="Production-grade CPU-only ANPR Pipeline"
LABEL version="1.0.0"

# ------ System dependencies -------------------------------------------------
# libsm6, libxext6, libxrender1 → required by OpenCV (headless still needs these)
# libglib2.0-0                   → required by some OpenCV backends
# curl                           → healthcheck helper
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsm6 \
        libxext6 \
        libxrender1 \
        libglib2.0-0 \
        libgl1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ------ Working directory ---------------------------------------------------
WORKDIR /app

# ------ Python dependencies -------------------------------------------------
# Copy requirements first (layer cache: only re-installs if requirements.txt changes)
COPY requirements.txt .

# CPU-only torch first (avoids pulling a ~2GB CUDA wheel by mistake),
# then everything else.
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# ------ Application code ----------------------------------------------------
COPY main.py config.py pipeline.py video_stream.py vehicle_detector.py \
     tracker.py plate_localizer.py ocr_engine.py data_logger.py utils.py ./

# Optional extension files (copy if they exist; || true = don't fail if absent)
COPY alerts.py database.py api_server.py streamlit_app.py blocked_plates.csv ./
# ------ Output directories --------------------------------------------------
# /data/input  → mount your video file(s) here
# /data/output → traffic_log.csv, annotated video, plate crops written here
RUN mkdir -p /data/input /data/output/plate_crops

# Pre-download YOLO weights at build time so first container run is instant.
# Comment this out if you want a smaller image and are OK with first-run download.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>/dev/null || true

# EasyOCR weights -- downloaded to /root/.EasyOCR on first use.
# Pre-download at build time:
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)" 2>/dev/null || true

# ------ Healthcheck ---------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import cv2, ultralytics, easyocr, pandas; print('OK')" || exit 1

# ------ Default command -----------------------------------------------------
# Override with your own `docker run ... python main.py --video /data/input/your_video.mp4`
CMD ["python", "main.py", \
     "--video",    "/data/input/test_video.mp4", \
     "--csv-out",  "/data/output/traffic_log.csv", \
     "--no-display", \
     "--save-video"]
