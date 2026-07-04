"""
api_server.py
--------------
Feature 13 -- FastAPI REST Server

ANPR pipeline ko ek proper HTTP API ke roop mein expose karta hai.
Koi bhi web/mobile app, or curl command, is se results le sakti hai.

Endpoints:
  POST /process-video/         → video upload karo, pipeline run hoga
  GET  /statistics/            → live traffic statistics
  GET  /detections/            → recent detections list
  GET  /search/{plate}/        → specific plate search karo
  GET  /download/csv/          → traffic_log.csv download karo
  GET  /download/video/        → annotated video download karo
  GET  /health/                → server health check
  GET  /docs                   → Auto-generated Swagger UI (interactive!)

Run locally:
  pip install fastapi uvicorn python-multipart
  python api_server.py

Then open:
  http://localhost:8000/docs   ← Swagger UI (test endpoints from browser!)
  http://localhost:8000/       ← API info page

Run with custom host/port:
  python api_server.py --host 0.0.0.0 --port 8000
"""

import argparse
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd
import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

# Paths -- can be overridden via environment variables (for Docker)
CSV_PATH = os.environ.get("CSV_PATH", "traffic_log.csv")
DB_PATH = os.environ.get("DB_PATH", "anpr_traffic.db")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "uploads")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

logger = logging.getLogger("anpr.api")

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ANPR Pipeline API",
    description=(
        "REST API for the Automatic Number Plate Recognition pipeline.\n\n"
        "Upload a video to run the full 5-stage pipeline (YOLOv8n → Tracker → "
        "Plate Localizer → EasyOCR → Logger), then query the results."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins (so Streamlit dashboard or any frontend can call this)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory job tracker
# ---------------------------------------------------------------------------
_pipeline_jobs: Dict[str, Dict] = {}   # {job_id: {status, message, ...}}
_job_lock = threading.Lock()


def _generate_job_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


# ---------------------------------------------------------------------------
# Background pipeline runner
# ---------------------------------------------------------------------------
def _run_pipeline_background(job_id: str, video_path: str,
                               csv_out: str, conf: float, detect_every: int, imgsz: int):
    """Runs in a background thread so POST /process-video/ returns immediately."""
    with _job_lock:
        _pipeline_jobs[job_id]["status"] = "running"

    try:
        # Import here so the server starts fast even if torch is slow to import
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from config import ANPRConfig
        from pipeline import ANPRPipeline

        config = ANPRConfig(
            video_path=video_path,
            csv_output_path=csv_out,
            display_live=False,
            save_output_video=True,
            output_video_path=os.path.join(OUTPUT_DIR, f"annotated_{job_id}.mp4"),
            vehicle_conf_threshold=conf,
            detection_frame_interval=detect_every,
            detection_input_size=imgsz,
            save_plate_crops=True,
            plate_crop_dir=os.path.join(OUTPUT_DIR, "plate_crops"),
        )
        pipeline = ANPRPipeline(config)
        pipeline.run()

        # Count results
        results_count = 0
        if os.path.isfile(csv_out):
            try:
                results_count = len(pd.read_csv(csv_out))
            except Exception:
                pass

        with _job_lock:
            _pipeline_jobs[job_id].update({
                "status": "completed",
                "message": f"Pipeline completed. {results_count} unique vehicles logged.",
                "csv_url": "/download/csv/",
                "video_url": f"/download/video/{job_id}",
                "results_count": results_count,
                "completed_at": datetime.now().isoformat(),
            })

    except Exception as exc:
        with _job_lock:
            _pipeline_jobs[job_id].update({
                "status": "failed",
                "message": str(exc),
            })
        logger.error("Pipeline job %s failed: %s", job_id, exc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, summary="API Info Page")
async def root():
    return """
    <html><body style="font-family:Arial;max-width:700px;margin:50px auto;color:#333;">
    <h1>🚗 ANPR Pipeline API</h1>
    <p>Production-grade Automatic Number Plate Recognition</p>
    <h3>Quick Links</h3>
    <ul>
      <li><a href="/docs">📖 Swagger UI (interactive docs)</a></li>
      <li><a href="/statistics/">📊 Traffic Statistics</a></li>
      <li><a href="/detections/">🔍 Recent Detections</a></li>
      <li><a href="/health/">❤️ Health Check</a></li>
    </ul>
    <h3>Quick Start</h3>
    <pre style="background:#f4f4f4;padding:15px;border-radius:5px;">
# Upload a video and start processing
curl -X POST -F "file=@test_video.mp4" http://localhost:8000/process-video/

# Check job status
curl http://localhost:8000/job/{job_id}

# Get statistics
curl http://localhost:8000/statistics/

# Search a specific plate
curl http://localhost:8000/search/ABC1234
    </pre>
    </body></html>
    """


@app.get("/health/", summary="Health Check")
async def health_check():
    """Check if the API server is running and dependencies are OK."""
    checks = {}
    try:
        import cv2
        checks["opencv"] = cv2.__version__
    except ImportError:
        checks["opencv"] = "NOT FOUND"

    try:
        import ultralytics
        checks["ultralytics"] = ultralytics.__version__
    except ImportError:
        checks["ultralytics"] = "NOT FOUND"

    csv_exists = os.path.isfile(CSV_PATH)
    checks["traffic_log_csv"] = "found" if csv_exists else "not yet created"

    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "dependencies": checks,
        "active_jobs": len(_pipeline_jobs),
    }


@app.post("/process-video/", summary="Upload video and run ANPR pipeline")
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="MP4/AVI/MOV traffic video"),
    conf: float = Query(0.45, ge=0.1, le=0.99, description="Vehicle detection confidence"),
    detect_every: int = Query(2, ge=1, le=10, description="Frame skip interval"),
    imgsz: int = Query(480, ge=160, le=1280, description="YOLO input resolution"),
):
    """
    Upload a video file and start the ANPR pipeline in the background.

    Returns a job_id immediately. Poll GET /job/{job_id} to check progress.

    Supported formats: .mp4, .avi, .mov, .mkv
    """
    # Validate file type
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(allowed)}"
        )

    # Save uploaded video
    job_id = _generate_job_id()
    video_path = os.path.join(UPLOAD_DIR, f"{job_id}{suffix}")
    csv_out = os.path.join(OUTPUT_DIR, f"traffic_log_{job_id}.csv")

    try:
        contents = await file.read()
        with open(video_path, "wb") as f:
            f.write(contents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File save failed: {exc}") from exc

    # Register job
    with _job_lock:
        _pipeline_jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "filename": file.filename,
            "video_path": video_path,
            "csv_out": csv_out,
            "started_at": datetime.now().isoformat(),
            "message": "Pipeline queued, starting now...",
        }

    # Run pipeline in background (non-blocking)
    background_tasks.add_task(
        _run_pipeline_background,
        job_id=job_id, video_path=video_path,
        csv_out=csv_out, conf=conf,
        detect_every=detect_every, imgsz=imgsz,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Pipeline started. Poll /job/{job_id} for progress.",
        "status_url": f"/job/{job_id}",
    }


@app.get("/job/{job_id}", summary="Check pipeline job status")
async def get_job_status(job_id: str):
    """Poll this endpoint after calling /process-video/ to check progress."""
    with _job_lock:
        job = _pipeline_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/statistics/", summary="Live traffic statistics")
async def get_statistics():
    """Returns real-time traffic statistics from traffic_log.csv."""
    if not os.path.isfile(CSV_PATH):
        return {
            "message": "No data yet. Run the pipeline first.",
            "total_vehicles": 0,
            "by_type": {},
            "today_count": 0,
        }
    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV read error: {exc}") from exc

    today = datetime.now().strftime("%Y-%m-%d")
    today_df = df[df["Date"] == today] if "Date" in df.columns else df

    return {
        "total_vehicles": int(len(df)),
        "today_count": int(len(today_df)),
        "by_type": df["VehicleType"].value_counts().to_dict() if "VehicleType" in df.columns else {},
        "avg_confidence": float(df["OCRConfidence"].mean()) if "OCRConfidence" in df.columns else 0.0,
        "last_updated": datetime.now().isoformat(),
    }


@app.get("/detections/", summary="Recent detections list")
async def get_detections(limit: int = Query(50, ge=1, le=500)):
    """Returns the most recent N detections from traffic_log.csv."""
    if not os.path.isfile(CSV_PATH):
        return {"detections": [], "message": "No data yet. Run the pipeline first."}
    try:
        df = pd.read_csv(CSV_PATH)
        recent = df.tail(limit).sort_values("LogID", ascending=False)
        return {"detections": recent.to_dict(orient="records"), "total": len(df)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/search/{plate_number}", summary="Search for a specific plate")
async def search_plate(plate_number: str):
    """
    Search the traffic log for a specific license plate number.
    Returns all sightings of that plate.
    """
    plate_upper = plate_number.upper().strip()
    if not os.path.isfile(CSV_PATH):
        raise HTTPException(status_code=404, detail="No traffic log found. Run the pipeline first.")
    try:
        df = pd.read_csv(CSV_PATH)
        matches = df[df["PlateNumber"] == plate_upper]
        if matches.empty:
            return {"plate": plate_upper, "found": False, "sightings": []}
        return {
            "plate": plate_upper,
            "found": True,
            "sightings": matches.to_dict(orient="records"),
            "total_sightings": len(matches),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/download/csv/", summary="Download traffic_log.csv")
async def download_csv():
    """Download the complete traffic log as a CSV file."""
    if not os.path.isfile(CSV_PATH):
        raise HTTPException(status_code=404, detail="No traffic_log.csv found. Run the pipeline first.")
    return FileResponse(
        CSV_PATH,
        media_type="text/csv",
        filename="traffic_log.csv",
        headers={"Content-Disposition": "attachment; filename=traffic_log.csv"},
    )


@app.get("/download/video/{job_id}", summary="Download annotated output video")
async def download_video(job_id: str):
    """Download the annotated output video for a completed pipeline job."""
    video_path = os.path.join(OUTPUT_DIR, f"annotated_{job_id}.mp4")
    if not os.path.isfile(video_path):
        raise HTTPException(
            status_code=404,
            detail=f"Annotated video not found for job '{job_id}'. "
                   "Make sure the job completed and --save-video was used."
        )
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"anpr_annotated_{job_id}.mp4",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="ANPR FastAPI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Hot-reload on code changes")
    args = parser.parse_args()

    print("\n🚗 ANPR API Server starting...")
    print(f"   URL     : http://{args.host}:{args.port}")
    print(f"   Docs    : http://{args.host}:{args.port}/docs")
    print(f"   CSV     : {CSV_PATH}")
    print("   Press Ctrl+C to stop\n")

    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
