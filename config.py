"""
config.py
----------
Centralized configuration for the ANPR pipeline.

Keeping every tunable in a single dataclass makes the system easy to
retune for different hardware, camera angles, or plate formats without
touching pipeline logic. This mirrors how production CV systems separate
"policy" (thresholds, paths) from "mechanism" (algorithms).
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class ANPRConfig:
    # ---- Step 1: Video Ingestion ----
    video_path: str = "test_video.mp4"
    output_video_path: str = "output/annotated_output.mp4"
    save_output_video: bool = False
    display_live: bool = True          # cv2.imshow window; set False on headless servers

    # ---- Step 2: Vehicle Detection (YOLOv8n) ----
    vehicle_model_path: str = "yolov8n.pt"       # auto-downloaded by ultralytics on first run
    vehicle_conf_threshold: float = 0.45
    vehicle_iou_threshold: float = 0.5           # NMS IoU threshold inside YOLO
    detection_input_size: int = 480              # smaller than the 640 default -> faster on CPU
    # COCO class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
    vehicle_class_ids: Tuple[int, ...] = (2, 3, 5, 7)
    vehicle_class_names: Dict[int, str] = field(default_factory=lambda: {
        2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"
    })

    # ---- Hardware / performance tuning (i7-1355U, 8GB RAM target) ----
    detection_frame_interval: int = 2     # run YOLO every Nth frame; reuse boxes otherwise
    max_active_tracks: int = 40           # memory safety valve for very busy scenes
    track_ttl_frames: int = 30            # frames a track may go unseen before it's dropped

    # ---- Step 3: Plate Localization (OpenCV) ----
    plate_min_aspect_ratio: float = 2.0
    plate_max_aspect_ratio: float = 6.0
    plate_min_area_ratio: float = 0.01    # plate area / vehicle ROI area (lower bound)
    plate_max_area_ratio: float = 0.35    # plate area / vehicle ROI area (upper bound)
    plate_roi_padding: int = 4            # px padding added around the localized plate crop

    # ---- Step 4: OCR (EasyOCR) ----
    ocr_languages: Tuple[str, ...] = ("en",)
    ocr_gpu: bool = False                          # CPU-only environment
    ocr_min_confidence: float = 0.35
    ocr_attempts_per_track: int = 6                # give up after this many tries
    ocr_frame_interval: int = 4                    # OCR at most every Nth frame per track
    ocr_confirmation_votes: int = 2                # same reading needed this many times to "confirm"
    plate_text_min_len: int = 4
    plate_text_max_len: int = 12

    # ---- Step 5: Data Logging ----
    csv_output_path: str = "traffic_log.csv"
    save_plate_crops: bool = True
    plate_crop_dir: str = "output/plate_crops"

    # ---- Tracker ----
    tracker_iou_match_threshold: float = 0.3
