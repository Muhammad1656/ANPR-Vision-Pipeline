"""
vehicle_detector.py
--------------------
Step 2 of the pipeline -- "The Tracker" (detection stage; temporal
tracking across frames lives in tracker.py to keep single-responsibility
clean -- this class only knows about *one* frame at a time).

Wraps Ultralytics YOLOv8n and restricts detections to the four COCO
classes that represent road vehicles.
"""

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger("anpr.vehicle_detector")


@dataclass
class Detection:
    """One detected vehicle in one frame."""
    box: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in original-frame pixel coords
    confidence: float
    class_id: int
    class_name: str


class VehicleDetector:
    """
    Loads yolov8n once and runs vehicle-only inference per frame.

    Design notes for the CPU / 8GB RAM target:
      - `imgsz` is kept below the YOLO default of 640 (see config) --
        YOLO's compute scales roughly with the square of the input side
        length, so 480 vs 640 is a meaningful, low-risk speedup.
      - `classes=[...]` is passed straight into Ultralytics' predict call
        so class filtering happens *inside* the vectorized NMS step
        rather than in a slower Python loop afterward.
      - `verbose=False` avoids per-frame console spam that would otherwise
        dominate wall-clock time on a long video.
    """

    # COCO class indices for road vehicles.
    VEHICLE_CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

    def __init__(self, model_path: str, conf_threshold: float = 0.45,
                 iou_threshold: float = 0.5, input_size: int = 480,
                 class_ids: Tuple[int, ...] = (2, 3, 5, 7)):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.class_ids = list(class_ids)

        logger.info("Loading YOLOv8n weights from '%s' (CPU inference)...", model_path)
        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model from '{model_path}'. "
                f"If this is your first run, Ultralytics needs network access "
                f"to auto-download the pretrained weights. Original error: {exc}"
            ) from exc
        logger.info("YOLOv8n ready.")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Runs one forward pass and returns only vehicle detections above
        the configured confidence threshold.
        """
        results = self.model.predict(
            source=frame,
            imgsz=self.input_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.class_ids,
            device="cpu",
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        h, w = frame.shape[:2]
        for (x1, y1, x2, y2), conf, cls_id in zip(boxes_xyxy, confidences, class_ids):
            # Clip to frame bounds -- YOLO can occasionally return a box that
            # grazes the edge by a subpixel amount, which later breaks ROI slicing.
            x1c, y1c = max(0, int(x1)), max(0, int(y1))
            x2c, y2c = min(w, int(x2)), min(h, int(y2))
            if x2c <= x1c or y2c <= y1c:
                continue  # degenerate box, skip

            detections.append(Detection(
                box=(x1c, y1c, x2c, y2c),
                confidence=float(conf),
                class_id=int(cls_id),
                class_name=self.VEHICLE_CLASS_NAMES.get(int(cls_id), "Vehicle"),
            ))

        return detections
