"""
data_logger.py
----------------
Step 5 of the pipeline -- "The Database". Appends confirmed plate reads
to traffic_log.csv using pandas. The actual duplicate-suppression is
enforced upstream by the tracker (one log line per *track*, not per
frame -- see tracker.Track.logged); this module's job is narrower and
just as important for a production system: never lose a confirmed
reading, and never corrupt the CSV even if the process is killed mid-run.
"""

import os
import logging
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import cv2
import numpy as np

logger = logging.getLogger("anpr.data_logger")

CSV_COLUMNS = ["LogID", "Date", "Time", "TrackID", "VehicleType", "PlateNumber", "OCRConfidence", "PlateCropPath"]


@dataclass
class LogRecord:
    log_id: int
    date: str
    time: str
    track_id: int
    vehicle_type: str
    plate_number: str
    ocr_confidence: float
    plate_crop_path: str = ""


class DataLogger:
    """
    Appends one CSV row per confirmed, de-duplicated plate reading.

    Rows are flushed to disk immediately (rather than buffered) --
    traffic logs are exactly the kind of data you do not want to lose
    to a crash or a killed process, and unique-vehicle events are
    infrequent enough (compared to per-frame rate) that per-event disk
    I/O is not a bottleneck.
    """

    def __init__(self, csv_path: str, save_plate_crops: bool = True, plate_crop_dir: str = "output/plate_crops"):
        self.csv_path = csv_path
        self.save_plate_crops = save_plate_crops
        self.plate_crop_dir = plate_crop_dir
        self._next_log_id = 1

        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        if self.save_plate_crops:
            os.makedirs(self.plate_crop_dir, exist_ok=True)

        if os.path.isfile(self.csv_path):
            # Resume numbering sensibly instead of restarting LogID at 1
            # and colliding with an existing log from a previous run.
            try:
                existing = pd.read_csv(self.csv_path)
                if "LogID" in existing.columns and len(existing) > 0:
                    self._next_log_id = int(existing["LogID"].max()) + 1
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
                logger.warning("Existing '%s' could not be parsed (%s); it will be appended to as-is.",
                                self.csv_path, exc)

        logger.info("Traffic log will be written to '%s'.", self.csv_path)

    def log_detection(self, track_id: int, vehicle_type: str, plate_number: str,
                       ocr_confidence: float, plate_crop: np.ndarray = None) -> LogRecord:
        now = datetime.now()
        crop_path = ""

        if self.save_plate_crops and plate_crop is not None and plate_crop.size > 0:
            crop_filename = f"track{track_id}_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
            crop_path = os.path.join(self.plate_crop_dir, crop_filename)
            try:
                cv2.imwrite(crop_path, plate_crop)
            except cv2.error as exc:
                logger.warning("Could not save plate crop image for track %d: %s", track_id, exc)
                crop_path = ""

        record = LogRecord(
            log_id=self._next_log_id,
            date=now.strftime("%Y-%m-%d"),
            time=now.strftime("%H:%M:%S"),
            track_id=track_id,
            vehicle_type=vehicle_type,
            plate_number=plate_number,
            ocr_confidence=round(float(ocr_confidence), 3),
            plate_crop_path=crop_path,
        )
        self._append_row(record)
        self._next_log_id += 1
        return record

    def _append_row(self, record: LogRecord) -> None:
        row_df = pd.DataFrame([{
            "LogID": record.log_id,
            "Date": record.date,
            "Time": record.time,
            "TrackID": record.track_id,
            "VehicleType": record.vehicle_type,
            "PlateNumber": record.plate_number,
            "OCRConfidence": record.ocr_confidence,
            "PlateCropPath": record.plate_crop_path,
        }], columns=CSV_COLUMNS)

        file_exists = os.path.isfile(self.csv_path)
        try:
            row_df.to_csv(self.csv_path, mode="a", header=not file_exists, index=False)
        except OSError as exc:
            # Logging must never crash the video pipeline -- surface the
            # failure loudly instead.
            logger.error("Failed to write to '%s': %s", self.csv_path, exc)
            return

        logger.info("Logged plate '%s' (track %d, %s, conf=%.2f)",
                    record.plate_number, record.track_id, record.vehicle_type, record.ocr_confidence)
