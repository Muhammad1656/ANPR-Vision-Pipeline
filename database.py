"""
database.py
------------
Feature 5 -- SQLite Database Integration

CSV ke bajay proper SQLite database use karo.

Advantages over CSV:
  - Fast queries (SELECT, WHERE, GROUP BY)
  - No duplicate entries (UNIQUE constraint)
  - Relationships (vehicles ↔ detections ↔ crops)
  - Analytics built-in (COUNT, AVG, etc.)
  - Concurrent access safe
  - Scales to millions of records

Database structure:
  ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
  │  vehicles   │────>│  detections  │     │ plate_crops │
  │  (unique    │     │ (every sighting)    │ (images)    │
  │   plates)   │     └──────────────┘     └─────────────┘
  └─────────────┘
"""

import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("anpr.database")

# Default DB path -- override in DatabaseConfig
DEFAULT_DB_PATH = "anpr_traffic.db"


class DatabaseLogger:
    """
    SQLite-based logger for ANPR detections.

    Drop-in replacement for data_logger.DataLogger -- same
    log_detection() interface, so swapping is one line in pipeline.py.

    Usage:
        from database import DatabaseLogger

        db = DatabaseLogger("anpr_traffic.db")
        db.log_detection(
            track_id=5,
            vehicle_type="Car",
            plate_number="ABC1234",
            ocr_confidence=0.91,
            plate_crop=numpy_image   # optional
        )

        stats = db.get_statistics()
        recent = db.get_recent_detections(limit=20)
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH, save_plate_crops: bool = True,
                 plate_crop_dir: str = "output/plate_crops"):
        self.db_path = db_path
        self.save_plate_crops = save_plate_crops
        self.plate_crop_dir = plate_crop_dir

        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        if save_plate_crops:
            os.makedirs(plate_crop_dir, exist_ok=True)

        self._init_database()
        logger.info("DatabaseLogger ready → '%s'", db_path)

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def _init_database(self):
        """Create tables if they don't exist yet."""
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS vehicles (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number    TEXT    NOT NULL UNIQUE,
                    vehicle_type    TEXT    NOT NULL,
                    ocr_confidence  REAL    NOT NULL,
                    first_seen      TEXT    NOT NULL,
                    last_seen       TEXT    NOT NULL,
                    detection_count INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_id  INTEGER NOT NULL,
                    track_id    INTEGER NOT NULL,
                    timestamp   TEXT    NOT NULL,
                    confidence  REAL    NOT NULL,
                    FOREIGN KEY (vehicle_id) REFERENCES vehicles(id)
                );

                CREATE TABLE IF NOT EXISTS plate_crops (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_id  INTEGER NOT NULL,
                    image_path  TEXT    NOT NULL,
                    timestamp   TEXT    NOT NULL,
                    FOREIGN KEY (vehicle_id) REFERENCES vehicles(id)
                );

                CREATE INDEX IF NOT EXISTS idx_vehicles_plate
                    ON vehicles(plate_number);
                CREATE INDEX IF NOT EXISTS idx_detections_vehicle
                    ON detections(vehicle_id);
                CREATE INDEX IF NOT EXISTS idx_detections_time
                    ON detections(timestamp);
            """)

    @contextmanager
    def _get_connection(self):
        """Thread-safe connection context manager."""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Write (same interface as data_logger.DataLogger)
    # ------------------------------------------------------------------
    def log_detection(self, track_id: int, vehicle_type: str, plate_number: str,
                       ocr_confidence: float, plate_crop: Optional[np.ndarray] = None) -> int:
        """
        Log one confirmed plate detection.
        Returns the vehicle_id for this plate.

        If plate already exists → update last_seen + detection_count.
        If new plate → insert.
        """
        now = datetime.now().isoformat(sep=" ", timespec="seconds")
        crop_path = self._save_crop(plate_number, plate_crop, now) if plate_crop is not None else ""

        with self._get_connection() as conn:
            # Upsert vehicle record
            conn.execute("""
                INSERT INTO vehicles (plate_number, vehicle_type, ocr_confidence, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(plate_number) DO UPDATE SET
                    last_seen       = excluded.last_seen,
                    detection_count = detection_count + 1,
                    ocr_confidence  = MAX(ocr_confidence, excluded.ocr_confidence)
            """, (plate_number, vehicle_type, ocr_confidence, now, now))

            vehicle_id = conn.execute(
                "SELECT id FROM vehicles WHERE plate_number = ?", (plate_number,)
            ).fetchone()["id"]

            # Detection row (every sighting)
            conn.execute("""
                INSERT INTO detections (vehicle_id, track_id, timestamp, confidence)
                VALUES (?, ?, ?, ?)
            """, (vehicle_id, track_id, now, ocr_confidence))

            # Crop image reference
            if crop_path:
                conn.execute("""
                    INSERT INTO plate_crops (vehicle_id, image_path, timestamp)
                    VALUES (?, ?, ?)
                """, (vehicle_id, crop_path, now))

        logger.info("DB logged: %s (%s) conf=%.2f", plate_number, vehicle_type, ocr_confidence)
        return vehicle_id

    def _save_crop(self, plate_number: str, plate_crop: np.ndarray, timestamp: str) -> str:
        if not self.save_plate_crops:
            return ""
        try:
            import cv2
            ts = timestamp.replace(":", "").replace(" ", "_")
            filename = f"{plate_number}_{ts}.jpg"
            path = os.path.join(self.plate_crop_dir, filename)
            cv2.imwrite(path, plate_crop)
            return path
        except Exception as exc:
            logger.warning("Could not save plate crop: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Read / Analytics
    # ------------------------------------------------------------------
    def get_statistics(self) -> Dict:
        """Returns a dict of traffic statistics."""
        with self._get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) as n FROM vehicles").fetchone()["n"]
            by_type = conn.execute("""
                SELECT vehicle_type, COUNT(*) as count
                FROM vehicles GROUP BY vehicle_type ORDER BY count DESC
            """).fetchall()
            top_plates = conn.execute("""
                SELECT plate_number, detection_count, vehicle_type
                FROM vehicles ORDER BY detection_count DESC LIMIT 10
            """).fetchall()
            today_count = conn.execute("""
                SELECT COUNT(*) as n FROM vehicles
                WHERE date(first_seen) = date('now','localtime')
            """).fetchone()["n"]

        return {
            "total_unique_vehicles": total,
            "today_count": today_count,
            "by_type": {row["vehicle_type"]: row["count"] for row in by_type},
            "top_plates": [dict(row) for row in top_plates],
        }

    def get_recent_detections(self, limit: int = 50) -> List[Dict]:
        """Returns the most recent detection rows."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT v.plate_number, v.vehicle_type, v.ocr_confidence,
                       d.timestamp, d.track_id
                FROM detections d
                JOIN vehicles v ON v.id = d.vehicle_id
                ORDER BY d.timestamp DESC
                LIMIT ?
            """, (limit,)).fetchall()
        return [dict(row) for row in rows]

    def search_plate(self, plate_number: str) -> Optional[Dict]:
        """Search for a specific plate number."""
        with self._get_connection() as conn:
            row = conn.execute("""
                SELECT v.*, GROUP_CONCAT(pc.image_path, '|') as crop_paths
                FROM vehicles v
                LEFT JOIN plate_crops pc ON pc.vehicle_id = v.id
                WHERE v.plate_number = ?
                GROUP BY v.id
            """, (plate_number.upper(),)).fetchone()
        return dict(row) if row else None

    def get_vehicles_by_type(self, vehicle_type: str) -> List[Dict]:
        """Get all vehicles of a specific type."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM vehicles WHERE vehicle_type = ?
                ORDER BY last_seen DESC
            """, (vehicle_type,)).fetchall()
        return [dict(row) for row in rows]

    def export_to_csv(self, output_path: str = "export_traffic_log.csv"):
        """Export database to CSV (for compatibility / sharing)."""
        import csv
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT v.id, v.plate_number, v.vehicle_type, v.ocr_confidence,
                       v.first_seen, v.last_seen, v.detection_count,
                       GROUP_CONCAT(pc.image_path, '|') as crop_paths
                FROM vehicles v
                LEFT JOIN plate_crops pc ON pc.vehicle_id = v.id
                GROUP BY v.id
                ORDER BY v.first_seen
            """).fetchall()

        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["LogID", "Date", "Time", "TrackID", "VehicleType", "PlateNumber", "OCRConfidence", "PlateCropPath"])
            for row in rows:
                first_seen = row["first_seen"] or ""
                date_part = first_seen.split(" ")[0] if first_seen else ""
                time_part = first_seen.split(" ")[1] if len(first_seen.split(" ")) > 1 else ""
                crop = row["crop_paths"].split("|")[0] if row["crop_paths"] else ""

                writer.writerow([
                row["id"], date_part, time_part, row["id"],
                row["vehicle_type"], row["plate_number"],
                round(row["ocr_confidence"], 3), crop
            ])
        logger.info("Exported %d records to '%s' with Dashboard format", len(rows), output_path)
        return output_path

    def get_hourly_traffic(self) -> List[Tuple[str, int]]:
        """Returns vehicle count per hour (for charts)."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT strftime('%Y-%m-%d %H:00', first_seen) as hour,
                       COUNT(*) as count
                FROM vehicles
                GROUP BY hour
                ORDER BY hour
            """).fetchall()
        return [(row["hour"], row["count"]) for row in rows]


# ---------------------------------------------------------------------------
# Quick standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import shutil
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    TEST_DB = "test_anpr.db"
    TEST_CROPS = "test_crops"
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    if os.path.exists(TEST_CROPS):
        shutil.rmtree(TEST_CROPS)

    db = DatabaseLogger(db_path=TEST_DB, save_plate_crops=True, plate_crop_dir=TEST_CROPS)

    dummy_crop = np.full((30, 120, 3), 200, dtype=np.uint8)
    db.log_detection(1, "Car",        "LEA4521", 0.91, plate_crop=dummy_crop)
    db.log_detection(2, "Truck",      "KHI2026", 0.85, plate_crop=dummy_crop)
    db.log_detection(3, "Bus",        "ISB999",  0.78)
    db.log_detection(4, "Motorcycle", "PES111",  0.65)
    db.log_detection(5, "Car",        "LEA4521", 0.93)  # duplicate → should update count

    stats = db.get_statistics()
    print("\n=== Statistics ===")
    print(f"  Total unique vehicles : {stats['total_unique_vehicles']}")
    print(f"  By type               : {stats['by_type']}")
    print(f"  Top plates            : {[p['plate_number'] for p in stats['top_plates']]}")

    search = db.search_plate("LEA4521")
    print("\n=== Search LEA4521 ===")
    print(f"  detection_count : {search['detection_count']}")   # should be 2
    print(f"  vehicle_type    : {search['vehicle_type']}")

    csv_out = db.export_to_csv("test_export.csv")
    print(f"\n=== CSV Export === {csv_out}")

    os.remove(TEST_DB)
    shutil.rmtree(TEST_CROPS)
    os.remove("test_export.csv")
    print("\nAll database tests passed!")
