"""
pipeline.py
-------------
Orchestrates all five pipeline stages into the frame loop, and owns the
performance-critical decisions: which frames get a fresh YOLO pass,
which tracks get an OCR attempt this frame, and how results are drawn
back onto the video.
"""

import logging
import os
import time
from typing import List, Optional
from database import DatabaseLogger
import cv2
import numpy as np

from config import ANPRConfig
from video_stream import VideoStream, VideoSourceError
from vehicle_detector import VehicleDetector, Detection
from plate_localizer import PlateLocalizer
from ocr_engine import OCREngine
from tracker import VehicleTracker, Track
from data_logger import DataLogger
from utils import draw_label, color_for_class


from alerts import AlertSystem, AlertConfig

alert_system = AlertSystem(AlertConfig())

logger = logging.getLogger("anpr.pipeline")


class ANPRPipeline:
    def __init__(self, config: ANPRConfig):
        self.config = config

        # Fail fast on a bad video path/source BEFORE paying the cost of loading
        # YOLOv8n + EasyOCR (which can take several seconds, or trigger a weights
        # download on first run). Nothing is worse than waiting through a slow
        # model load only to discover the video path had a typo.
        VideoStream(config.video_path).open().release()

        self.detector = VehicleDetector(
            model_path=config.vehicle_model_path,
            conf_threshold=config.vehicle_conf_threshold,
            iou_threshold=config.vehicle_iou_threshold,
            input_size=config.detection_input_size,
            class_ids=config.vehicle_class_ids,
        )
        self.localizer = PlateLocalizer(
            min_aspect_ratio=config.plate_min_aspect_ratio,
            max_aspect_ratio=config.plate_max_aspect_ratio,
            min_area_ratio=config.plate_min_area_ratio,
            max_area_ratio=config.plate_max_area_ratio,
            padding=config.plate_roi_padding,
        )
        self.ocr = OCREngine(
            languages=config.ocr_languages,
            gpu=config.ocr_gpu,
            min_confidence=config.ocr_min_confidence,
        )
        self.tracker = VehicleTracker(
            iou_match_threshold=config.tracker_iou_match_threshold,
            track_ttl_frames=config.track_ttl_frames,
            max_active_tracks=config.max_active_tracks,
        )
        self.data_logger = DatabaseLogger(
            db_path=os.environ.get("DB_PATH", "anpr_traffic.db"),
            save_plate_crops=config.save_plate_crops,
            plate_crop_dir=config.plate_crop_dir,
        )

        self._video_writer: Optional[cv2.VideoWriter] = None
        self._last_detections: List[Detection] = []
        self._frame_idx = 0
        self._stats = {"frames_processed": 0, "unique_vehicles_logged": 0, "start_time": 0.0}

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        cfg = self.config
        self._stats["start_time"] = time.time()

        try:
            with VideoStream(cfg.video_path) as stream:
                if cfg.save_output_video:
                    self._video_writer = self._make_video_writer(stream)

                for frame in stream:
                    self._process_frame(frame)
                    self._frame_idx += 1
                    self._stats["frames_processed"] += 1

                    if cfg.display_live:
                        cv2.imshow("ANPR Pipeline", frame)
                        # waitKey(1) both drives the GUI event loop and lets 'q' interrupt cleanly.
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            logger.info("Quit key pressed -- stopping.")
                            break

                    if self._video_writer is not None:
                        self._video_writer.write(frame)

        except VideoSourceError as exc:
            logger.error(str(exc))
            raise
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C) -- shutting down cleanly.")
        finally:
            self._shutdown()

    def _make_video_writer(self, stream: VideoStream) -> cv2.VideoWriter:
        os.makedirs(os.path.dirname(self.config.output_video_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.config.output_video_path, fourcc, stream.fps,
                                  (stream.width, stream.height))
        logger.info("Annotated output video will be saved to '%s'.", self.config.output_video_path)
        return writer

    # ------------------------------------------------------------------
    # Per-frame logic
    # ------------------------------------------------------------------
    def _process_frame(self, frame: np.ndarray):
        cfg = self.config

        # --- Step 2: detect (with frame skipping) ---
        run_detection_this_frame = (self._frame_idx % cfg.detection_frame_interval == 0)
        if run_detection_this_frame:
            self._last_detections = self.detector.detect(frame)
        detections = self._last_detections

        # --- Tracker update (every frame, cheap) ---
        tracks = self.tracker.update(detections)

        # --- Steps 3+4: plate localization + OCR (gated per-track) ---
        for track in tracks.values():
            self._maybe_run_ocr(frame, track)

        # --- Drawing / overlay ---
        for track in tracks.values():
            self._draw_track(frame, track)

        self._draw_hud(frame)

    def _maybe_run_ocr(self, frame: np.ndarray, track: Track) -> None:
        cfg = self.config
        if track.logged or track.ocr_exhausted:
            return
        if track.frames_since_seen > 0:
            return  # don't waste an OCR attempt on a track that wasn't matched this frame
        if track.frames_since_last_ocr_attempt < cfg.ocr_frame_interval:
            return
        if track.ocr_attempts >= cfg.ocr_attempts_per_track:
            track.ocr_exhausted = True
            return

        candidate = self.localizer.locate(frame, track.box)
        text, confidence = ("", 0.0) if candidate is None else self.ocr.read_plate(
            candidate.crop, min_len=cfg.plate_text_min_len, max_len=cfg.plate_text_max_len
        )

        confirmed = track.record_ocr_attempt(text, cfg.ocr_confirmation_votes)
        if confirmed and not track.logged:
            plate_crop = candidate.crop if candidate is not None else None
            self.data_logger.log_detection(
                track_id=track.track_id,
                vehicle_type=track.class_name,
                plate_number=track.best_text,
                ocr_confidence=confidence,
                plate_crop=plate_crop,
            )
            track.logged = True
            self._stats["unique_vehicles_logged"] += 1

        # 🚨 Email / SMS Alert Trigger 
            alert_system.check_and_alert(
                plate_number=track.best_text,
                vehicle_type=track.class_name,
                ocr_confidence=confidence,
                plate_crop=plate_crop
            )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def _draw_track(self, frame: np.ndarray, track: Track) -> None:
        x1, y1, x2, y2 = track.box
        frame_h = frame.shape[0]
        color = color_for_class(track.class_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"#{track.track_id} {track.class_name}"
        draw_label(frame, label, (x1, max(y1, 18)), bg_color=color)

        if track.best_text:
            status = "LOGGED" if track.logged else "reading"
            plate_label = f"{track.best_text} ({status})"
            label_y = min(y2 + 20, frame_h - 5)
            draw_label(frame, plate_label, (x1, label_y), bg_color=(30, 30, 30))

    def _draw_hud(self, frame: np.ndarray) -> None:
        elapsed = max(time.time() - self._stats["start_time"], 1e-6)
        fps = self._stats["frames_processed"] / elapsed
        hud_text = (f"FPS: {fps:.1f} | Tracks: {len(self.tracker.tracks)} | "
                    f"Logged: {self._stats['unique_vehicles_logged']}")
        cv2.putText(frame, hud_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def _shutdown(self):
        if self._video_writer is not None:
            self._video_writer.release()
        cv2.destroyAllWindows()

        # 👇 YE 2 LINES LAZMI ADD KAR, YEHI DATABASE SE DATA DASHBOARD KO DENGI
        if hasattr(self.data_logger, 'export_to_csv'):
            self.data_logger.export_to_csv(self.config.csv_output_path)

        elapsed = time.time() - self._stats["start_time"]
        logger.info(
            "Pipeline stopped. Frames processed: %d | Unique vehicles logged: %d | Wall time: %.1fs",
            self._stats["frames_processed"], self._stats["unique_vehicles_logged"], elapsed
        )
