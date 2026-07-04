"""
main.py
--------
CLI entry point for the ANPR pipeline. Wires command-line arguments into
an ANPRConfig, constructs the pipeline, and provides one final safety
net so the user always sees a clean, actionable error message instead
of a raw Python traceback.

Usage:
    python main.py --video test_video.mp4
    python main.py --video test_video.mp4 --no-display --save-video
    python main.py --video 0                       # webcam
"""

import argparse
import logging
import sys

from config import ANPRConfig
from pipeline import ANPRPipeline
from video_stream import VideoSourceError


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Production-grade CPU-only ANPR pipeline (YOLOv8n + OpenCV + EasyOCR)."
    )
    parser.add_argument("--video", type=str, default="test_video.mp4",
                         help="Path to input video file, or a webcam index like '0'. Default: test_video.mp4")
    parser.add_argument("--csv-out", type=str, default="traffic_log.csv",
                         help="Path to the output CSV log. Default: traffic_log.csv")
    parser.add_argument("--no-display", action="store_true",
                         help="Run headless (no cv2.imshow window) -- use on servers without a GUI.")
    parser.add_argument("--save-video", action="store_true",
                         help="Save an annotated copy of the video to output/annotated_output.mp4")
    parser.add_argument("--conf", type=float, default=0.45,
                         help="YOLO vehicle detection confidence threshold. Default: 0.45")
    parser.add_argument("--detect-every", type=int, default=2,
                         help="Run YOLO detection every Nth frame (frame skipping). Default: 2")
    parser.add_argument("--imgsz", type=int, default=480,
                         help="YOLO inference resolution (smaller = faster on CPU). Default: 480")
    parser.add_argument("--no-plate-crops", action="store_true",
                         help="Disable saving individual plate crop images to disk.")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG-level logging.")
    return parser


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    args = build_arg_parser().parse_args()
    configure_logging(args.verbose)
    logger = logging.getLogger("anpr.main")

    config = ANPRConfig(
        video_path=args.video,
        csv_output_path=args.csv_out,
        display_live=not args.no_display,
        save_output_video=args.save_video,
        vehicle_conf_threshold=args.conf,
        detection_frame_interval=max(1, args.detect_every),
        detection_input_size=args.imgsz,
        save_plate_crops=not args.no_plate_crops,
    )

    try:
        pipeline = ANPRPipeline(config)
        pipeline.run()
    except VideoSourceError as exc:
        logger.error("Video source problem: %s", exc)
        return 1
    except RuntimeError as exc:
        # Raised by VehicleDetector / OCREngine on model load failure.
        logger.error("Startup failure: %s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error -- pipeline stopped.")
        return 1

    logger.info("Traffic log written to '%s'.", config.csv_output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
