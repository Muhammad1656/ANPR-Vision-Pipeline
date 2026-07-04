"""
video_stream.py
----------------
Step 1 of the pipeline -- "The Eye". Wraps cv2.VideoCapture with the
error handling and metadata a production system needs: a missing file
should fail loudly and clearly, not crash three stages later with a
cryptic OpenCV error.
"""

import logging
import os
from typing import Optional

import cv2

logger = logging.getLogger("anpr.video_stream")


class VideoSourceError(Exception):
    """Raised when the configured video source cannot be opened or read."""
    pass


class VideoStream:
    """
    Thin, defensive wrapper around cv2.VideoCapture.

    Responsibilities:
      - Validate the video file exists and is openable before the pipeline
        starts (fail fast, with an actionable error message).
      - Expose frame-by-frame iteration via __iter__.
      - Report source FPS / resolution / frame count for downstream use
        (e.g. writing an output video at a matching frame rate).
      - Guarantee cv2.VideoCapture.release() is always called, even on
        exceptions, via context-manager support.
    """

    def __init__(self, source: str):
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None
        # A bare digit string (e.g. "0") is treated as a webcam index;
        # anything else is treated as a file path.
        self._is_file = not (isinstance(source, str) and source.isdigit())

    def open(self) -> "VideoStream":
        if self._is_file and not os.path.isfile(self.source):
            raise VideoSourceError(
                f"Video file not found: '{self.source}'. "
                f"Place your input video at this path, or pass --video <path> "
                f"(see README 'How to Run Locally')."
            )

        capture_target = self.source if self._is_file else int(self.source)
        self._cap = cv2.VideoCapture(capture_target)

        if not self._cap.isOpened():
            raise VideoSourceError(
                f"OpenCV could not open video source '{self.source}'. "
                f"The file may be corrupted, use an unsupported codec, or "
                f"the required codec backend may be missing on this system."
            )

        logger.info(
            "Opened video source '%s' | %dx%d @ %.2f FPS | %d frames",
            self.source, self.width, self.height, self.fps, self.frame_count
        )
        return self

    @property
    def fps(self) -> float:
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        # Some containers/codecs report 0 or NaN for FPS; fall back to a sane
        # default so downstream timestamp/video-writer math never breaks.
        return fps if fps and fps > 0 else 25.0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def frame_count(self) -> int:
        # Unreliable for live streams / some codecs; return -1 when unknown rather than 0.
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return count if count > 0 else -1

    def read(self):
        """Returns (success, frame). success=False signals end-of-stream."""
        if self._cap is None:
            raise VideoSourceError("read() called before open(). Use a `with VideoStream(...) as stream:` block.")
        return self._cap.read()

    def __iter__(self):
        if self._cap is None:
            raise VideoSourceError("Cannot iterate before open(). Use a `with` block.")
        while True:
            ok, frame = self._cap.read()
            if not ok:
                return
            yield frame

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False  # never suppress exceptions
