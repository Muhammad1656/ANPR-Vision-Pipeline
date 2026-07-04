"""
utils.py
--------
Small, dependency-light helper functions shared across pipeline stages:
IoU geometry, consistent bounding-box drawing, and plate-text cleaning.
Keeping these here avoids duplicating logic between the detector, the
tracker, and the visualizer.
"""

import re
from typing import Tuple

import cv2
import numpy as np


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """
    Intersection-over-Union between two axis-aligned boxes in (x1, y1, x2, y2) form.

        IoU = area(A ∩ B) / area(A ∪ B)

    This is the standard metric for deciding whether two boxes detected on
    consecutive frames likely belong to the same physical object. We use it
    for lightweight multi-object tracking without pulling in a heavy
    tracking library (e.g. DeepSORT), which would be overkill on an 8GB
    CPU-only box.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def clean_plate_text(raw_text: str, min_len: int = 4, max_len: int = 12) -> str:
    """
    Normalizes raw OCR output into a plausible plate string:
      1. Uppercase everything (plates are conventionally upper-case).
      2. Strip every character that is not A-Z or 0-9 (removes EasyOCR's
         occasional stray punctuation, dashes picked up from shadows, etc.)
      3. Reject strings outside a plausible length window -- a single
         stray character or a 20-character misread is almost certainly
         noise, not a plate.

    Returns "" if the text does not look like a plausible plate, which
    downstream code treats as "no reading this attempt".

    NOTE: this is deliberately country-agnostic (generic alphanumeric).
    If you know your deployment's plate format in advance (e.g. Pakistani
    plates are usually 3 letters + 3-4 digits), tighten this with a
    dedicated regex, e.g. r'^[A-Z]{2,3}[0-9]{2,4}$', for fewer false positives.
    """
    if not raw_text:
        return ""
    upper = raw_text.upper()
    alnum_only = re.sub(r'[^A-Z0-9]', '', upper)
    if min_len <= len(alnum_only) <= max_len:
        return alnum_only
    return ""


def draw_label(frame: np.ndarray, text: str, origin: Tuple[int, int],
                bg_color: Tuple[int, int, int], text_color: Tuple[int, int, int] = (255, 255, 255),
                font_scale: float = 0.5, thickness: int = 1) -> None:
    """
    Draws a filled label banner with text, anchored so its BOTTOM-LEFT
    corner sits at `origin` -- used for vehicle-class tags and plate-text
    overlays. Keeping this in one place guarantees every label in the
    video feed looks visually consistent.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    top = max(y - text_h - baseline - 4, 0)
    cv2.rectangle(frame, (x, top), (x + text_w + 6, y), bg_color, thickness=-1)
    cv2.putText(frame, text, (x + 3, y - baseline - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)


def color_for_class(class_id: int) -> Tuple[int, int, int]:
    """Deterministic BGR color per COCO vehicle class id, for visual consistency across frames."""
    palette = {
        2: (60, 200, 60),    # Car -> green
        3: (60, 160, 255),   # Motorcycle -> orange
        5: (255, 140, 60),   # Bus -> blue-ish
        7: (60, 60, 220),    # Truck -> red
    }
    return palette.get(class_id, (200, 200, 200))
