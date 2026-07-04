"""
plate_localizer.py
--------------------
Step 3 of the pipeline -- "The Sniper". Given a vehicle's ROI, finds the
sub-region most likely to be a license plate using classical OpenCV
edge/contour analysis (Sobel gradient + morphological closing + contour
geometry filtering).

Why classical CV instead of a second YOLO model:
  - It ships fully self-contained -- no second .pt file to source, train,
    license-check, or keep in sync with a specific plate format.
  - It is extremely cheap (a few milliseconds per ROI on a CPU), which
    matters when it may run on several vehicles every frame.
  - Plates are a geometrically regular target (a bright, high
    horizontal-edge-density rectangle within a fairly narrow aspect-ratio
    band), which is exactly the regime where classical CV still competes
    well with a learned detector.

The class is written as a swappable strategy (`locate()` is the only
contract the rest of the pipeline depends on), so a fine-tuned YOLO
plate-detector could be dropped in later as an alternative implementation
without touching pipeline.py.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("anpr.plate_localizer")


@dataclass
class PlateCandidate:
    crop: np.ndarray                          # cropped plate image, in original frame's color space
    box_in_frame: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in original-frame coordinates
    score: float                               # higher = more plate-like


class PlateLocalizer:
    """
    OpenCV contour-based plate localizer.

    Pipeline for one vehicle ROI:
      1. Grayscale + bilateral filter -- denoise while preserving the
         sharp edges plates are made of (unlike Gaussian blur, bilateral
         filtering does not smear edges).
      2. Sobel(dx=1, dy=0) -- plates are dense with vertical strokes
         (character edges), so a vertical-gradient operator lights up
         the plate region far more than the rest of the vehicle body.
      3. Otsu threshold -- turns the gradient map into a binary mask
         without hand-picking a threshold value per lighting condition.
      4. Morphological close with a wide, short rectangular kernel --
         fuses the many thin character-edge blobs into one solid
         plate-shaped blob.
      5. Contour extraction + geometric filtering -- keep only contours
         whose bounding-rect aspect ratio and area (relative to the
         vehicle ROI) fall in the plausible range for a plate, and score
         the survivors so the single best candidate can be picked.
    """

    def __init__(self, min_aspect_ratio: float = 2.0, max_aspect_ratio: float = 6.0,
                 min_area_ratio: float = 0.01, max_area_ratio: float = 0.35,
                 padding: int = 4):
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.padding = padding

        # Wide/short kernel: plates are wider than they are tall, and this
        # shape is what lets morphological closing bridge the gaps between
        # individual character strokes into a single connected blob.
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))

    def locate(self, frame: np.ndarray, vehicle_box: Tuple[int, int, int, int]) -> Optional[PlateCandidate]:
        x1, y1, x2, y2 = vehicle_box
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

        sobel_x = cv2.Sobel(denoised, cv2.CV_16S, dx=1, dy=0, ksize=3)
        sobel_x = cv2.convertScaleAbs(sobel_x)

        _, binary = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._morph_kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        roi_area = roi.shape[0] * roi.shape[1]
        best_candidate: Optional[PlateCandidate] = None
        best_score = -1.0

        for contour in contours:
            rx, ry, rw, rh = cv2.boundingRect(contour)
            if rh == 0 or rw == 0:
                continue
            aspect_ratio = rw / float(rh)
            area_ratio = (rw * rh) / float(roi_area)

            if not (self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio):
                continue
            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue

            # Prefer candidates in the lower portion of the vehicle box
            # (plates are mounted low; the upper region is almost always
            # windshield/grille/headlights) and closer to an "ideal" ~3.5:1
            # plate ratio.
            vertical_position_score = ry / float(roi.shape[0])  # 0=top, 1=bottom -> higher is better
            ideal_ratio = 3.5
            ratio_score = 1.0 - min(abs(aspect_ratio - ideal_ratio) / ideal_ratio, 1.0)
            score = (0.6 * ratio_score) + (0.4 * vertical_position_score)

            if score > best_score:
                # Map back into full-frame coordinates and apply a small padding
                # so we don't clip plate edge characters.
                px1 = max(x1 + rx - self.padding, x1)
                py1 = max(y1 + ry - self.padding, y1)
                px2 = min(x1 + rx + rw + self.padding, x2)
                py2 = min(y1 + ry + rh + self.padding, y2)
                if px2 <= px1 or py2 <= py1:
                    continue
                crop = frame[py1:py2, px1:px2]
                if crop.size == 0:
                    continue
                best_score = score
                best_candidate = PlateCandidate(crop=crop, box_in_frame=(px1, py1, px2, py2), score=score)

        return best_candidate
