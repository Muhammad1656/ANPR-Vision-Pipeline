"""
ocr_engine.py
--------------
Step 4 of the pipeline -- "The Reader". Wraps EasyOCR with the
preprocessing and defensive error handling a production system needs
around a crop that might be tiny, blurry, or occasionally empty.
"""

import logging
from typing import Tuple

import cv2
import numpy as np
import easyocr

from utils import clean_plate_text

logger = logging.getLogger("anpr.ocr_engine")


class OCREngine:
    """
    EasyOCR wrapper specialized for small license-plate crops.

    Two deliberate design choices worth calling out:
      1. The EasyOCR `Reader` is constructed once (in __init__) and reused
         for every frame. Reader construction loads a detection + a
         recognition neural network into memory; doing that per-frame
         would be both extremely slow and would fragment memory on an
         8GB machine.
      2. Preprocessing upsamples small crops before OCR. EasyOCR's
         recognition network was trained on reasonably sized text
         regions; a 40x15px plate crop straight from a 720p frame is
         often too small for reliable character separation. We do NOT
         hard-binarize (black/white threshold) before handing the image
         to EasyOCR -- unlike classical OCR engines (Tesseract), EasyOCR's
         deep recognizer generally performs *worse* on harshly binarized
         input than on a contrast-enhanced grayscale image, because
         binarization can weld adjacent characters together or erase
         faint strokes.
    """

    def __init__(self, languages: Tuple[str, ...] = ("en",), gpu: bool = False,
                 min_confidence: float = 0.35):
        self.min_confidence = min_confidence
        logger.info("Loading EasyOCR reader (languages=%s, gpu=%s) -- this can take a few "
                    "seconds on first run while weights download...", languages, gpu)
        try:
            self.reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize EasyOCR reader. Check your internet connection "
                f"(first run downloads recognition weights) and that 'torch' installed "
                f"correctly for your platform. Original error: {exc}"
            ) from exc
        logger.info("EasyOCR ready.")

    def _preprocess(self, plate_crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if plate_crop.ndim == 3 else plate_crop

        # Upsample small crops -- interpolation target is a plate roughly
        # 220px wide, comfortably in EasyOCR's happy path (its recognizer
        # is a CRNN trained on text lines, not postage-stamp-sized crops).
        h, w = gray.shape[:2]
        target_w = 220
        if w < target_w:
            scale = target_w / float(w)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        # CLAHE (adaptive contrast) helps in the very common case of a
        # plate photographed in shadow or under harsh, uneven headlight glare.
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced

    def read_plate(self, plate_crop: np.ndarray, min_len: int = 4, max_len: int = 12) -> Tuple[str, float]:
        """
        Runs OCR on a plate crop and returns (cleaned_text, confidence).
        Returns ("", 0.0) whenever nothing plausible was read -- callers
        should treat that as "try again next attempt", not as a crash.
        """
        if plate_crop is None or plate_crop.size == 0:
            return "", 0.0

        try:
            processed = self._preprocess(plate_crop)
            results = self.reader.readtext(processed, detail=1, paragraph=False)
        except Exception as exc:
            # A malformed crop (degenerate shape, corrupted buffer, etc.)
            # should drop one OCR attempt, not take down the whole pipeline.
            logger.warning("EasyOCR raised an exception on a plate crop, skipping this attempt: %s", exc)
            return "", 0.0

        if not results:
            return "", 0.0

        # A plate crop can contain more than one detected text fragment
        # (e.g. a state/country name above the main plate number). We keep
        # the single highest-confidence fragment that also survives the
        # alphanumeric/length filter, rather than concatenating everything.
        best_text, best_conf = "", 0.0
        for _bbox, text, conf in results:
            if conf < self.min_confidence:
                continue
            cleaned = clean_plate_text(text, min_len=min_len, max_len=max_len)
            if cleaned and conf > best_conf:
                best_text, best_conf = cleaned, float(conf)

        return best_text, best_conf
