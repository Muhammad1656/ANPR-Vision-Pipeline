"""
tracker.py
-----------
A lightweight, dependency-free (beyond stdlib) multi-object tracker.

Ultralytics YOLO gives us detections *per frame*, with no memory of
"this is the same car I saw two frames ago". Without that memory we
cannot:
  (a) avoid re-running the expensive OCR step every single frame for
      a vehicle that is just sitting in traffic, and
  (b) avoid writing the same plate to the CSV 50 times while the
      vehicle crosses the frame.

Rather than pull in a heavy dependency (DeepSORT, ByteTrack, etc. --
all of which add their own re-identification networks), we use a
classic, well-understood technique: greedy IoU matching between this
frame's detections and the previous frame's tracked boxes. It is
O(n*m) for n existing tracks and m new detections, both small numbers
(a handful of vehicles) in typical traffic footage, so the cost is
negligible next to YOLO/OCR inference time.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from utils import compute_iou

logger = logging.getLogger("anpr.tracker")


@dataclass
class Track:
    track_id: int
    box: Tuple[int, int, int, int]
    class_id: int
    class_name: str
    frames_since_seen: int = 0
    total_frames_tracked: int = 0

    # OCR bookkeeping -- lives on the Track (not the OCR engine) because
    # confidence-through-consensus requires remembering past readings
    # *per vehicle*, and the track is the only object with vehicle identity.
    ocr_attempts: int = 0
    frames_since_last_ocr_attempt: int = 1_000_000  # large so the first attempt always fires
    text_votes: Counter = field(default_factory=Counter)
    best_text: str = ""
    logged: bool = False
    ocr_exhausted: bool = False

    def record_ocr_attempt(self, text: str, confirmation_votes_needed: int) -> bool:
        """
        Registers one OCR reading for this vehicle and returns True once
        the *same* cleaned reading has been seen `confirmation_votes_needed`
        times -- i.e. once we trust it enough to log it.

        This temporal-consensus trick matters a lot in practice: a single
        OCR pass on a small, motion-blurred plate crop is unreliable, but
        the same misread rarely happens twice in a row, while the correct
        reading tends to recur as the vehicle is tracked across frames.
        """
        self.ocr_attempts += 1
        self.frames_since_last_ocr_attempt = 0
        if not text:
            return False
        self.text_votes[text] += 1
        top_text, top_count = self.text_votes.most_common(1)[0]
        if top_count >= confirmation_votes_needed:
            self.best_text = top_text
            return True
        return False


class VehicleTracker:
    """Greedy IoU tracker producing stable IDs across frames."""

    def __init__(self, iou_match_threshold: float = 0.3, track_ttl_frames: int = 30,
                 max_active_tracks: int = 40):
        self.iou_match_threshold = iou_match_threshold
        self.track_ttl_frames = track_ttl_frames
        self.max_active_tracks = max_active_tracks
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: List) -> Dict[int, Track]:
        """
        Matches this frame's `Detection` objects (see vehicle_detector.py)
        against existing tracks via greedy IoU, ages out stale tracks, and
        spawns new tracks for unmatched detections.

        Returns the live track dict (track_id -> Track) after the update.
        """
        unmatched_detection_idxs = set(range(len(detections)))
        matched_track_ids = set()

        # Build every (track, detection) pair whose IoU clears the
        # threshold, sort best-first, then greedily assign. A full
        # Hungarian assignment would be more "optimal" but is unnecessary
        # overhead for the small object counts typical of traffic footage.
        candidate_pairs = []
        for track_id, track in self.tracks.items():
            for det_idx, det in enumerate(detections):
                iou = compute_iou(track.box, det.box)
                if iou >= self.iou_match_threshold:
                    candidate_pairs.append((iou, track_id, det_idx))
        candidate_pairs.sort(key=lambda p: p[0], reverse=True)

        for iou, track_id, det_idx in candidate_pairs:
            if track_id in matched_track_ids or det_idx not in unmatched_detection_idxs:
                continue
            det = detections[det_idx]
            track = self.tracks[track_id]
            track.box = det.box
            track.class_id = det.class_id
            track.class_name = det.class_name
            track.frames_since_seen = 0
            track.total_frames_tracked += 1
            matched_track_ids.add(track_id)
            unmatched_detection_idxs.discard(det_idx)

        # Age every track that wasn't matched this frame, and drop ones
        # that have been gone too long (keeps memory bounded on long videos).
        for track_id, track in list(self.tracks.items()):
            if track_id not in matched_track_ids:
                track.frames_since_seen += 1
                if track.frames_since_seen > self.track_ttl_frames:
                    del self.tracks[track_id]

        # Spawn new tracks for detections nothing matched, subject to a
        # hard cap so a pathological frame (e.g. a traffic jam) cannot
        # grow memory unboundedly.
        for det_idx in sorted(unmatched_detection_idxs):
            if len(self.tracks) >= self.max_active_tracks:
                logger.warning("Max active tracks (%d) reached; dropping new detections this frame.",
                                self.max_active_tracks)
                break
            det = detections[det_idx]
            new_track = Track(
                track_id=self._next_id,
                box=det.box,
                class_id=det.class_id,
                class_name=det.class_name,
                total_frames_tracked=1,
            )
            self.tracks[self._next_id] = new_track
            self._next_id += 1

        # Age the "since last OCR attempt" counter for everyone; the
        # pipeline resets it to 0 on the frame it actually attempts OCR.
        for track in self.tracks.values():
            track.frames_since_last_ocr_attempt += 1

        return self.tracks
