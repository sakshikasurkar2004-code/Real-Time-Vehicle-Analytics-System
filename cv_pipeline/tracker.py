"""SORT-style Multi-Object Tracker using IoU + linear velocity prediction.

Equivalent to DeepStream's `nvtracker` (NvDCF/SORT) stage:
assigns a persistent unique `vehicle_id` to each detected vehicle across frames
so that a vehicle is never counted more than once when crossing the line.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two arrays of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = boxes_a[:, None, :]  # (N, 1, 4)
    b = boxes_b[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])

    union_area = area_a + area_b - inter_area + 1e-6
    return inter_area / union_area


@dataclass
class Track:
    """Represents one tracked vehicle across consecutive frames."""

    track_id: int
    bbox: np.ndarray        # [x1, y1, x2, y2]
    confidence: float
    velocity: np.ndarray    # [dx, dy] smoothed center velocity
    hits: int = 1
    age: int = 0            # frames since last matched detection

    def predict(self) -> np.ndarray:
        """Predict next bounding box position using smoothed velocity."""
        dx, dy = self.velocity
        predicted = self.bbox.copy()
        predicted[0] += dx
        predicted[1] += dy
        predicted[2] += dx
        predicted[3] += dy
        self.bbox = predicted
        self.age += 1
        return self.bbox

    def update(self, new_bbox: np.ndarray, confidence: float) -> None:
        """Update track state with a matched detection."""
        old_cx = (self.bbox[0] + self.bbox[2]) / 2.0
        old_cy = (self.bbox[1] + self.bbox[3]) / 2.0
        new_cx = (new_bbox[0] + new_bbox[2]) / 2.0
        new_cy = (new_bbox[1] + new_bbox[3]) / 2.0

        instant_vel = np.array([new_cx - old_cx, new_cy - old_cy], dtype=np.float32)
        # Exponential smoothing avoids jittery velocity jumps
        self.velocity = 0.6 * self.velocity + 0.4 * instant_vel
        self.bbox = new_bbox.astype(np.float32)
        self.confidence = confidence
        self.hits += 1
        self.age = 0


class VehicleTracker:
    """SORT-style tracker assigning persistent IDs to vehicle detections."""

    def __init__(self, max_age: int = 15, min_hits: int = 2, iou_threshold: float = 0.25):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._tracks: List[Track] = []

    def update(self, detections: List[Tuple[int, int, int, int, float]]) -> List[Track]:
        """Match current frame detections to existing tracks and return active confirmed tracks.

        Args:
            detections: List of (x1, y1, x2, y2, confidence) tuples.

        Returns:
            List of active Track objects with hits >= min_hits (or early frame).
        """
        # Step 1: Predict new locations for all existing tracks
        predicted_boxes = []
        for track in self._tracks:
            predicted_boxes.append(track.predict())

        det_boxes = (
            np.array([d[:4] for d in detections], dtype=np.float32)
            if detections
            else np.empty((0, 4), dtype=np.float32)
        )
        trk_boxes = (
            np.array(predicted_boxes, dtype=np.float32)
            if predicted_boxes
            else np.empty((0, 4), dtype=np.float32)
        )

        # Step 2: Match detections to tracks using Hungarian assignment on IoU
        matched_det_indices = set()
        matched_trk_indices = set()

        if len(det_boxes) > 0 and len(trk_boxes) > 0:
            iou_matrix = compute_iou_matrix(det_boxes, trk_boxes)
            det_indices, trk_indices = linear_sum_assignment(-iou_matrix)

            for d_idx, t_idx in zip(det_indices, trk_indices):
                if iou_matrix[d_idx, t_idx] >= self.iou_threshold:
                    x1, y1, x2, y2, conf = detections[d_idx]
                    self._tracks[t_idx].update(np.array([x1, y1, x2, y2]), conf)
                    matched_det_indices.add(d_idx)
                    matched_trk_indices.add(t_idx)

        # Step 3: Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det_indices:
                x1, y1, x2, y2, conf = det
                new_track = Track(
                    track_id=self._next_id,
                    bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                    confidence=conf,
                    velocity=np.zeros(2, dtype=np.float32),
                )
                self._next_id += 1
                self._tracks.append(new_track)

        # Step 4: Remove stale tracks that have gone unseen for too long
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        # Return confirmed tracks that were updated in the current frame
        return [t for t in self._tracks if t.age == 0 and t.hits >= self.min_hits]
