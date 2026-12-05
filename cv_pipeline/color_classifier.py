"""Secondary Vehicle Color Classifier (runs only on cropped bounding boxes).

Equivalent to DeepStream's Secondary Inference Engine (`SGIE`):
receives the cropped vehicle region from the primary detector/tracker
and classifies its dominant body color in HSV space.
"""

from collections import Counter
import cv2
import numpy as np


# HSV chromatic hue ranges in OpenCV (Hue: 0..179, Sat: 0..255, Val: 0..255)
CHROMATIC_COLORS = [
    ("red", (0, 10)),
    ("orange", (11, 22)),
    ("yellow", (23, 35)),
    ("green", (36, 85)),
    ("blue", (86, 132)),
    ("red", (165, 179)),
]


def classify_vehicle_color(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
    """Classify the color of a vehicle from its cropped bounding box.

    Args:
        frame: Full BGR video frame.
        bbox: Bounding box (x1, y1, x2, y2) in pixel coordinates.

    Returns:
        Predicted color name (e.g., 'white', 'black', 'silver', 'grey', 'red', 'blue', ...).
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Clamp coordinates to frame bounds
    x1 = max(0, min(x1, w_img - 1))
    x2 = max(x1 + 1, min(x2, w_img))
    y1 = max(0, min(y1, h_img - 1))
    y2 = max(y1 + 1, min(y2, h_img))

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "unknown"

    # Focus on the center 50% of the box to avoid road surface & background edges
    ch, cw = crop.shape[:2]
    cy1, cy2 = int(ch * 0.25), max(int(ch * 0.75), int(ch * 0.25) + 1)
    cx1, cx2 = int(cw * 0.25), max(int(cw * 0.75), int(cw * 0.25) + 1)
    center_crop = crop[cy1:cy2, cx1:cx2]

    # Resize small for fast CPU processing
    resized = cv2.resize(center_crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0].flatten()
    s = hsv[:, :, 1].flatten()
    v = hsv[:, :, 2].flatten()

    # Separate colorful (chromatic) pixels from neutral (black/grey/silver/white) pixels
    chromatic_mask = (s >= 55) & (v >= 45)
    chromatic_ratio = float(np.mean(chromatic_mask))

    if chromatic_ratio >= 0.22:
        chromatic_hues = h[chromatic_mask]
        votes = Counter()
        for hue_val in chromatic_hues:
            for color_name, (low, high) in CHROMATIC_COLORS:
                if low <= hue_val <= high:
                    votes[color_name] += 1
                    break
        if votes:
            # Distinguish dark red/brown when brightness is low
            top_color = votes.most_common(1)[0][0]
            if top_color in ("orange", "red") and float(np.median(v[chromatic_mask])) < 95:
                return "brown"
            return top_color

    # Neutral / Achromatic vehicles (black, grey, silver, white)
    median_v = float(np.median(v))
    if median_v < 58:
        return "black"
    if median_v < 130:
        return "grey"
    if median_v < 190:
        return "silver"
    return "white"
