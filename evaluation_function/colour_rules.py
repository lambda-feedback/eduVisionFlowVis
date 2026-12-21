"""Colour and shape checks run after the FlowVis model, for parts it often mixes up.

The thresholds were set on the training labels only and tested on separate photos
(see "FlowVis training/raport_v5_skrypty/rules.py"). On 346 indoor test photos they
fixed about 1-2% of all parts without adding mistakes.

- Inlet without red: an Inlet Tube box with no red blob is relabelled Outlet Tube
  (the Inlet Tube has a red valve; 55 of 56 training tubes without red were Outlet).
- Long syringe: a syringe box at least 6 times longer than wide is Syringe 1mL
  (54 of 55 such training boxes were 1 mL).
- Needle with purple hub: a Needle found with confidence from 0.15 up to the
  threshold is kept when its box holds the purple hub colour.
- Cut-off box: a box that touches the edge of the photo needs 0.1 more confidence than
  the threshold. Unlike the others, this value was chosen on the indoor test photos (15
  false detections became 10) and confirmed on 131 outdoor ones (6 became 4). No
  correct part was lost on either. A Needle with a purple hub is kept at the edge too.

Blob sizes were measured on 4032 x 3024 photos and are scaled to the photo's size.
"""
import cv2
import numpy as np

INLET, OUTLET = "Inlet Tube", "Outlet Tube"
SYRINGE_1ML, SYRINGE_3ML = "Syringe 1mL", "Syringe 3mL"
NEEDLE = "Needle"
# Every name the checks use; models without them skip the checks.
CLASS_NAMES = {INLET, OUTLET, SYRINGE_1ML, SYRINGE_3ML, NEEDLE}

# Lowest confidence a Needle may have to be kept by the purple-hub check.
NEEDLE_MIN_CONF = 0.15

# OpenCV HSV ranges (hue 0-180).
RED = [((0, 150, 90), (6, 255, 255)), ((174, 150, 90), (180, 255, 255))]
PURPLE = [((125, 60, 60), (160, 255, 255))]

REFERENCE_SHORT_SIDE = 3024
RED_BLOB_MIN = 30          # pixels, at the reference size
PURPLE_BLOB_MIN = 30
PURPLE_SHARE_MIN = 0.01    # share of the box
SYRINGE_RATIO_MIN = 6.0
EDGE_EXTRA_CONF = 0.1
EDGE_MARGIN = 0.005         # share of the photo's width or height


def applies_to(class_names):
    """True if the model has every class the checks use."""
    return CLASS_NAMES <= set(class_names)


def _min_blob(pixels, image):
    scale = min(image.shape[:2]) / REFERENCE_SHORT_SIDE
    return max(3, pixels * scale * scale)


def touches_edge(corners, image):
    """True if the box reaches the edge of the photo."""
    h, w = image.shape[:2]
    share = np.asarray(corners, dtype=np.float64) / [w, h]
    return bool(share.min() < EDGE_MARGIN or share.max() > 1 - EDGE_MARGIN)


def colour_share(image, corners, ranges):
    """Share of the box in the colour ranges, and the size of the largest such blob in pixels."""
    h, w = image.shape[:2]
    pts = np.asarray(corners, dtype=np.float64)
    x0, y0 = np.clip(np.floor(pts.min(axis=0)).astype(int), 0, [w, h])
    x1, y1 = np.clip(np.floor(pts.max(axis=0)).astype(int) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.int32(pts - [x0, y0])], 1)
    inside = mask > 0
    if not inside.any():
        return 0.0, 0
    hsv = cv2.cvtColor(np.ascontiguousarray(image[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    hit = np.zeros(inside.shape, bool)
    for lo, hi in ranges:
        hit |= cv2.inRange(hsv, lo, hi) > 0
    hit &= inside
    n, _, stats, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8))
    biggest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    return float(hit.sum() / inside.sum()), biggest


def apply(image, detections, conf_threshold):
    """Fix the class names of `detections` and drop those below `conf_threshold`.

    `image` is an RGB array; each detection is (corners, confidence, class name) with
    corners in image pixels. Pass the detections found down to NEEDLE_MIN_CONF so the
    purple-hub check can keep weak Needles. Returns the new list and a list of
    (index in the returned list, what was changed).
    """
    out, notes = [], []
    for corners, conf, name in detections:
        note = None
        needed = conf_threshold + (EDGE_EXTRA_CONF if touches_edge(corners, image) else 0)
        weak = conf < needed
        if weak and (name != NEEDLE or conf < NEEDLE_MIN_CONF):
            continue
        pts = np.asarray(corners, dtype=np.float64)
        if weak:
            share, blob = colour_share(image, pts, PURPLE)
            if share < PURPLE_SHARE_MIN or blob < _min_blob(PURPLE_BLOB_MIN, image):
                continue
            note = "weak Needle kept: purple hub found"
        elif name == INLET:
            _, blob = colour_share(image, pts, RED)
            if blob < _min_blob(RED_BLOB_MIN, image):
                name, note = OUTLET, "Inlet Tube without a red valve, so Outlet Tube"
        elif name in (SYRINGE_1ML, SYRINGE_3ML):
            sides = sorted(
                [np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[1])]
            )
            if name == SYRINGE_3ML and sides[1] / max(sides[0], 1e-6) >= SYRINGE_RATIO_MIN:
                name, note = SYRINGE_1ML, "thin syringe, so Syringe 1mL"
        if note:
            notes.append((len(out), note))
        out.append((corners, conf, name))
    return out, notes
