"""Draw labelled boxes on a photo."""
import colorsys

import cv2
import numpy as np
from PIL import Image

FONT = cv2.FONT_HERSHEY_SIMPLEX
GOLDEN_RATIO = 0.618034


def class_colors(names):
    """Return a fixed RGB colour for each class name.

    The hues are spread by the golden ratio, so neighbours in the list differ
    clearly and a class has the same colour in every photo and every report.
    """
    colors = {}
    for i, name in enumerate(sorted(names)):
        rgb = colorsys.hls_to_rgb(i * GOLDEN_RATIO % 1, (0.55, 0.68)[i % 2], 0.85)
        colors[name] = tuple(round(255 * value) for value in rgb)
    return colors


def text_color(background):
    """Black or white, whichever is easier to read on `background` (RGB)."""
    r, g, b = background
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


def _label_layout(label, font_scale):
    thickness = max(1, round(font_scale * 2))
    (width, height), baseline = cv2.getTextSize(label, FONT, font_scale, thickness)
    return width, height, baseline, thickness, max(2, round(height * 0.3))


def draw_detections(photo, detections, colors):
    """Return a copy of the PIL image `photo` with a labelled box around each detection."""
    canvas = np.array(photo)
    h, w = canvas.shape[:2]

    # Sizes follow the photo's shorter side, so boxes and labels look the same on
    # a 640 px thumbnail and a 4032 px phone photo. Font scale 1 is about 22 px
    # tall, which makes a label roughly 2.5% of the shorter side.
    base_font_scale = max(0.4, min(h, w) / 900)
    box_thickness = max(2, round(min(h, w) / 400))

    for detection in detections:
        color = colors[detection.name]
        points = np.round(np.array(detection.corners)).astype(np.int32)
        cv2.polylines(canvas, [points.reshape(-1, 1, 2)], True, color, box_thickness, cv2.LINE_AA)

        # Shrink a label that would be wider than the photo.
        label = f"{detection.name}: {detection.confidence:.2f}"
        font_scale = base_font_scale
        tw, th, baseline, thickness, pad = _label_layout(label, font_scale)
        if tw + 2 * pad > w:
            font_scale *= w / (tw + 2 * pad)
            tw, th, baseline, thickness, pad = _label_layout(label, font_scale)
        label_w, label_h = tw + 2 * pad, th + baseline + 2 * pad

        # Above the box's highest corner if there is room, otherwise just inside
        # the box, and never past the edges of the photo.
        left, top = int(points[:, 0].min()), int(points[:, 1].min())
        x = max(0, min(left, w - label_w))
        y = top - label_h if top >= label_h else max(0, top)
        y = min(y, h - label_h)

        cv2.rectangle(canvas, (x, y), (x + label_w, y + label_h), color, -1)
        cv2.putText(canvas, label, (x + pad, y + pad + th), FONT, font_scale, text_color(color), thickness, cv2.LINE_AA)

    return Image.fromarray(canvas)
