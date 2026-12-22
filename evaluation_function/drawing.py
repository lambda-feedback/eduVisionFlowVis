"""Draw labelled boxes on a photo."""
import colorsys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def label_text(detection):
    return f"{detection.name} {detection.confidence:.0%}"


def _font(size):
    # Pillow's built-in scalable font, so the Docker image needs no font files.
    return ImageFont.load_default(size=max(10, round(size)))


def _overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, width) * max(0, height)


def _place(size, box, taken, photo_size):
    """Pick a spot for a label of `size` next to `box` that covers the fewest labels already placed.

    Tried in order: above the box, below it, then inside its top edge; each
    lined up with the box's left and then its right side. Always inside the photo.
    """
    (label_w, label_h), (w, h) = size, photo_size
    left, top, right, bottom = box
    gap = max(2, label_h // 8)
    spots = []
    for y in (top - label_h - gap, bottom + gap, top + gap):
        for x in (left, right - label_w):
            x = max(0, min(x, w - label_w))
            y = max(0, min(y, h - label_h))
            spots.append((x, y, x + label_w, y + label_h))
    return min(spots, key=lambda spot: sum(_overlap(spot, other) for other in taken))


def draw_detections(photo, detections, colors):
    """Return a copy of the PIL image `photo` with a labelled box around each detection."""
    canvas = np.array(photo)
    h, w = canvas.shape[:2]

    # Sizes follow the photo's shorter side, so boxes and labels look the same on
    # a 640 px thumbnail and a 4032 px phone photo.
    short_side = min(h, w)
    box_thickness = max(2, round(short_side / 400))
    outline = box_thickness + max(2, box_thickness // 2)

    corners = [np.round(np.array(d.corners)).astype(np.int32).reshape(-1, 1, 2) for d in detections]
    # A dark edge under every box keeps it visible on light and dark backgrounds.
    for points in corners:
        cv2.polylines(canvas, [points], True, (20, 20, 20), outline, cv2.LINE_AA)
    for detection, points in zip(detections, corners):
        cv2.polylines(canvas, [points], True, colors[detection.name], box_thickness, cv2.LINE_AA)

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    base_size = max(12, short_side / 45)
    taken = []
    # The surest detections get the best spots.
    order = sorted(range(len(detections)), key=lambda i: -detections[i].confidence)
    for i in order:
        detection, points = detections[i], corners[i].reshape(-1, 2)
        text = label_text(detection)
        font = _font(base_size)
        pad = round(base_size * 0.3)
        text_w = draw.textlength(text, font=font)
        if text_w + 2 * pad > w:  # shrink a label that would be wider than the photo
            font = _font(base_size * (w - 2 * pad) / text_w)
            text_w = draw.textlength(text, font=font)
        ascent, descent = font.getmetrics()
        label_w, label_h = round(text_w + 2 * pad), ascent + descent + pad

        box = (int(points[:, 0].min()), int(points[:, 1].min()), int(points[:, 0].max()), int(points[:, 1].max()))
        spot = _place((label_w, label_h), box, taken, (w, h))
        taken.append(spot)

        color = colors[detection.name]
        draw.rounded_rectangle(spot, radius=label_h // 3, fill=color, outline=(20, 20, 20), width=max(1, pad // 4))
        draw.text((spot[0] + pad, spot[1] + pad // 2), text, font=font, fill=text_color(color))

    return image
