from unittest.mock import patch

from PIL import Image

from .detection import Detection
from .drawing import class_colors, draw_detections, label_text


def test_every_class_keeps_its_own_colour():
    names = [f"class {i}" for i in range(20)]

    colors = class_colors(names)

    assert len(set(colors.values())) == 20
    assert colors == class_colors(reversed(names))


def test_box_is_drawn_on_a_copy():
    photo = Image.new("RGB", (400, 300), (0, 0, 0))
    box = Detection([[100, 100], [200, 100], [200, 200], [100, 200]], 0.9, "Pump")

    drawn = draw_detections(photo, [box], {"Pump": (250, 40, 10)})

    assert drawn.size == photo.size
    assert drawn.getpixel((200, 150)) == (250, 40, 10)
    assert photo.getextrema() == ((0, 0), (0, 0), (0, 0))


def test_labels_of_parts_side_by_side_do_not_cover_each_other():
    photo = Image.new("RGB", (600, 400), (128, 128, 128))
    # Three small parts close together, so the first choice for every label is the same spot.
    boxes = [
        Detection([[x, 200], [x + 20, 200], [x + 20, 220], [x, 220]], 0.9, "Downstream Port Covers")
        for x in (200, 215, 230)
    ]
    spots = []

    def record(self, xy, *args, **kwargs):
        spots.append(tuple(xy))

    with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle", record):
        draw_detections(photo, boxes, {"Downstream Port Covers": (240, 100, 230)})

    assert len(spots) == 3
    for i, a in enumerate(spots):
        for b in spots[i + 1:]:
            assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])


def test_label_shows_name_and_percent():
    assert label_text(Detection([], 0.876, "Pump")) == "Pump 88%"
