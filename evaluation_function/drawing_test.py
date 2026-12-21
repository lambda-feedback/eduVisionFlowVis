from PIL import Image

from .detection import Detection
from .drawing import class_colors, draw_detections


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
