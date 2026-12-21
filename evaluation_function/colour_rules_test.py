import unittest

import cv2
import numpy as np

from . import colour_rules as R

GREY = (128, 128, 128)
RED = (220, 20, 20)
PURPLE = (130, 40, 180)


def photo(size=(3024, 4032)):
    image = np.zeros((*size, 3), np.uint8)
    image[:] = GREY
    return image


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class TestColourRules(unittest.TestCase):
    def test_applies_only_to_flowvis_classes(self):
        self.assertTrue(R.applies_to(["Needle", "Inlet Tube", "Outlet Tube", "Syringe 1mL", "Syringe 3mL", "Pump"]))
        self.assertFalse(R.applies_to(["person", "car"]))

    def test_inlet_without_red_becomes_outlet(self):
        out, notes = R.apply(photo(), [(box(100, 100, 600, 400), 0.9, R.INLET)], 0.5)
        self.assertEqual(out[0][2], R.OUTLET)
        self.assertEqual(len(notes), 1)

    def test_inlet_with_red_valve_stays(self):
        image = photo()
        cv2.rectangle(image, (300, 200), (330, 230), RED, -1)
        out, notes = R.apply(image, [(box(100, 100, 600, 400), 0.9, R.INLET)], 0.5)
        self.assertEqual(out[0][2], R.INLET)
        self.assertEqual(notes, [])

    def test_red_blob_size_scales_with_the_photo(self):
        # A 4 x 4 px red spot is too small on a full-size photo, but on a photo
        # 4 times smaller it stands for a 16 x 16 px valve.
        for size, expected in (((3024, 4032), R.OUTLET), ((756, 1008), R.INLET)):
            image = photo(size)
            cv2.rectangle(image, (75, 50), (78, 53), RED, -1)
            out, _ = R.apply(image, [(box(25, 25, 150, 100), 0.9, R.INLET)], 0.5)
            self.assertEqual(out[0][2], expected, size)

    def test_thin_syringe_is_1ml(self):
        out, notes = R.apply(photo(), [(box(100, 100, 1300, 300), 0.8, R.SYRINGE_3ML)], 0.5)
        self.assertEqual(out[0][2], R.SYRINGE_1ML)
        self.assertEqual(len(notes), 1)

    def test_wide_syringe_keeps_its_class(self):
        out, _ = R.apply(photo(), [(box(100, 100, 900, 300), 0.8, R.SYRINGE_3ML)], 0.5)
        self.assertEqual(out[0][2], R.SYRINGE_3ML)

    def test_weak_needle_with_purple_hub_is_kept(self):
        image = photo()
        cv2.rectangle(image, (200, 200), (260, 260), PURPLE, -1)
        out, notes = R.apply(image, [(box(100, 100, 900, 300), 0.3, R.NEEDLE)], 0.5)
        self.assertEqual(len(out), 1)
        self.assertEqual(notes[0][0], 0)

    def test_weak_needle_without_purple_is_dropped(self):
        out, _ = R.apply(photo(), [(box(100, 100, 900, 300), 0.3, R.NEEDLE)], 0.5)
        self.assertEqual(out, [])

    def test_very_weak_needle_is_dropped_even_with_purple(self):
        image = photo()
        cv2.rectangle(image, (200, 200), (260, 260), PURPLE, -1)
        out, _ = R.apply(image, [(box(100, 100, 900, 300), 0.1, R.NEEDLE)], 0.5)
        self.assertEqual(out, [])

    def test_other_weak_parts_are_dropped_before_any_check(self):
        out, _ = R.apply(photo(), [(box(100, 100, 600, 400), 0.3, R.INLET), (box(0, 0, 50, 50), 0.2, "Pump")], 0.5)
        self.assertEqual(out, [])

    def test_box_partly_outside_the_photo(self):
        out, _ = R.apply(photo((300, 400)), [(box(-50, -50, 100, 100), 0.9, R.INLET)], 0.5)
        self.assertEqual(out[0][2], R.OUTLET)

    def test_unsure_box_at_the_edge_is_dropped(self):
        at_edge, inside = box(0, 100, 600, 400), box(100, 100, 600, 400)
        found = [(at_edge, 0.55, "Pump"), (at_edge, 0.65, "Pump"), (inside, 0.55, "Pump")]
        out, notes = R.apply(photo(), found, 0.5)
        self.assertEqual(out, found[1:])
        self.assertEqual(notes, [])

    def test_unsure_needle_at_the_edge_is_kept_with_purple_hub(self):
        image = photo()
        cv2.rectangle(image, (200, 200), (260, 260), PURPLE, -1)
        needle = (box(0, 100, 900, 300), 0.55, R.NEEDLE)
        self.assertEqual(R.apply(image, [needle], 0.5)[0], [needle])
        self.assertEqual(R.apply(photo(), [needle], 0.5)[0], [])


if __name__ == "__main__":
    unittest.main()
