import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from .detection import Detection, load_model
from .evaluation import Params, evaluation_function
from .file_upload import FileUploadError
from .report_test import embedded_data


def local_image_response():
    local_image_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "evaluation_test.py.jpg"))
    return [{
        "comment": "",
        "name": "evaluation_test.py.jpg",
        "size": os.path.getsize(local_image_path),
        "type": "image/jpeg",
        "url": f"file://{local_image_path}",
    }]


class TestEvaluationFunction(unittest.TestCase):
    """
    TestCase Class used to test the algorithm.
    ---
    Tests are used here to check that the algorithm written
    is working as it should.

    It's best practise to write these tests first to get a
    kind of 'specification' for how your algorithm should
    work, and you should run these tests before committing
    your code to AWS.

    Read the docs on how to use unittest here:
    https://docs.python.org/3/library/unittest.html

    Use evaluation_function() to check your algorithm works
    as it should.
    """
    def test_evaluation_lists_detections(self):
        params = Params(draw_images=False, debug=True)

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertIsInstance(result, dict)
        self.assertTrue(result["is_correct"])
        self.assertIn("### Photo 1: evaluation_test.py.jpg", result["feedback"])
        # The test photo shows the flow channel's main section on its own.
        self.assertIn("**1 part found**", result["feedback"])
        self.assertIn("**Main Section**: ", result["feedback"])

    def test_default_model_is_obb(self):
        # The default model predicts oriented (rotated) boxes, read from `res.obb`.
        self.assertEqual(load_model().task, "obb")

    def test_annotated_image_is_upright(self):
        # The test photo is stored as 4032x3024 with an EXIF tag rotating it
        # to portrait, so the boxes must be drawn on the rotated 3024x4032 image.
        uploaded = []

        def fake_upload(img, folder_name):
            uploaded.append(img)
            return "https://example.com/annotated.jpg"

        with patch("evaluation_function.evaluation.upload_image", fake_upload):
            result = evaluation_function(local_image_response(), "test_answer", Params()).to_dict()

        self.assertEqual(len(uploaded), 1)
        self.assertEqual(uploaded[0].size, (3024, 4032))
        self.assertIn("https://example.com/annotated.jpg", result["feedback"])

    def test_no_detections_reported(self):
        # A plain grey image contains nothing for the model to detect.
        with tempfile.TemporaryDirectory() as tmp_dir:
            blank_path = os.path.join(tmp_dir, "blank.png")
            Image.new("RGB", (640, 640), (128, 128, 128)).save(blank_path)
            response = [{"name": "blank.png", "url": f"file://{blank_path}"}]

            result = evaluation_function(response, "test_answer", Params(draw_images=False)).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("No parts found", result["feedback"])

    def test_unloadable_image_reported(self):
        response = [{"name": "missing.jpg", "url": "file://does/not/exist.jpg"}]

        result = evaluation_function(response, "test_answer", Params(draw_images=False)).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("Could not load image", result["feedback"])

    def test_non_image_file_reported(self):
        # Pillow can't identify this file, which is the path where Ultralytics
        # falls back to the HEIF plugin before giving up.
        with tempfile.TemporaryDirectory() as tmp_dir:
            text_path = os.path.join(tmp_dir, "notes.jpg")
            with open(text_path, "w") as f:
                f.write("not an image")
            response = [{"name": "notes.jpg", "url": f"file://{text_path}"}]

            result = evaluation_function(response, "test_answer", Params(draw_images=False)).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("Could not load image", result["feedback"])

    def test_no_response_returns_feedback_without_crashing(self):
        result = evaluation_function([], "test_answer", Params()).to_dict()

        self.assertIsInstance(result, dict)
        self.assertFalse(result["is_correct"])
        self.assertIn("feedback", result)
        self.assertIn("No Image Provided", result["feedback"])

    def test_allowed_classes_filters_and_reports_unmatched(self):
        params = Params(
            draw_images=False,
            debug=True,
            allowed_classes=["Pump", "not_a_real_class"],
        )

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        # Only the Main Section is in the photo, so restricting to Pump finds nothing.
        self.assertFalse(result["is_correct"])
        self.assertIn("No parts found", result["feedback"])
        # Unmatched names must be surfaced in the feedback so typos are easy to catch.
        self.assertIn("**Warning:** Class `not_a_real_class`", result["feedback"])

    def test_allowed_classes_is_case_insensitive(self):
        params = Params(draw_images=False, allowed_classes=["  main section "])

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertIn("**Main Section**: ", result["feedback"])
        self.assertNotIn("Warning", result["feedback"])

    def test_allowed_classes_accepts_single_name(self):
        # Restricting to Pump finds nothing, which proves the filter was applied.
        params = Params(draw_images=False, allowed_classes="Pump")

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("No parts found", result["feedback"])
        self.assertNotIn("Warning", result["feedback"])

    def test_allowed_classes_all_invalid_detects_everything_with_warning(self):
        params = Params(draw_images=False, allowed_classes=["not_a_real_class"])

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertIn("**Main Section**: ", result["feedback"])
        self.assertIn("all classes were detected", result["feedback"])

    def test_invalid_model_name_falls_back_to_default_with_warning(self):
        for model_name in ("missing.pt", "evaluation.py", "", 5):
            with self.subTest(model_name=model_name):
                params = Params(draw_images=False, model_name=model_name)

                result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

                self.assertTrue(result["is_correct"])
                self.assertIn("**Main Section**: ", result["feedback"])
                self.assertIn("**Warning:** Model", result["feedback"])

    def test_target_detected_is_correct(self):
        params = Params(draw_images=False, target="main section")

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertTrue(result["is_correct"])
        self.assertNotIn("Warning", result["feedback"])

    def test_target_not_detected_is_incorrect(self):
        # The photo contains the Main Section, but not the required Pump.
        params = Params(draw_images=False, target="Pump")

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("**Main Section**: ", result["feedback"])

    def test_invalid_target_is_incorrect_with_warning(self):
        params = Params(draw_images=False, target="not_a_real_class")

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertFalse(result["is_correct"])
        self.assertIn("**Warning:** Target class `not_a_real_class`", result["feedback"])

    def evaluate_with_report(self, response, **params):
        """Return the result and the one uploaded report."""
        uploads = []

        def fake_upload_file(data, filename, mime_type, folder="eduvision"):
            html = data.decode("utf-8")
            uploads.append({"html": html, "filename": filename, "mime_type": mime_type, "folder": folder})
            return f"https://example.com/{folder}/{filename}"

        params = Params(draw_images=False, html_report=True, **params)
        with patch("evaluation_function.evaluation.upload_file", fake_upload_file):
            result = evaluation_function(response, "test_answer", params).to_dict()
        self.assertEqual(len(uploads), 1)
        return result, uploads[0]

    def test_html_report_uploaded_and_linked(self):
        result, upload = self.evaluate_with_report(local_image_response(), target="Main Section")

        self.assertRegex(upload["filename"], r"^eduvision-report-\d{8}-\d{6}-[0-9a-f]{8}\.html$")
        self.assertEqual(upload["folder"], "eduvision/reports")
        self.assertEqual(upload["mime_type"], "text/html; charset=utf-8")
        self.assertIn(f"https://example.com/eduvision/reports/{upload['filename']}", result["feedback"])

        data = embedded_data(upload["html"])
        self.assertTrue(data["is_correct"])
        self.assertEqual(data["found_target"], "Main Section")
        photo = data["photos"][0]
        # The size is that of the upright photo, the coordinate system of the boxes.
        self.assertEqual(photo["size"], [3024, 4032])
        self.assertTrue(photo["src"].startswith("data:image/jpeg;base64,"))
        self.assertEqual([d["name"] for d in photo["detections"]], ["Main Section"])
        self.assertEqual(len(photo["detections"][0]["corners"]), 4)

    def test_html_report_does_not_give_away_a_missing_target(self):
        _, upload = self.evaluate_with_report(local_image_response(), target="Pump")

        self.assertFalse(embedded_data(upload["html"])["is_correct"])
        self.assertNotIn("Pump", upload["html"])

    def test_html_report_with_a_photo_that_cannot_be_opened(self):
        response = local_image_response() + [{"name": "missing.jpg", "url": "file://does/not/exist.jpg"}]

        result, upload = self.evaluate_with_report(response)

        self.assertTrue(result["is_correct"])
        self.assertEqual([p["src"] is None for p in embedded_data(upload["html"])["photos"]], [False, True])

    def test_html_report_off_by_default(self):
        fake_upload_file = MagicMock()

        with patch("evaluation_function.evaluation.upload_file", fake_upload_file):
            result = evaluation_function(local_image_response(), "test_answer", Params(draw_images=False)).to_dict()

        fake_upload_file.assert_not_called()
        self.assertNotIn("Interactive report", result["feedback"])

    def test_html_report_upload_failure_keeps_result(self):
        failing_upload = MagicMock(side_effect=FileUploadError("bucket says no"))
        params = Params(draw_images=False, html_report=True)

        with patch("evaluation_function.evaluation.upload_file", failing_upload):
            result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertTrue(result["is_correct"])
        self.assertIn("Interactive report upload failed", result["feedback"])
        # Storage error details are only shown with `debug`.
        self.assertNotIn("bucket says no", result["feedback"])

    def test_each_photo_is_followed_by_its_own_picture(self):
        response = [dict(item, name=name) for name in ("first.jpg", "second.jpg") for item in local_image_response()]
        urls = [f"https://example.com/{n}.jpg" for n in (1, 2)]
        with patch("evaluation_function.evaluation.detect", return_value=[]), \
                patch("evaluation_function.evaluation.upload_image", side_effect=urls):
            feedback = evaluation_function(response, None, Params()).to_dict()["feedback"]

        parts = ["### Photo 1: first.jpg", urls[0], "---", "### Photo 2: second.jpg", urls[1]]
        positions = [feedback.index(part) for part in parts]
        self.assertEqual(positions, sorted(positions))

    def test_debug_shows_settings_times_and_upload_errors(self):
        with patch("evaluation_function.evaluation.upload_image", MagicMock(side_effect=OSError("bucket says no"))):
            shown = evaluation_function(local_image_response(), None, Params(debug=True)).to_dict()["feedback"]
            hidden = evaluation_function(local_image_response(), None, Params()).to_dict()["feedback"]

        for text in ("### Debug", "`best.pt`", "| Detect |", "bucket says no"):
            self.assertIn(text, shown)
            self.assertNotIn(text, hidden)
        self.assertIn("Image upload failed", hidden)

    def test_colour_rules_can_be_switched_off(self):
        # Every detection is below the threshold; only the checks may keep one.
        weak = [([[10, 10], [60, 10], [60, 60], [10, 60]], 0.3, "Needle")]
        with patch("evaluation_function.detection._read_boxes", return_value=weak), \
                patch("evaluation_function.detection.colour_rules.apply", return_value=(weak, [(0, "kept")])) as apply:
            on = evaluation_function(local_image_response(), None, Params(draw_images=False)).to_dict()["feedback"]
            self.assertIn("(kept)", on)
            apply.reset_mock()
            evaluation_function(local_image_response(), None, Params(draw_images=False, colour_rules=False))
            apply.assert_not_called()

    def test_target_is_detected_even_if_not_in_allowed_classes(self):
        params = Params(draw_images=False, target="Main Section", allowed_classes=["Pump"])

        result = evaluation_function(local_image_response(), "test_answer", params).to_dict()

        self.assertTrue(result["is_correct"])
        self.assertIn("**Main Section**: ", result["feedback"])

    def test_same_parts_share_a_line_with_percentages(self):
        box = [[10, 10], [60, 10], [60, 60], [10, 60]]
        found = [Detection(box, 0.871, "O Ring"), Detection(box, 0.95, "Pump"), Detection(box, 0.93, "O Ring")]
        with patch("evaluation_function.evaluation.detect", return_value=found):
            feedback = evaluation_function(local_image_response(), None, Params(draw_images=False)).to_dict()["feedback"]

        self.assertIn("Found **3 parts** in **1 photo**", feedback)
        self.assertIn("**3 parts found**", feedback)
        self.assertLess(feedback.index("**Pump**: 95%"), feedback.index("**O Ring** \u00d72: 93%, 87%"))
