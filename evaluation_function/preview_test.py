import unittest
from unittest.mock import patch

from .preview import Params, preview_function


class TestPreviewFunction(unittest.TestCase):
    """
    TestCase Class used to test the algorithm.
    ---
    Tests are used here to check that the algorithm written
    is working as it should.

    It's best practice to write these tests first to get a
    kind of 'specification' for how your algorithm should
    work, and you should run these tests before committing
    your code to AWS.

    Read the docs on how to use unittest here:
    https://docs.python.org/3/library/unittest.html

    Use preview_function() to check your algorithm works
    as it should.
    """

    def test_preview(self):
        response, params = "A", Params()
        result = preview_function(response, params)

        self.assertIn("preview", result)
        self.assertIsNotNone(result["preview"])

    def test_preview_empty_without_preview_debug(self):
        result = preview_function([{"name": "a.jpg", "url": "https://example.com/a.jpg"}], Params())

        self.assertEqual(result["preview"], {})

    def test_preview_debug_marks_every_field(self):
        response = [{"name": "a.jpg", "url": "https://example.com/a.jpg"}]

        preview_function(response, Params())
        preview = preview_function(response, Params(preview_debug=True))["preview"]

        # The second preview on this instance, so the evaluation could see it was warm.
        self.assertIn("latex field, preview call 2", preview["latex"])
        self.assertIn("sympy field, preview call 2", preview["sympy"])
        self.assertIn("this is the feedback field, preview call 2", preview["feedback"])
        self.assertIn("Response: 1 item(s): a.jpg", preview["feedback"])
        self.assertIn("Request fields: not available", preview["feedback"])

    def test_preview_debug_never_fails(self):
        with patch("evaluation_function.preview.describe_call", side_effect=RuntimeError("boom")):
            preview = preview_function([], Params(preview_debug=True))["preview"]

        self.assertEqual(preview["feedback"], "preview_debug failed: RuntimeError")
