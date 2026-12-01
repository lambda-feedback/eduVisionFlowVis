import json
import unittest

import anyio
from lf_toolkit import StdioServer

from .evaluation import evaluation_function
from .evaluation_test import local_image_response
from .preview import preview_function
from .request_capture import capture_requests, current_request, request_debug_markdown


def call_through_server(payload, method="eval"):
    """Send `payload` as a JSON-RPC request, the way Shimmy does, and return the result."""
    server = StdioServer()
    server.eval(evaluation_function)
    server.preview(preview_function)
    capture_requests(server)
    # lf_toolkit's methods take the payload as their one positional argument.
    request = json.dumps({"jsonrpc": "2.0", "method": method, "params": [payload], "id": 1})
    return json.loads(anyio.run(server.dispatch, request))["result"]


def eval_through_server(payload):
    return call_through_server(payload, "eval")


class TestRequestCapture(unittest.TestCase):

    def test_debug_shows_fields_lf_toolkit_drops(self):
        payload = {
            "response": local_image_response(),
            "answer": None,
            "params": {"debug": True, "draw_images": False},
            "user": {"userId": "user-123", "type": "LEARNER"},
            "submission": {"submissionId": "sub-456"},
        }

        result = eval_through_server(payload)

        self.assertIn("**Not passed to the function by lf_toolkit:** `submission`, `user`", result["feedback"])
        self.assertIn('"userId": "user-123"', result["feedback"])
        self.assertIn('"submissionId": "sub-456"', result["feedback"])
        # Capturing the request must not change the evaluation itself.
        self.assertTrue(result["is_correct"])

    def test_request_hidden_without_debug(self):
        payload = {
            "response": local_image_response(),
            "answer": None,
            "params": {"draw_images": False},
            "user": {"userId": "user-123"},
        }

        result = eval_through_server(payload)

        self.assertNotIn("user-123", result["feedback"])

    def test_request_cleared_after_evaluation(self):
        eval_through_server({"response": [], "answer": None, "params": {}})

        self.assertIsNone(current_request())

    def test_called_directly_says_not_available(self):
        self.assertIn("Not available", request_debug_markdown(None))

    def test_long_values_are_shortened(self):
        request = {"response": [{"url": "x" * 2000}] * 15, "answer": None, "params": {}}

        text = request_debug_markdown(request)

        self.assertIn("... (2000 characters)", text)
        self.assertIn("... 5 more items", text)
        self.assertIn("**Not passed to the function by lf_toolkit:** none", text)

    def test_preview_debug_shows_fields_lf_toolkit_drops(self):
        payload = {
            "response": local_image_response(),
            "answer": "not passed to preview",
            "params": {"preview_debug": True},
            "preSubmissionFeedback": {"enabled": True},
        }

        result = call_through_server(payload, "preview")

        self.assertIn(
            "(not passed to preview_function: answer, preSubmissionFeedback)",
            result["preview"]["feedback"],
        )

    def test_evaluation_debug_sees_preview_on_same_instance(self):
        call_through_server({"response": local_image_response(), "params": {}}, "preview")

        result = eval_through_server({
            "response": local_image_response(),
            "answer": None,
            "params": {"debug": True, "draw_images": False},
        })

        self.assertIn("- Earlier on this instance: 1 preview, 0 evaluations", result["feedback"])
        self.assertIn("- Last preview on this instance:", result["feedback"])

    def test_backticks_cannot_end_the_code_block(self):
        text = request_debug_markdown({"params": {"note": "````"}})

        self.assertIn("`````json", text)


if __name__ == "__main__":
    unittest.main()
