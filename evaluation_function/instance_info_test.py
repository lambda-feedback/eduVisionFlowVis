import os
import unittest
from unittest.mock import patch

from .instance_info import describe_call, instance_id, record_call


class TestInstanceInfo(unittest.TestCase):
    # conftest.py gives each test its own EDUVISION_INSTANCE_DIR.

    def test_instance_id_is_stable(self):
        first = instance_id()

        self.assertEqual(len(first), 8)
        self.assertEqual(instance_id(), first)

    def test_first_call_has_no_history(self):
        lines = describe_call(record_call("eval"))

        self.assertIn("This is the first call this process handled", lines)
        self.assertIn("Earlier on this instance: 0 previews, 0 evaluations", lines)

    def test_evaluation_sees_earlier_previews(self):
        record_call("preview")
        record_call("preview")

        info = record_call("eval")
        lines = describe_call(info)

        self.assertEqual(info.count("preview"), 2)
        self.assertIn("Earlier in this process: 2 previews, 0 evaluations", lines)
        self.assertTrue(any(line.startswith("Last preview on this instance:") for line in lines))

    def test_calls_from_other_processes_count_for_the_instance_only(self):
        with patch("evaluation_function.instance_info.os.getpid", return_value=os.getpid() + 1):
            record_call("preview")

        lines = describe_call(record_call("eval"))

        self.assertIn("This is the first call this process handled", lines)
        self.assertIn("Earlier on this instance: 1 preview, 0 evaluations", lines)

    def test_unwritable_folder_does_not_raise(self):
        with patch.dict(os.environ, {"EDUVISION_INSTANCE_DIR": os.path.join("does", "not", "exist")}):
            info = record_call("preview")

        self.assertEqual(info.instance, "unknown")


if __name__ == "__main__":
    unittest.main()
