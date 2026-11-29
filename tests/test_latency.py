
import unittest

from unittest.mock import patch
from model import run_inference, EmptyResponseError


class TestMeasuredInference(unittest.TestCase):

    @patch("model.call_model")
    def test_successful_inference(self, mock_call):

        mock_call.return_value = "Sentimen: Positif"

        result = run_inference("Test prompt")

        self.assertEqual(result["status"], "success")
        self.assertEqual(
            result["response"],
            "Sentimen: Positif"
        )
        self.assertIsNone(result["error"])
        self.assertGreaterEqual(result["latency"], 0)

    @patch("model.call_model")
    def test_empty_response(self, mock_call):

        mock_call.side_effect = EmptyResponseError(
            "Empty response"
        )

        result = run_inference("Test prompt")

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["response"])
        self.assertEqual(
            result["error"]["type"],
            "EMPTY_RESPONSE"
        )
        self.assertGreaterEqual(result["latency"], 0)

    def test_empty_prompt(self):

        with self.assertRaises(ValueError):
            run_inference("")


if __name__ == "__main__":
    unittest.main()
