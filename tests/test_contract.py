import json
import unittest

from unittest.mock import patch
from model import generate_response


class TestOutputContract(unittest.TestCase):

    @patch("model.run_inference")
    def test_successful_contract(self, mock_inference):

        mock_inference.return_value = {
            "model": "gemini-3.5-flash-lite",
            "parameters": {
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": 64,
                "max_output_tokens": 1024
            },
            "response": "Sentimen: Positif",
            "latency": 1.25,
            "status": "success",
            "error": None
        }

        result = generate_response(
            query="Barangnya bagus.",
            prompt_type="zero_shot",
            prompt="Analisis sentimen: Barangnya bagus."
        )

        required_fields = {
            "query",
            "response",
            "latency",
            "prompt_type",
            "model",
            "parameters",
            "status",
            "error",
            "prompt"
        }

        self.assertEqual(
            set(result.keys()),
            required_fields
        )

        self.assertEqual(
            result["query"],
            "Barangnya bagus."
        )

        self.assertEqual(
            result["prompt_type"],
            "zero_shot"
        )

        self.assertEqual(result["status"], "success")

        self.assertIsInstance(
            result["latency"],
            float
        )

        # Verify JSON serialization
        json.dumps(result, ensure_ascii=False)

        mock_inference.assert_called_once()


    @patch("model.run_inference")
    def test_failed_inference_contract(self, mock_inference):

        mock_inference.return_value = {
            "model": "gemini-3.5-flash-lite",
            "parameters": {},
            "response": None,
            "latency": 0.5,
            "status": "failed",
            "error": {
                "type": "API_ERROR",
                "code": 429
            }
        }

        result = generate_response(
            query="Barang rusak.",
            prompt_type="zero_shot",
            prompt="Analisis sentimen: Barang rusak."
        )

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["response"])
        self.assertEqual(result["error"]["code"], 429)

        json.dumps(result)


    def test_empty_query(self):

        with self.assertRaises(ValueError):
            generate_response(
                query="",
                prompt_type="zero_shot",
                prompt="Test prompt"
            )


    def test_empty_prompt_type(self):

        with self.assertRaises(ValueError):
            generate_response(
                query="Barang bagus.",
                prompt_type="",
                prompt="Test prompt"
            )


    def test_empty_prompt(self):

        with self.assertRaises(ValueError):
            generate_response(
                query="Barang bagus.",
                prompt_type="zero_shot",
                prompt=""
            )


if __name__ == "__main__":
    unittest.main()
