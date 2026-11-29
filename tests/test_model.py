
import unittest

from unittest.mock import patch
from google.genai import errors

from model import (
    InferenceConfig,
    EmptyResponseError,
    call_model,
    run_inference
)


class TestInferenceModule(unittest.TestCase):

    @patch("model.client")
    def test_parameter_forwarding(self, mock_client):

        mock_client.models.generate_content.return_value.text = (
            "Sentimen: Positif"
        )

        config = InferenceConfig(
            temperature=0.7,
            top_p=0.8,
            top_k=40,
            max_output_tokens=512
        )

        result = call_model(
            prompt="Analisis sentimen",
            config=config
        )

        request = (
            mock_client.models.generate_content
            .call_args.kwargs
        )

        sent_config = request["config"]

        self.assertEqual(sent_config.temperature, 0.7)
        self.assertEqual(sent_config.top_p, 0.8)
        self.assertEqual(sent_config.top_k, 40)
        self.assertEqual(sent_config.max_output_tokens, 512)

        self.assertEqual(
            request["contents"],
            "Analisis sentimen"
        )

        self.assertEqual(result, "Sentimen: Positif")


    @patch("model.client")
    def test_empty_model_response(self, mock_client):

        mock_client.models.generate_content.return_value.text = ""

        with self.assertRaises(EmptyResponseError):
            call_model("Test prompt")


    @patch("model.call_model")
    def test_api_rate_limit(self, mock_call):

        mock_call.side_effect = errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded",
                    "status": "RESOURCE_EXHAUSTED"
                }
            },
            None
        )

        result = run_inference("Test prompt")

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["response"])
        self.assertEqual(result["error"]["code"], 429)
        self.assertEqual(
            result["error"]["type"],
            "API_ERROR"
        )

        self.assertGreaterEqual(result["latency"], 0)


    @patch("model.call_model")
    def test_programming_error_is_not_hidden(self, mock_call):

        mock_call.side_effect = TypeError(
            "Unexpected programming error"
        )

        with self.assertRaises(TypeError):
            run_inference("Test prompt")


if __name__ == "__main__":
    unittest.main()
