import json

from pathlib import Path
from unittest.mock import patch

from model import generate_response, InferenceConfig


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data" / "input.json"


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    assert len(dataset) == 20
    assert len({item["id"] for item in dataset}) == 20

    required_fields = {
        "id",
        "category",
        "expected_sentiment",
        "query"
    }

    for item in dataset:
        assert required_fields.issubset(item.keys())
        assert item["query"].strip()
        assert item["expected_sentiment"] in {
            "positif", "negatif", "netral"
        }

    print("Dataset validation: PASSED")

    config = InferenceConfig()

    results = []

    with patch("model.call_model") as mock_model:

        mock_model.return_value = "SIMULATED RESPONSE"

        for item in dataset:

            for prompt_type in [
                "zero_shot",
                "few_shot",
                "role_cot"
            ]:

                # Placeholder prompt for integration testing
                prompt = (
                    "Analisis sentimen ulasan berikut:\n"
                    + item["query"]
                )

                result = generate_response(
                    query=item["query"],
                    prompt_type=prompt_type,
                    prompt=prompt,
                    config=config
                )

                result["id"] = item["id"]
                result["category"] = item["category"]
                result["expected_sentiment"] = (
                    item["expected_sentiment"]
                )

                results.append(result)

        assert mock_model.call_count == 60

    assert len(results) == 60

    assert all(
        result["status"] == "success"
        for result in results
    )

    json.dumps(results, ensure_ascii=False)

    print("Inference integration: PASSED")
    print("JSON serialization: PASSED")
    print("Total simulated experiments:", len(results))
    print("Real API requests: 0")
    print("\nIntegration dry run successful!")


if __name__ == "__main__":
    main()