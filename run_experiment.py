from model import generate_response, InferenceConfig

result = generate_response(
    query=query,
    prompt_type=prompt_type,
    prompt=prompt,
    config=InferenceConfig()
)

# Attach evaluation metadata after inference
result["id"] = item["id"]
result["category"] = item["category"]
result["expected_sentiment"] = item["expected_sentiment"]

results.append(result)