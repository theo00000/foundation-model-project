# Foundation Model Project

## Inference Module

The inference module provides a reusable interface for conducting foundation model experiments on Indonesian e-commerce customer reviews.

### Foundation Model

- Provider: Google Gemini API
- Model: Gemini 3.5 Flash-Lite
- SDK: Google GenAI
- Language: Python 3.11

### Features

- Configurable inference parameters
- Immutable configuration using Python dataclasses
- End-to-end latency measurement
- API error handling
- Empty response detection
- JSON-compatible experiment output
- Raw model response preservation

### Installation

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

Create a `.env` file based on `.env.example` and provide a valid Gemini API key.

### Usage

```python
from model import generate_response, InferenceConfig

query = "Barangnya bagus, tetapi pengirimannya lama."

prompt = f"""
Analisis sentimen, kategori masalah utama,
dan ringkasan tindak lanjut dari ulasan berikut:

{query}
"""

config = InferenceConfig(
    temperature=0.2,
    top_p=0.95,
    top_k=64,
    max_output_tokens=1024
)

result = generate_response(
    query=query,
    prompt_type="zero_shot",
    prompt=prompt,
    config=config
)

print(result)
```

### Default Configuration

| Parameter | Value |
|---|---:|
| Temperature | 0.2 |
| Top-p | 0.95 |
| Top-k | 64 |
| Max output tokens | 1024 |

### Output Contract

The inference module returns the original query, raw model response, latency in seconds, prompt type, model name, inference parameters, execution status, error information, and the submitted prompt.

Failed API requests are recorded separately from successful model responses.

### Parameter Validation

Four inference configurations were successfully tested using a sarcastic Indonesian customer review. All configurations produced consistent negative sentiment classifications and identified seller service as the main complaint category.

These preliminary results demonstrate technical compatibility and do not establish statistical superiority of any configuration.

### Limitations

- Inference latency depends on network and provider conditions.
- Model output may vary between requests.
- Successful inference does not guarantee semantic correctness or format compliance.
- Transport-level failure handling and retry policies are not fully implemented.
- API availability and quota restrictions depend on the provider.