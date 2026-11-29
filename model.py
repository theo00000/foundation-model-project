import os
import time

from pathlib import Path
from dataclasses import dataclass, asdict

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors


# ==========================================
# Environment Configuration
# ==========================================

ENV_PATH = Path(__file__).resolve().parent / ".env"

load_dotenv(ENV_PATH, override=True)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")


# ==========================================
# Gemini Client
# ==========================================

client = genai.Client(
    api_key=API_KEY,
    vertexai=False
)


# ==========================================
# Inference Configuration
# ==========================================

@dataclass(frozen=True)
class InferenceConfig:
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 64
    max_output_tokens: int = 1024

    def __post_init__(self):
        if not 0 <= self.temperature <= 2:
            raise ValueError(
                "Temperature must be between 0 and 2"
            )

        if not 0 < self.top_p <= 1:
            raise ValueError(
                "Top-p must be greater than 0 and at most 1"
            )

        if self.top_k < 1:
            raise ValueError(
                "Top-k must be greater than 0"
            )

        if self.max_output_tokens < 1:
            raise ValueError(
                "Max output tokens must be greater than 0"
            )


DEFAULT_CONFIG = InferenceConfig()


# ==========================================
# Custom Error
# ==========================================

class EmptyResponseError(RuntimeError):
    pass


# ==========================================
# Core Inference
# ==========================================

def call_model(
    prompt: str,
    config: InferenceConfig = DEFAULT_CONFIG
) -> str:

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    generation_config = types.GenerateContentConfig(
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        max_output_tokens=config.max_output_tokens
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=generation_config
    )

    text = response.text

    if not text or not text.strip():
        raise EmptyResponseError(
            "Model returned an empty response"
        )

    return text


# ==========================================
# Measured Inference
# ==========================================

def run_inference(
    prompt: str,
    config: InferenceConfig = DEFAULT_CONFIG
) -> dict:

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    result = {
        "model": MODEL_NAME,
        "parameters": asdict(config),
        "response": None,
        "latency": None,
        "status": "success",
        "error": None
    }

    start = time.perf_counter()

    try:
        result["response"] = call_model(
            prompt=prompt,
            config=config
        )

    except errors.APIError as error:
        result["status"] = "failed"

        result["error"] = {
            "type": "API_ERROR",
            "code": error.code
        }

    except EmptyResponseError:
        result["status"] = "failed"

        result["error"] = {
            "type": "EMPTY_RESPONSE",
            "code": None
        }

    finally:
        result["latency"] = round(
            time.perf_counter() - start,
            6
        )

    return result

# ==========================================
# Public Experiment Interface
# ==========================================

def generate_response(
    query: str,
    prompt_type: str = "baseline",
    *,
    prompt: str,
    config: InferenceConfig = DEFAULT_CONFIG
) -> dict:

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if not prompt_type.strip():
        raise ValueError("Prompt type cannot be empty")

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    inference_result = run_inference(
        prompt=prompt,
        config=config
    )

    return {
        "query": query,
        "response": inference_result["response"],
        "latency": inference_result["latency"],
        "prompt_type": prompt_type,
        "model": inference_result["model"],
        "parameters": inference_result["parameters"],
        "status": inference_result["status"],
        "error": inference_result["error"],
        "prompt": prompt
    }

