import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import errors

# Load environment variables
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path, override=True)

api_key = os.getenv("GEMINI_API_KEY", "").strip()
model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key or api_key == "your_api_key":
    raise ValueError("GEMINI_API_KEY is missing or invalid")

# Debug configuration safely
print("Environment file found:", env_path.exists())
print("API key loaded:", bool(api_key))
print("API key length:", len(api_key))
print("Model:", model)

client = genai.Client(
    api_key=api_key,
    vertexai=False
)

try:
    response = client.models.generate_content(
        model=model,
        contents="Apa yang dimaksud dengan analisis sentimen?"
    )

    print("\nConnection successful!")
    print("\nResponse:")
    print(response.text)

except errors.APIError as e:
    print("\nAPI Error:", e.code)
    print("Message:", e.message)