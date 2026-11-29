import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = client.models.get(
    model=os.getenv("GEMINI_MODEL")
)

print("Model:", model.name)
print("Supported actions:", model.supported_actions)
print("Temperature:", model.temperature)
print("Top P:", model.top_p)
print("Top K:", model.top_k)
print("Input token limit:", model.input_token_limit)
print("Output token limit:", model.output_token_limit)