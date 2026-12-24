
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Check API key configuration
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("API Key not found.")

# Initialize OpenAI client
client = OpenAI()

model = os.getenv(
    "OPENAI_MODEL",
    "gpt-6-luna"
)

# Test API connection
response = client.responses.create(
    model=model,
    input=(
        "Introduce yourself as an AI quantitative "
        "research assistant for MNQ-Quant-AI "
        "in one sentence."
    ),
    reasoning={"effort": "low"},
    max_output_tokens=500,
    store=False
)

print("===== LLM CONNECTION TEST =====")

print("Model:", response.model)

print("\nResponse:")
print(response.output_text)

print("\nLLM connection test completed.")
