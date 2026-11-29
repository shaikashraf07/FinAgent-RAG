
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "qwen2.5:3b",
    "prompt": "Explain what a termination clause means in a financial contract in two sentences.",
    "stream": False,
    "options": {
        "num_predict": 100
    }
}

try:
    response = requests.post(url, json=payload, timeout=180)
    response.raise_for_status()

    result = response.json()

    print("Model:", result["model"])
    print("Response:", result["response"])

except requests.RequestException as error:
    print("Ollama connection error:", error)
