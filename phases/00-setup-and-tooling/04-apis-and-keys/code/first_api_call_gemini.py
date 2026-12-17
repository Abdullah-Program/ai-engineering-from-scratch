import os
import json
import urllib.request

MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")


def call_with_sdk():
    try:
        from google import genai
    except ImportError:
        print("Install the SDK: uv pip install google-genai")
        return

    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL,
        contents="What is a neural network in one sentence?",
    )
    print(f"SDK response: {response.text}")
    print(
        f"Tokens used: {response.usage_metadata.prompt_token_count} in, "
        f"{response.usage_metadata.candidates_token_count} out"
    )


def call_raw_http():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY environment variable first")
        return

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = json.dumps({
        "contents": [{"parts": [{"text": "What is a neural network in one sentence?"}]}]
    }).encode()

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
        print(f"Raw HTTP response: {result['candidates'][0]['content']['parts'][0]['text']}")
        print(
            f"Tokens used: {result['usageMetadata']['promptTokenCount']} in, "
            f"{result['usageMetadata']['candidatesTokenCount']} out"
        )


if __name__ == "__main__":
    print("=== Gemini API Calls ===\n")
    print("1. Using the SDK:")
    call_with_sdk()
    print("\n2. Using raw HTTP:")
    call_raw_http()