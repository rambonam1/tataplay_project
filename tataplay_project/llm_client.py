
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request with authentication and automatic retries."""

    live = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live:
        url = os.getenv("LLM_URL", "https://api.openai.com/v1/chat/completions")
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise RuntimeError("LLM_API_KEY is missing")
        post = requests.post
    else:
        url = mock_llm.URL
        key = os.getenv("LLM_API_KEY", "mock-key")
        post = mock_llm.post

    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):
        response = post(url, headers=headers, json=payload)

        if response.status_code == 200:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Warning: Response reached token limit.")
            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError("HTTP 429: Maximum retries exceeded")

        raise RuntimeError(
            f"HTTP {response.status_code}: {response.text}"
        )

    raise RuntimeError("Request failed")
