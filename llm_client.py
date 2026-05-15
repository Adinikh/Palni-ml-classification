import json
import os
import time
from typing import Any

import requests
from dotenv import load_dotenv


load_dotenv()


class LLMClientError(Exception):
    pass


class LLMClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.base_url = os.getenv(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
        )
        self.max_retries = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
        self.timeout_seconds = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"))

        if not self.api_key or self.api_key == "your_api_key_here":
            raise LLMClientError(
                "GEMINI_API_KEY is not set. Add it to your environment or a local .env file."
            )

    def ask_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": system_prompt,
                    }
                ]
            },
            "contents": [
                {
                    "parts": [
                        {
                            "text": user_prompt,
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        response = self._post_with_retries(url, headers, payload)

        try:
            data = response.json()
            parts = data["candidates"][0]["content"]["parts"]
            content = "".join(part.get("text", "") for part in parts)
            return json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMClientError("LLM returned an unexpected response format.") from exc

    def _post_with_retries(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> requests.Response:
        last_error: requests.RequestException | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if response.status_code in {429, 500, 502, 503, 504}:
                    response.raise_for_status()
                response.raise_for_status()
                return response
            except requests.HTTPError as exc:
                last_error = exc
                status_code = exc.response.status_code if exc.response is not None else None
                if status_code not in {429, 500, 502, 503, 504} or attempt == self.max_retries:
                    break
            except requests.RequestException as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break

            time.sleep(min(2 ** (attempt - 1), 4))

        if isinstance(last_error, requests.HTTPError):
            status_code = last_error.response.status_code if last_error.response is not None else None
            if status_code in {429, 500, 502, 503, 504}:
                raise LLMClientError(
                    "LLM request failed after retrying a temporary Gemini service issue. "
                    "Please try again in a few seconds."
                ) from last_error

        raise LLMClientError(f"LLM request failed: {last_error}") from last_error
