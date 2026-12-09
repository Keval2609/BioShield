"""LLM client layer supporting local (Ollama) and cloud (Groq) providers."""

import logging
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import requests
from urllib3.util import Timeout

from src import config, tracing

logger = logging.getLogger("bioshield.llm")


class InferenceUnavailable(RuntimeError):
    """The API worker could not reach a healthy inference endpoint."""


class InferenceTransport:
    """One request budget on a worker-owned HTTP session."""

    def __init__(self, session: requests.Session, request_deadline: float):
        self.session = session
        self.request_deadline = request_deadline

    def post(self, url, *, timeout, **kwargs):
        deadline = min(self.request_deadline, time.monotonic() + 45)
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                response = self.session.post(
                    url, timeout=Timeout(total=min(timeout, remaining)), **kwargs
                )
            except requests.RequestException as exc:
                raise InferenceUnavailable("Inference service unavailable") from exc
            if time.monotonic() >= deadline:
                break
            if response.status_code not in (429, 502, 503):
                if response.status_code >= 500 or response.status_code in (401, 403):
                    raise InferenceUnavailable("Inference service unavailable")
                return response
            delay = retry_delay(response.headers.get("Retry-After", "1"))
            if attempt or delay + 1 >= deadline - time.monotonic():
                break
            time.sleep(delay)
        raise InferenceUnavailable("Inference service unavailable")


def retry_delay(value: str) -> float:
    try:
        return max(0, int(value))
    except (ValueError, TypeError):
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 1


class OllamaProvider:
    """Client for local Ollama inference via OpenAI-compatible REST endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 120,
    ):
        self.base_url = (base_url if base_url is not None else config.OLLAMA_BASE_URL).rstrip("/")
        self.model = model if model is not None else config.OLLAMA_MODEL
        self.timeout = timeout
        self.transport = requests

    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """Call Ollama model with chat messages list at given temperature."""
        endpoint = f"{self.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        try:
            response = self.transport.post(endpoint, json=payload, headers=headers, timeout=self.timeout)
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"Ollama endpoint timed out after {self.timeout}s at {endpoint}."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"Local Granite model is unavailable. Please start Ollama and ensure {self.model} is installed. Error: {exc}"
            ) from exc

        if response.status_code != 200:
            raise RuntimeError(f"Ollama API returned HTTP {response.status_code}: {response.text}")

        try:
            data = response.json()
            tracing.record_usage(data.get("usage"))
            choices = data.get("choices", [])
            if not choices:
                raise RuntimeError("No completion choices returned by Ollama endpoint.")
            content = choices[0].get("message", {}).get("content", "")
            return content.strip()
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Ollama response: {exc}") from exc


class GroqProvider:
    """Client for Groq Cloud API inference via OpenAI-compatible REST endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 45,
    ):
        self.api_key = api_key if api_key is not None else config.GROQ_API_KEY
        self.model = model if model is not None else config.GROQ_MODEL
        self.timeout = timeout
        self.transport = requests

    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """Call Groq API with chat messages list at given temperature."""
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Please configure GROQ_API_KEY in the API environment."
            )
        if not str(self.model).strip():
            raise ValueError(
                "GROQ_MODEL is not set. Please configure GROQ_MODEL in the API environment."
            )

        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        try:
            response = self.transport.post(endpoint, json=payload, headers=headers, timeout=self.timeout)
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"Groq endpoint timed out after {self.timeout}s at {endpoint}."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"Failed to reach Groq API endpoint at {endpoint}. Error: {exc}"
            ) from exc

        if response.status_code != 200:
            raise RuntimeError(f"Groq API returned HTTP {response.status_code}: {response.text}")

        try:
            data = response.json()
            tracing.record_usage(data.get("usage"))
            choices = data.get("choices", [])
            if not choices:
                raise RuntimeError("No completion choices returned by Groq endpoint.")
            content = choices[0].get("message", {}).get("content", "")
            return content.strip()
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Groq response: {exc}") from exc
