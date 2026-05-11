"""
LLM client: supports HuggingFace Inference API (free tier) and Ollama (local).

HuggingFace free tier has rate limits but no cost — good for dev.
Ollama is fully local, unlimited, but requires running a local server.

Switch via the LLM_PROVIDER env var.
"""

import json
from abc import ABC, abstractmethod
from functools import lru_cache

import requests
from loguru import logger

from app.config import settings


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        ...


class HuggingFaceClient(BaseLLMClient):
    """
    Uses HuggingFace's free serverless Inference API.

    Free tier limits: ~1000 requests/day, rate limited.
    Get your token at: https://huggingface.co/settings/tokens
    """

    def __init__(self, model: str, api_token: str):
        self.model = model
        self.api_url = f"https://api-inference.huggingface.co/models/{model}"
        self.headers = {"Authorization": f"Bearer {api_token}"}

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.1,
                "do_sample": True,
                "return_full_text": False,
            },
        }

        try:
            resp = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()

            if isinstance(data, list) and data:
                return data[0].get("generated_text", "").strip()
            elif isinstance(data, dict) and "error" in data:
                logger.warning(f"HF API error: {data['error']}")
                return f"[LLM Error: {data['error']}]"
            return str(data)

        except requests.exceptions.Timeout:
            return "[LLM Error: Request timed out. The model may be loading — try again.]"
        except Exception as e:
            logger.exception(f"HuggingFace API call failed: {e}")
            return f"[LLM Error: {str(e)}]"


class OllamaClient(BaseLLMClient):
    """
    Uses Ollama for fully local inference.

    Setup:
        brew install ollama
        ollama pull llama3
        ollama serve
    """

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()

        except Exception as e:
            logger.exception(f"Ollama call failed: {e}")
            return f"[LLM Error: {str(e)}]"


@lru_cache(maxsize=1)
def get_llm_client() -> BaseLLMClient:
    """Return a cached LLM client based on LLM_PROVIDER setting."""
    if settings.llm_provider == "ollama":
        logger.info(f"Using Ollama: {settings.ollama_model} @ {settings.ollama_base_url}")
        return OllamaClient(settings.ollama_base_url, settings.ollama_model)
    else:
        if not settings.hf_api_token:
            raise ValueError(
                "HF_API_TOKEN not set. Add it to .env or switch to LLM_PROVIDER=ollama"
            )
        logger.info(f"Using HuggingFace API: {settings.hf_llm_model}")
        return HuggingFaceClient(settings.hf_llm_model, settings.hf_api_token)
