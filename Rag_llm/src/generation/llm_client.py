"""Local LLM client communicating with LM Studio / llama.cpp local server."""

import httpx
from typing import Dict, Any, Optional

DEFAULT_LM_STUDIO_URL = "http://localhost:1234/v1"

class LocalLLMClient:
    def __init__(self, base_url: str = DEFAULT_LM_STUDIO_URL, model_name: str = "fydp-stage2-bn", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    async def generate_completion(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1400) -> str:
        """Sends a completion request to the local OpenAI-compatible endpoint."""
        url = f"{self.base_url}/completions"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": ["### নির্দেশ:", "### ইনপুট:"]
        }
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["text"].strip()
