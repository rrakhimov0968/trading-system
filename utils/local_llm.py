"""Local Ollama LLM client for zero-API-cost inference on Apple Silicon / local hosts."""
import logging
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    """Minimal HTTP client for a local Ollama server (http://localhost:11434)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:14b",
        timeout: float = 45.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def is_available(self, timeout: float = 2.0) -> bool:
        """Return True if the Ollama daemon is reachable and responsive."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self, timeout: float = 3.0) -> List[str]:
        """Return installed model names from Ollama."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            return [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        except Exception:
            return []

    def has_model(self, model: Optional[str] = None) -> bool:
        """Check if the configured model (or prefix) is installed locally."""
        target = (model or self.model).strip()
        if not target:
            return False
        installed = self.list_models()
        return any(name == target or name.startswith(f"{target}:") for name in installed)

    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 800,
        model: Optional[str] = None,
    ) -> str:
        """Run a non-streaming chat completion against the local Ollama server."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: Dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            body["format"] = "json"

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content", "")
        if not content:
            raise ValueError("Ollama returned an empty response")
        return content
