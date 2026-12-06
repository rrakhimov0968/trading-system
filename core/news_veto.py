"""Optional local-Ollama pre-trade headline risk veto (earnings, halts, M&A shocks)."""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import json
import logging

import requests

from config.settings import AppConfig
from utils.local_llm import OllamaClient

logger = logging.getLogger(__name__)


@dataclass
class NewsVetoResult:
    veto: bool
    event_type: str = "none"
    reason: str = ""
    headlines_checked: int = 0


class NewsVetoChecker:
    """
    Fetches recent Alpaca headlines for a symbol and asks a local Ollama model
    whether a binary event (earnings shock, M&A, regulatory halt, bankruptcy)
    makes entering a new long position unsafe.

    Only runs when ENABLE_NEWS_VETO=true. An unavailable required input blocks entries.
    """

    ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"

    def __init__(self, config: AppConfig, ollama_client: Optional[OllamaClient] = None):
        self.config = config
        if ollama_client is not None:
            self.ollama = ollama_client
        else:
            ollama_cfg = getattr(config, "ollama", None)
            self.ollama = OllamaClient(
                base_url=(ollama_cfg.base_url if ollama_cfg else None) or "http://localhost:11434",
                model=(ollama_cfg.model if ollama_cfg else None) or "qwen2.5:14b",
                timeout=20.0,
            )

    def fetch_recent_headlines(self, symbol: str, limit: int = 5) -> Optional[List[str]]:
        alpaca_cfg = getattr(self.config, "alpaca", None)
        if not alpaca_cfg or not alpaca_cfg.api_key or not alpaca_cfg.secret_key:
            return None
        try:
            resp = requests.get(
                self.ALPACA_NEWS_URL,
                params={"symbols": symbol.upper(), "limit": limit},
                headers={
                    "APCA-API-KEY-ID": alpaca_cfg.api_key,
                    "APCA-API-SECRET-KEY": alpaca_cfg.secret_key,
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            articles = resp.json().get("news", []) or []
            return [a.get("headline", "").strip() for a in articles if a.get("headline")]
        except Exception as e:
            logger.debug(f"Could not fetch Alpaca news for {symbol}: {e}")
            return None

    def check(self, symbol: str) -> NewsVetoResult:
        headlines = self.fetch_recent_headlines(symbol)
        if headlines is None:
            return NewsVetoResult(veto=True, reason="Headline feed unavailable")
        if not headlines:
            return NewsVetoResult(veto=False, reason="No recent headlines", headlines_checked=0)

        if not self.ollama.is_available():
            logger.debug(f"Ollama unavailable; blocking entry for {symbol}")
            return NewsVetoResult(
                veto=True,
                reason="Local Ollama unavailable",
                headlines_checked=len(headlines),
            )

        bullet_list = "\n".join(f"- {h}" for h in headlines)
        prompt = (
            f"Recent headlines for {symbol}:\n{bullet_list}\n\n"
            "Does ANY headline indicate an active high-risk binary event that makes opening a new "
            "long equity position unsafe right now (earnings release within 24h, SEC/trading halt, "
            "bankruptcy/delisting, buyout/merger lock, or sudden fraud/litigation shock)?\n"
            'Respond ONLY in JSON: {"veto": true|false, "event_type": "earnings|merger|halt|litigation|none", "reason": "short string"}'
        )

        try:
            raw = self.ollama.chat(
                prompt=prompt,
                system="You are a conservative risk filter. Return valid JSON only.",
                json_mode=True,
                temperature=0.0,
                max_tokens=160,
            )
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or type(parsed.get("veto")) is not bool:
                raise ValueError("Expected a JSON object with a boolean veto")
            return NewsVetoResult(
                veto=parsed["veto"],
                event_type=str(parsed.get("event_type", "none")),
                reason=str(parsed.get("reason", ""))[:200],
                headlines_checked=len(headlines),
            )
        except Exception as e:
            logger.warning(f"News veto LLM parsing failed for {symbol}: {e}")
            return NewsVetoResult(
                veto=True,
                reason=f"LLM parse failed: {e}",
                headlines_checked=len(headlines),
            )
