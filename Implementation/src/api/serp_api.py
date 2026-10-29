"""SerpAPI Google Shopping client with public-data caching and safe errors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

MARKETS = {
    "ca": ("google.ca", "CAD"),
    "us": ("google.com", "USD"),
    "jp": ("google.co.jp", "JPY"),
}
COMPONENT_TERMS = {
    "CPU": "processor",
    "GPU": "graphics card",
    "RAM": "memory kit",
    "SSD": "SSD",
    "HDD": "hard drive",
}


class SearchError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 503):
        super().__init__(message)
        self.code, self.status_code = code, status_code


def safe_url(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 4096:
        return None
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    return (
        value
        if parsed.scheme in ("http", "https")
        and parsed.netloc
        and not parsed.username
        and not parsed.password
        else None
    )


class SerpAPIClient:
    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_seconds: int = 900,
    ):
        self._api_key = (
            api_key or os.getenv("SERPAPI_KEY") or os.getenv("SERPAPI_API_KEY")
        )
        self.cache_dir, self.transport, self.cache_seconds = (
            cache_dir,
            transport,
            cache_seconds,
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def search(
        self, query: str, component: str, country: str = "ca", limit: int = 8
    ) -> dict:
        query = " ".join(query.split())
        if (
            component not in COMPONENT_TERMS
            or country not in MARKETS
            or not 2 <= len(query) <= 160
            or not 1 <= limit <= 20
        ):
            raise SearchError(
                "INVALID_SEARCH",
                "Choose a component, market, and a search query of 2–160 characters.",
                422,
            )
        identity = hashlib.sha256(
            json.dumps([query, component, country]).encode()
        ).hexdigest()
        path = self.cache_dir / f"{identity}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                cached = json.loads(path.read_text())
                if time.time() - cached["cached_at"] < self.cache_seconds:
                    return {
                        **cached["result"],
                        "cached": True,
                        "results": cached["result"]["results"][:limit],
                    }
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self.configured:
            raise SearchError(
                "SEARCH_NOT_CONFIGURED",
                "Live search is unavailable. Local reference search and manual specifications are available.",
            )
        domain, currency = MARKETS[country]
        params = {
            "engine": "google_shopping",
            "q": f"{query} {COMPONENT_TERMS[component]}",
            "google_domain": domain,
            "gl": country,
            "hl": "ja" if country == "jp" else "en",
            "api_key": self._api_key,
        }
        try:
            with httpx.Client(
                timeout=httpx.Timeout(25, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get("https://serpapi.com/search.json", params=params)
            if response.status_code in (401, 403):
                raise SearchError(
                    "SEARCH_AUTHENTICATION_FAILED",
                    "The search provider could not authenticate the server credentials.",
                )
            if response.status_code == 429:
                raise SearchError(
                    "SEARCH_QUOTA_EXCEEDED",
                    "The search provider's request limit has been reached. Try a cached or local search.",
                    429,
                )
            if response.status_code >= 400:
                raise SearchError(
                    "SEARCH_PROVIDER_ERROR",
                    "The search provider could not complete this request.",
                    502,
                )
            data = response.json()
            if not isinstance(data, dict):
                raise TypeError("Invalid provider response")
        except httpx.TimeoutException:
            raise SearchError(
                "SEARCH_TIMEOUT",
                "The search provider timed out. Please try again.",
                504,
            ) from None
        except (httpx.HTTPError, TypeError, ValueError):
            # Exception URLs can contain api_key; never forward/log their string.
            raise SearchError(
                "SEARCH_CONNECTION_FAILED",
                "The search provider is temporarily unavailable.",
                502,
            ) from None
        if data.get("error"):
            raise SearchError(
                "SEARCH_PROVIDER_ERROR",
                "The search provider returned an error. Check the server's search account configuration.",
                502,
            )
        raw_items = data.get("shopping_results")
        items = list(raw_items) if isinstance(raw_items, list) else []
        for category in data.get("categorized_shopping_results") or []:
            if isinstance(category, dict):
                items.extend(category.get("shopping_results") or [])
        results, seen = [], set()
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("title"), str):
                continue
            link = safe_url(item.get("link")) or safe_url(item.get("product_link"))
            merchant = str(item.get("source") or "Merchant not provided")[:150]
            signature = (item["title"], merchant, link)
            if signature in seen:
                continue
            seen.add(signature)
            value = item.get("extracted_price")
            price = (
                float(value)
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
                else None
            )
            price_text = str(item.get("price") or "Price unavailable")[:100]
            explicit_currency = next(
                (
                    code
                    for token, code in (
                        ("US$", "USD"),
                        ("USD", "USD"),
                        ("CA$", "CAD"),
                        ("C$", "CAD"),
                        ("CAD", "CAD"),
                        ("JPY", "JPY"),
                        ("¥", "JPY"),
                    )
                    if token in price_text
                ),
                None,
            )
            identifier = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:20]
            results.append(
                {
                    "id": identifier,
                    "title": item["title"][:500],
                    "merchant": merchant,
                    "price": price,
                    "price_text": price_text,
                    "currency": explicit_currency or currency,
                    "currency_source": "explicit"
                    if explicit_currency
                    else "market_inferred",
                    "url": link,
                    "thumbnail": safe_url(item.get("thumbnail")),
                    "condition": str(item.get("condition") or "Not specified")[:100],
                }
            )
            if len(results) >= 40:
                break
        result = {
            "query": query,
            "component": component,
            "country": country,
            "source": "SerpAPI / Google Shopping",
            "cached": False,
            "fetched_at": datetime.now(UTC).isoformat(),
            "results": results,
        }
        if path:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(
                    json.dumps({"cached_at": time.time(), "result": result})
                )
                temporary.replace(path)
            except OSError:
                pass  # Cache availability must not prevent a successful search.
        return {**result, "results": result["results"][:limit]}
