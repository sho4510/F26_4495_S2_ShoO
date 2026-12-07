"""SearchAPI.io Google Shopping client with local caching and safe errors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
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
    "Motherboard": "motherboard",
    "PSU": "power supply",
    "Case": "PC case",
    "Cooler": "CPU cooler",
}


class SearchError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 503,
        *,
        provider_attempted: bool = False,
    ):
        super().__init__(message)
        self.code, self.status_code = code, status_code
        self.provider_attempted = provider_attempted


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


def _scalar(item: dict, *names: str) -> str | None:
    for name in names:
        value = item.get(name)
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            value = str(value).strip()
            if value:
                return value[:500]
    return None


def _redact_credentials(value: object, api_key: str | None) -> object:
    """Keep provider metadata or legacy cached responses from exposing the key."""
    if isinstance(value, dict):
        return {
            key: _redact_credentials(item, api_key)
            for key, item in value.items()
            if str(key).casefold() not in {"api_key", "apikey", "authorization"}
        }
    if isinstance(value, list):
        return [_redact_credentials(item, api_key) for item in value]
    if isinstance(value, str):
        if api_key:
            value = value.replace(api_key, "[REDACTED]")
        return re.sub(r"(?i)((?:api_key|apikey|access_token|authorization)=)[^&#\s]+", r"\1[REDACTED]", value)
    return value


class SearchAPIClient:
    provider_name = "SearchAPI.io"
    provider_mode = "searchapi"

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_seconds: int = 900,
    ):
        self._api_key = api_key if api_key is not None else os.getenv("SEARCHAPI_KEY")
        self._blocked_error: tuple[str, str, int] | None = None
        try:
            self.request_limit = max(0, min(100, int(os.getenv("SEARCHAPI_MAX_CALLS", "16"))))
        except ValueError:
            self.request_limit = 0
        self.request_attempts = 0
        self._request_lock = threading.Lock()
        self.cache_dir, self.transport, self.cache_seconds = (
            cache_dir,
            transport,
            cache_seconds,
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    @property
    def provider_blocked(self) -> bool:
        """Return whether authentication or quota stopped live requests."""

        with self._request_lock:
            return self._blocked_error is not None or self.request_attempts >= self.request_limit

    def _reserve_request(self) -> None:
        """Reserve one new provider attempt after checking the cache."""
        with self._request_lock:
            if self._blocked_error is not None:
                code, message, status_code = self._blocked_error
                raise SearchError(code, message, status_code)
            if self.request_attempts >= self.request_limit:
                raise SearchError(
                    "SEARCH_LIMIT_REACHED",
                    "The SearchAPI request limit for this backend process has been reached. Cached results remain available.",
                )
            self.request_attempts += 1

    def _block_provider(self, code: str, message: str, status_code: int) -> None:
        with self._request_lock:
            self._blocked_error = (code, message, status_code)

    def search(
        self,
        query: str,
        component: str,
        country: str = "ca",
        limit: int = 8,
        *,
        location: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        sort_by: int | None = None,
    ) -> dict:
        query = " ".join(query.split())
        location = " ".join(location.split()) if location else None

        def invalid_price(value: object) -> bool:
            return value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            )

        if (
            component not in COMPONENT_TERMS
            or country not in MARKETS
            or not 2 <= len(query) <= 160
            or not 1 <= limit <= 20
            or (location is not None and not 2 <= len(location) <= 160)
            or invalid_price(min_price)
            or invalid_price(max_price)
            or min_price is not None
            and max_price is not None
            and min_price > max_price
            or sort_by not in (None, 1, 2)
        ):
            raise SearchError(
                "INVALID_SEARCH",
                "Choose a component, market, and a search query of 2–160 characters.",
                422,
            )
        min_price = math.ceil(min_price) if min_price is not None else None
        max_price = math.floor(max_price) if max_price is not None else None
        if max_price is not None and (
            max_price < 1 or min_price is not None and min_price > max_price
        ):
            raise SearchError(
                "INVALID_SEARCH",
                "Price filters must produce a positive integer range.",
                422,
            )
        identity = hashlib.sha256(
            json.dumps(
                [
                    "searchapi_google_shopping_v2_currency",
                    query,
                    component,
                    country,
                    location,
                    min_price,
                    max_price,
                    sort_by,
                ]
            ).encode()
        ).hexdigest()
        path = self.cache_dir / f"{identity}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                cached = json.loads(path.read_text())
                if time.time() - cached["cached_at"] < self.cache_seconds:
                    safe_result = _redact_credentials(cached["result"], self._api_key)
                    return {
                        **safe_result,
                        "cached": True,
                        "results": safe_result["results"][:limit],
                    }
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self.configured:
            raise SearchError(
                "SEARCH_NOT_CONFIGURED",
                "Live search is unavailable. Local reference search and manual specifications are available.",
            )
        _domain, currency = MARKETS[country]
        currency_symbol = {"CAD": "C$", "USD": "$", "JPY": "¥"}[currency]
        provider_query = f"{query} {COMPONENT_TERMS[component]}"
        if min_price is not None and max_price is not None:
            provider_query += (
                f" between {currency_symbol}{min_price} and "
                f"{currency_symbol}{max_price}"
            )
        elif min_price is not None:
            provider_query += f" over {currency_symbol}{min_price}"
        elif max_price is not None:
            provider_query += f" under {currency_symbol}{max_price}"
        params = {
            "engine": "google_shopping",
            "q": provider_query,
            "gl": country,
            "hl": "ja" if country == "jp" else "en",
        }
        if location is not None:
            params["location"] = location
        if sort_by is not None:
            params["sort_by"] = (
                "price_low_to_high" if sort_by == 1 else "price_high_to_low"
            )
        self._reserve_request()
        try:
            with httpx.Client(
                timeout=httpx.Timeout(60, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get(
                    "https://www.searchapi.io/api/v1/search", params=params,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
            if response.status_code in (401, 403):
                message = "SearchAPI could not authenticate SEARCHAPI_KEY."
                self._block_provider(
                    "SEARCH_AUTHENTICATION_FAILED", message, 503
                )
                raise SearchError(
                    "SEARCH_AUTHENTICATION_FAILED",
                    message,
                    provider_attempted=True,
                )
            if response.status_code == 429:
                message = (
                    "SearchAPI request quota has been reached. Cached and local "
                    "results remain available."
                )
                self._block_provider("SEARCH_QUOTA_EXCEEDED", message, 429)
                raise SearchError(
                    "SEARCH_QUOTA_EXCEEDED",
                    message,
                    429,
                    provider_attempted=True,
                )
            if response.status_code >= 400:
                raise SearchError(
                    "SEARCH_PROVIDER_ERROR",
                    "The search provider could not complete this request.",
                    502,
                    provider_attempted=True,
                )
            data = response.json()
            if not isinstance(data, dict):
                raise TypeError("Invalid provider response")
            data = _redact_credentials(data, self._api_key)
        except httpx.TimeoutException:
            raise SearchError(
                "SEARCH_TIMEOUT",
                "The search provider timed out. Please try again.",
                504,
                provider_attempted=True,
            ) from None
        except (httpx.HTTPError, TypeError, ValueError):
            # Exception URLs can contain api_key; never forward/log their string.
            raise SearchError(
                "SEARCH_CONNECTION_FAILED",
                "The search provider is temporarily unavailable.",
                502,
                provider_attempted=True,
            ) from None
        provider_error = str(data.get("error") or "")
        no_results = (data.get("search_metadata") or {}).get(
            "status"
        ) == "Success" and "hasn't returned any results" in provider_error.casefold()
        if provider_error and not no_results:
            raise SearchError(
                "SEARCH_PROVIDER_ERROR",
                "The search provider returned an error. Check the server's search account configuration.",
                502,
                provider_attempted=True,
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
            merchant = str(
                item.get("seller")
                or item.get("source")
                or item.get("domain")
                or "Merchant not provided"
            )[:150]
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
            currency_text = f"{item.get('currency') or ''} {price_text}".upper()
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
                        ("EUR", "EUR"),
                        ("€", "EUR"),
                        ("GBP", "GBP"),
                        ("£", "GBP"),
                    )
                    if token in currency_text
                ),
                None,
            )
            if explicit_currency and explicit_currency != currency:
                continue
            identifier = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:20]

            results.append(
                {
                    "id": identifier,
                    "product_id": str(item.get("product_id"))[:200]
                    if item.get("product_id") is not None
                    else None,
                    "page_token": str(
                        item.get("product_token")
                        or item.get("immersive_product_page_token")
                    )[:4096]
                    if item.get("product_token") is not None
                    or item.get("immersive_product_page_token") is not None
                    else None,
                    "title": item["title"][:500],
                    "merchant": merchant,
                    "price": price,
                    "price_text": price_text,
                    "currency": explicit_currency or currency,
                    "currency_source": "explicit"
                    if explicit_currency
                    else "market_inferred_unverified",
                    "url": link,
                    "thumbnail": safe_url(item.get("thumbnail")),
                    "delivery": str(item.get("delivery") or "Not specified")[:200],
                    "rating": float(item["rating"])
                    if isinstance(item.get("rating"), (int, float))
                    and not isinstance(item.get("rating"), bool)
                    and math.isfinite(item["rating"])
                    else None,
                    "reviews": int(item["reviews"])
                    if isinstance(item.get("reviews"), (int, float))
                    and not isinstance(item.get("reviews"), bool)
                    and math.isfinite(item["reviews"])
                    and item["reviews"] >= 0
                    else None,
                    "condition": str(
                        item.get("second_hand_condition")
                        or item.get("condition")
                        or "Not specified"
                    )[:100],
                    # Explicit identifiers are retained for exact local-catalog
                    # lookup. They are never inferred from the product title.
                    "brand": _scalar(item, "brand", "manufacturer"),
                    "mpn": _scalar(item, "mpn", "manufacturer_part_number"),
                    "model_number": _scalar(item, "model_number", "model"),
                    "gtin": _scalar(item, "gtin", "upc", "ean"),
                }
            )
            if len(results) >= 40:
                break
        result = {
            "query": query,
            "component": component,
            "country": country,
            "source": "SearchAPI.io / Google Shopping",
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

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        """Fetch one structured Google Product record and cache it locally."""

        if (
            country not in MARKETS
            or not isinstance(page_token, str)
            or not 20 <= len(page_token) <= 4096
            or any(ord(character) < 32 for character in page_token)
        ):
            raise SearchError(
                "INVALID_PRODUCT_TOKEN",
                "A valid product-detail token and supported market are required.",
                422,
            )
        identity = hashlib.sha256(
            json.dumps(
                ["searchapi_google_product_v1", country, page_token]
            ).encode()
        ).hexdigest()
        path = self.cache_dir / f"{identity}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                cached = json.loads(path.read_text())
                if time.time() - cached["cached_at"] < self.cache_seconds:
                    return {**_redact_credentials(cached["result"], self._api_key), "cached": True}
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self.configured:
            raise SearchError(
                "SEARCH_NOT_CONFIGURED",
                "Live product-detail lookup requires SEARCHAPI_KEY.",
            )
        _, _currency = MARKETS[country]
        params = {
            "engine": "google_product",
            "product_token": page_token,
            "gl": country,
            "hl": "ja" if country == "jp" else "en",
        }
        self._reserve_request()
        try:
            with httpx.Client(
                timeout=httpx.Timeout(60, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get(
                    "https://www.searchapi.io/api/v1/search", params=params,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
            if response.status_code in (401, 403):
                message = "SearchAPI could not authenticate product-detail access."
                self._block_provider(
                    "SEARCH_AUTHENTICATION_FAILED", message, 503
                )
                raise SearchError(
                    "SEARCH_AUTHENTICATION_FAILED",
                    message,
                    provider_attempted=True,
                )
            if response.status_code == 429:
                message = "SearchAPI request quota has been reached."
                self._block_provider("SEARCH_QUOTA_EXCEEDED", message, 429)
                raise SearchError(
                    "SEARCH_QUOTA_EXCEEDED",
                    message,
                    429,
                    provider_attempted=True,
                )
            if response.status_code >= 400:
                raise SearchError(
                    "SEARCH_PROVIDER_ERROR",
                    "The search provider could not fetch product details.",
                    502,
                    provider_attempted=True,
                )
            if len(response.content) > 2_000_000:
                raise TypeError("Product-detail response is too large")
            data = response.json()
            if not isinstance(data, dict):
                raise TypeError("Invalid provider response")
            data = _redact_credentials(data, self._api_key)
        except httpx.TimeoutException:
            raise SearchError(
                "SEARCH_TIMEOUT",
                "The product-detail lookup timed out.",
                504,
                provider_attempted=True,
            ) from None
        except (httpx.HTTPError, TypeError, ValueError):
            raise SearchError(
                "SEARCH_CONNECTION_FAILED",
                "The product-detail provider returned an invalid response.",
                502,
                provider_attempted=True,
            ) from None
        if data.get("error"):
            raise SearchError(
                "SEARCH_PROVIDER_ERROR",
                "The search provider returned a product-detail error.",
                502,
                provider_attempted=True,
            )
        result = {
            "source": "SearchAPI.io / Google Product",
            "cached": False,
            "fetched_at": datetime.now(UTC).isoformat(),
            "details": data,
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
                pass
        return result
