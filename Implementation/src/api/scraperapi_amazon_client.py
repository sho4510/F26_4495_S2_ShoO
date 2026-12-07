"""Optional, bounded Amazon Search through ScraperAPI.

The Amazon ASIN identifies a retailer listing; it is not a GTIN or MPN. Prices,
stock, condition and compatibility require independent verification.
"""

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

from Implementation.src.api.scraperapi_shopping_client import (
    _explicit_currency,
    _filtered_result,
    _integer_setting,
)
from Implementation.src.api.searchapi_client import (
    COMPONENT_TERMS,
    MARKETS,
    SearchError,
    safe_url,
)

_HOSTS = {"ca": "www.amazon.ca", "us": "www.amazon.com", "jp": "www.amazon.co.jp"}
_TLDS = {"ca": "ca", "us": "com", "jp": "co.jp"}
_ASIN = re.compile(r"^[A-Z0-9]{10}$")


def _safe_product_url(value: object, country: str, asin: str) -> str | None:
    """Accept an exact market and listing path; strip tracking parameters."""
    if not isinstance(value, str) or len(value) > 4096:
        return None
    try:
        parsed = urlparse(value)
        host = (parsed.hostname or "").casefold()
        port = parsed.port
    except ValueError:
        return None
    expected = _HOSTS[country]
    if (
        parsed.scheme != "https"
        or host not in {expected, expected.removeprefix("www.")}
        or parsed.username
        or parsed.password
        or port not in (None, 443)
    ):
        return None
    match = re.search(r"/(?:dp|gp/product)/([A-Za-z0-9]{10})(?:/|$)", parsed.path)
    if not match or match.group(1).upper() != asin:
        return None
    return f"https://{expected}/dp/{asin}"


class ScraperAPIAmazonClient:
    provider_name = "ScraperAPI Amazon Search"
    provider_mode = "scraperapi_amazon"

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_seconds: int = 900,
    ):
        self._api_key = (
            api_key if api_key is not None else os.getenv("SCRAPERAPI_KEY", "")
        )
        self.cache_dir, self.transport, self.cache_seconds = (
            cache_dir,
            transport,
            cache_seconds,
        )
        self.request_limit = _integer_setting("SCRAPERAPI_AMAZON_MAX_CALLS", 8, 100)
        self.max_credits = _integer_setting("SCRAPERAPI_AMAZON_MAX_CREDITS", 25, 100)
        self.request_attempts = 0
        self._blocked_error: tuple[str, str, int] | None = None
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    @property
    def provider_blocked(self) -> bool:
        return (
            self._blocked_error is not None
            or self.request_attempts >= self.request_limit
        )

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
        query = " ".join(query.split()) if isinstance(query, str) else ""

        def bad_price(value):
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
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 20
            or bad_price(min_price)
            or bad_price(max_price)
            or (
                min_price is not None
                and max_price is not None
                and min_price > max_price
            )
            or sort_by not in (None, 1, 2)
            or (
                location is not None
                and (
                    not isinstance(location, str)
                    or not 2 <= len(location.strip()) <= 160
                )
            )
        ):
            raise SearchError(
                "INVALID_SEARCH",
                "Invalid component, query, market or price range.",
                422,
            )
        identity = hashlib.sha256(
            json.dumps(
                ["amazon_search_v1", query, component, country], ensure_ascii=False
            ).encode()
        ).hexdigest()
        path = self.cache_dir / f"{identity}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                saved = json.loads(path.read_text())
                if 0 <= time.time() - saved["cached_at"] < self.cache_seconds:
                    return _filtered_result(
                        saved["result"],
                        min_price=min_price,
                        max_price=max_price,
                        sort_by=sort_by,
                        limit=limit,
                        cached=True,
                    )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self.configured:
            raise SearchError(
                "SEARCH_NOT_CONFIGURED", "ScraperAPI Amazon requires SCRAPERAPI_KEY."
            )
        with self._lock:
            if self._blocked_error:
                raise SearchError(*self._blocked_error)
            if self.request_attempts >= self.request_limit or not self.max_credits:
                raise SearchError(
                    "AMAZON_LIMIT_REACHED",
                    "ScraperAPI Amazon request limit reached for this backend process.",
                )
            self.request_attempts += 1
        params = {
            "query": f"{query} {COMPONENT_TERMS[component]}",
            "country_code": country,
            "tld": _TLDS[country],
            "max_cost": self.max_credits,
        }
        try:
            with httpx.Client(
                timeout=httpx.Timeout(75, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get(
                    "https://api.scraperapi.com/structured/amazon/search",
                    params=params,
                    headers={"x-sapi-api_key": self._api_key},
                )
            if response.status_code in (401, 403, 429):
                blocked = (
                    "SEARCH_AUTHENTICATION_FAILED",
                    "ScraperAPI rejected the key, quota, request cost or rate limit.",
                    503,
                )
                with self._lock:
                    self._blocked_error = blocked
                raise SearchError(*blocked, provider_attempted=True)
            if response.status_code >= 300:
                raise SearchError(
                    "SEARCH_PROVIDER_ERROR",
                    f"ScraperAPI Amazon returned HTTP {response.status_code}.",
                    502,
                    provider_attempted=True,
                )
            if len(response.content) > 2_000_000:
                raise ValueError("Response too large")
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise TypeError("Invalid response")
        except httpx.TimeoutException:
            raise SearchError(
                "SEARCH_TIMEOUT",
                "ScraperAPI Amazon timed out.",
                504,
                provider_attempted=True,
            ) from None
        except (httpx.HTTPError, ValueError, TypeError):
            raise SearchError(
                "SEARCH_CONNECTION_FAILED",
                "ScraperAPI Amazon returned no usable response.",
                502,
                provider_attempted=True,
            ) from None
        fetched_at = datetime.now(UTC).isoformat()
        expected_currency = MARKETS[country][1]
        results, seen = [], set()
        for item in data["results"]:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            title = " ".join(item["name"].split())[:500]
            asin = str(item.get("asin") or "").upper()
            if not _ASIN.fullmatch(asin):
                continue
            link = _safe_product_url(item.get("url"), country, asin)
            price = item.get("price")
            price_text = str(item.get("price_string") or "")[:100]
            currency = _explicit_currency(item.get("currency")) or _explicit_currency(
                price_text
            )
            currency_source = "explicit"
            if currency is None and (
                (country in {"ca", "us"} and "$" in price_text)
                or (country == "jp" and ("¥" in price_text or "￥" in price_text))
            ):
                currency, currency_source = (
                    expected_currency,
                    "market_inferred_unverified",
                )
            if (
                not link
                or not title
                or isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(price)
                or price <= 0
                or currency != expected_currency
                or asin in seen
            ):
                continue
            seen.add(asin)
            results.append(
                {
                    "id": hashlib.sha256(
                        f"amazon:{country}:{asin}".encode()
                    ).hexdigest()[:20],
                    "product_id": None,
                    "page_token": None,
                    "retailer_asin": asin,
                    "title": title,
                    "merchant": f"Amazon.{_TLDS[country]} listing",
                    "price": float(price),
                    "price_text": price_text,
                    "currency": currency,
                    "currency_source": currency_source,
                    "url": link,
                    "source_url_type": "merchant_url_unverified",
                    "thumbnail": safe_url(item.get("image")),
                    "delivery": "Not specified",
                    "rating": None,
                    "reviews": None,
                    "condition": "Not specified",
                    "availability": "unknown",
                    "price_observed_at": fetched_at,
                    "brand": None,
                    "mpn": None,
                    "model_number": None,
                    "gtin": None,
                }
            )
        result = {
            "query": query,
            "component": component,
            "country": country,
            "location_scope": "country_only",
            "source": self.provider_name,
            "cached": False,
            "fetched_at": fetched_at,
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
                pass
        return _filtered_result(
            result,
            min_price=min_price,
            max_price=max_price,
            sort_by=sort_by,
            limit=limit,
            cached=False,
        )

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        raise SearchError(
            "PRODUCT_DETAILS_UNAVAILABLE",
            "Amazon product detail parsing is not verified; inspect the listing directly.",
            503,
        )
