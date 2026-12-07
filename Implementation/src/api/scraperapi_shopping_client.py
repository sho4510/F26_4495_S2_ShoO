"""Bounded Google Shopping discovery through ScraperAPI.

Results are listings, not verified product specifications or stock. Never retain
the provider's opaque API URLs: they can embed credentials and are not merchant
product pages. Search-generated reference links do not establish product identity.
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
from urllib.parse import parse_qsl, urlencode, urlparse

import httpx

from Implementation.src.api.searchapi_client import (
    COMPONENT_TERMS,
    MARKETS,
    SearchError,
    safe_url,
)


def _integer_setting(name: str, default: int, upper: int) -> int:
    try:
        return max(0, min(upper, int(os.getenv(name, str(default)))))
    except ValueError:
        return 0


def _explicit_currency(value: object) -> str | None:
    text = str(value or "").upper()
    matches = []
    for pattern, currency in (
        (r"(?:\bCAD\b|CA\$|C\$)", "CAD"),
        (r"(?:\bUSD\b|US\$)", "USD"),
        (r"(?:\bJPY\b|JP\¥)", "JPY"),
        (r"(?:\bEUR\b|€)", "EUR"),
        (r"(?:\bGBP\b|£)", "GBP"),
    ):
        if re.search(pattern, text):
            matches.append(currency)
    return matches[0] if len(matches) == 1 else None


def _reference_url(item: dict, country: str, title: str) -> str:
    # Do not expose third-party URLs unless they clearly point to a merchant;
    # provider links can carry secrets or be Google intermediate pages.
    for key in ("product_link", "merchant_link", "seller_link"):
        link = safe_url(item.get(key))
        host = (urlparse(link).hostname or "").casefold() if link else ""
        parsed = urlparse(link) if link else None
        keys = (
            {name.casefold() for name, _ in parse_qsl(parsed.query)}
            if parsed
            else set()
        )
        if (
            link
            and parsed.scheme == "https"
            and host
            and not parsed.fragment
            and not keys.intersection(
                {"api_key", "apikey", "key", "token", "access_token"}
            )
            and not (
                host == "scraperapi.com"
                or host.endswith(".scraperapi.com")
                or host.startswith("google.")
                or ".google." in host
            )
        ):
            return link
    domain = {"ca": "www.google.ca", "us": "www.google.com", "jp": "www.google.co.jp"}[
        country
    ]
    return f"https://{domain}/search?" + urlencode(
        {"q": title, "tbm": "shop", "gl": country}
    )


def _filtered_result(
    result: dict,
    *,
    min_price: float | None,
    max_price: float | None,
    sort_by: int | None,
    limit: int,
    cached: bool,
) -> dict:
    """Filter an unmodified cached response for one caller's search options."""
    rows = [
        row
        for row in result["results"]
        if (min_price is None or row["price"] >= min_price)
        and (max_price is None or row["price"] <= max_price)
    ]
    if sort_by is not None:
        rows.sort(key=lambda row: row["price"], reverse=sort_by == 2)
    return {**result, "cached": cached, "results": rows[:limit]}


class ScraperAPIShoppingClient:
    provider_name = "ScraperAPI Google Shopping"
    provider_mode = "scraperapi"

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
        self.request_limit = _integer_setting("SCRAPERAPI_SHOPPING_MAX_CALLS", 8, 100)
        self.max_credits = _integer_setting("SCRAPERAPI_SHOPPING_MAX_CREDITS", 25, 100)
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
                "Invalid component, search query, market or price range.",
                422,
            )
        # Exact city targeting is not claimed: the synchronous endpoint does not
        # accept a human-readable location; country selection is retained.
        cache_key = hashlib.sha256(
            json.dumps(
                [
                    "scraperapi_shopping_v3_unfiltered",
                    query,
                    component,
                    country,
                ],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        path = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                saved = json.loads(path.read_text())
                if 0 <= time.time() - saved["cached_at"] < self.cache_seconds:
                    return _filtered_result(
                        saved["result"], min_price=min_price, max_price=max_price,
                        sort_by=sort_by, limit=limit, cached=True,
                    )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self.configured:
            raise SearchError(
                "SEARCH_NOT_CONFIGURED", "ScraperAPI Shopping requires SCRAPERAPI_KEY."
            )
        with self._lock:
            if self._blocked_error:
                raise SearchError(*self._blocked_error)
            if self.request_attempts >= self.request_limit or not self.max_credits:
                raise SearchError(
                    "SHOPPING_LIMIT_REACHED",
                    "ScraperAPI Shopping request limit reached for this backend process.",
                )
            self.request_attempts += 1
        params = {
            "query": f"{query} {COMPONENT_TERMS[component]}",
            "country_code": country,
            "tld": {"ca": "ca", "us": "com", "jp": "co.jp"}[country],
            "hl": "ja" if country == "jp" else "en",
            "gl": country,
            "max_cost": self.max_credits,
        }
        try:
            with httpx.Client(
                timeout=httpx.Timeout(75, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get(
                    "https://api.scraperapi.com/structured/google/shopping",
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
                    f"ScraperAPI Shopping returned HTTP {response.status_code}.",
                    502,
                    provider_attempted=True,
                )
            if len(response.content) > 2_000_000:
                raise ValueError("Response too large")
            data = response.json()
            if not isinstance(data, dict) or not isinstance(
                data.get("shopping_results"), list
            ):
                raise TypeError("Invalid response")
        except httpx.TimeoutException:
            raise SearchError(
                "SEARCH_TIMEOUT",
                "ScraperAPI Shopping timed out.",
                504,
                provider_attempted=True,
            ) from None
        except (httpx.HTTPError, ValueError, TypeError):
            raise SearchError(
                "SEARCH_CONNECTION_FAILED",
                "ScraperAPI Shopping returned no usable response.",
                502,
                provider_attempted=True,
            ) from None
        fetched_at = datetime.now(UTC).isoformat()
        expected_currency = MARKETS[country][1]
        results, seen = [], set()
        for item in data["shopping_results"]:
            if not isinstance(item, dict) or not isinstance(item.get("title"), str):
                continue
            title = " ".join(item["title"].split())[:500]
            merchant = str(
                item.get("source") or item.get("seller") or "Merchant not provided"
            )[:150]
            price = item.get("extracted_price")
            currency = _explicit_currency(item.get("currency")) or _explicit_currency(
                item.get("price")
            )
            currency_source = "explicit"
            if currency is None and (
                country in {"ca", "us"} and "$" in str(item.get("price") or "")
                or country == "jp" and any(symbol in str(item.get("price") or "") for symbol in ("¥", "￥"))
            ):
                # The dollar sign is ambiguous. Keep the listing for review, but
                # never allow this inferred currency to establish a build price.
                currency, currency_source = expected_currency, "market_inferred_unverified"
            if (
                not title
                or isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(price)
                or price <= 0
                or currency != expected_currency
            ):
                continue
            link = _reference_url(item, country, title)
            signature = (title.casefold(), merchant.casefold(), link)
            if signature in seen:
                continue
            seen.add(signature)
            results.append(
                {
                    "id": hashlib.sha256(json.dumps(signature).encode()).hexdigest()[
                        :20
                    ],
                    # Deliberately do not map opaque Google IDs onto catalog identities.
                    "product_id": None,
                    "page_token": None,
                    "title": title,
                    "merchant": merchant,
                    "price": float(price),
                    "price_text": str(item.get("price") or "")[:100],
                    "currency": currency,
                    "currency_source": currency_source,
                    "url": link,
                    "source_url_type": "search_reference" if (urlparse(link).hostname or "").casefold() in {"www.google.com", "www.google.ca", "www.google.co.jp"} else "merchant_url_unverified",
                    "thumbnail": safe_url(item.get("thumbnail")),
                    "delivery": str(item.get("delivery_options") or "Not specified")[
                        :200
                    ],
                    "rating": None,
                    "reviews": None,
                    "condition": str(item.get("condition") or "Not specified")[:100],
                    "availability": "unknown",
                    "price_observed_at": fetched_at,
                    "brand": item.get("brand") if isinstance(item.get("brand"), str) else None,
                    "mpn": item.get("mpn") if isinstance(item.get("mpn"), str) else None,
                    "model_number": item.get("model") if isinstance(item.get("model"), str) else None,
                    "gtin": item.get("gtin") if isinstance(item.get("gtin"), str) else None,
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
            result, min_price=min_price, max_price=max_price,
            sort_by=sort_by, limit=limit, cached=False,
        )

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        raise SearchError(
            "PRODUCT_DETAILS_UNAVAILABLE",
            "ScraperAPI Shopping merchant detail parsing is not verified; inspect the listing directly.",
            503,
        )
