"""Find independently identified products and page leads for a targeted refresh.

ASINs are retailer listing IDs, not manufacturer identity.  An Amazon product
detail must independently confirm a GTIN or brand plus model before a lead can
be presented as matching.  Missing price and availability remain unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from Implementation.src.api.scraperapi_amazon_client import (
    ScraperAPIAmazonClient, _ASIN, _HOSTS, _TLDS, _safe_product_url,
)
from Implementation.src.api.searchapi_client import COMPONENT_TERMS, SearchError
from Implementation.src.api.scraperapi_shopping_client import _explicit_currency
from Implementation.src.catalog.specification_scraper import (
    MANUFACTURER_DOMAINS, SpecificationScrapeError, _validated_url,
)


_MARKET_RETAILERS = {
    "ca": {"amazon.ca", "newegg.ca", "bestbuy.ca", "memoryexpress.com", "canadacomputers.com"},
    "us": {"amazon.com", "newegg.com", "bestbuy.com", "bhphotovideo.com"},
    "jp": {"amazon.co.jp"},
}


def _safe_discovery_page(value: object, country: str) -> str | None:
    """Accept only plausible manufacturer/market product pages, not searches."""
    if not isinstance(value, str) or len(value) > 4096:
        return None
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").casefold().removeprefix("www.")
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.port not in (None, 443)):
            return None
    except ValueError:
        return None
    manufacturer = any(host == domain or host.endswith("." + domain) for domain in MANUFACTURER_DOMAINS)
    retailer = host in _MARKET_RETAILERS[country]
    if not (manufacturer or retailer):
        return None
    path = parsed.path
    lower = path.casefold()
    if (len([part for part in path.split("/") if part]) < 2
            or re.search(r"(?:^|/)(?:search|results|searchresults|category|categories|collections?|browse)(?:/|$)", lower)
            or ".." in path):
        return None
    if retailer:
        if host.startswith("amazon.") and not re.search(r"/(?:dp|gp/product)/[a-z0-9]{10}(?:/|$)", lower):
            return None
        if host.startswith("newegg.") and not re.search(r"/p/[^/]+", lower):
            return None
        if host.startswith("bestbuy.") and not re.search(r"/(?:product|site)/[^/]+", lower):
            return None
        if host == "memoryexpress.com" and not re.search(r"/products/[^/]+", lower):
            return None
        if host == "canadacomputers.com" and not (
                re.search(r"/products?/[^/]+", lower)
                or re.search(r"/(?:en|fr)/[^/]+/\d+/[^/]+\.html$", lower)):
            return None
    # Query strings may contain tracking or credentials; they are not evidence.
    page = urlunsplit(("https", parsed.netloc, path, "", ""))
    try:
        return _validated_url(page)
    except SpecificationScrapeError:
        return None


def _text(value: object, limit: int = 1000) -> str | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    return " ".join(str(value).split())[:limit] or None


def _current_offer(raw: dict) -> dict:
    """Keep only a single explicit current price, currency and stated stock.

    An Amazon market or a bare dollar sign does not establish currency. Seller
    names, shipping text and the presence of a price do not establish stock.
    """
    price_value = raw.get("pricing")
    if price_value is None:
        price_value = raw.get("price")
    pricing = price_value if isinstance(price_value, dict) else {}
    if pricing:
        price_value = pricing.get("current_price", pricing.get("price", pricing.get("value")))
    price_text = _text(price_value, 100)
    def explicit_currency(value):
        # Amazon Canada also spells the Canadian-dollar prefix as CDN$.
        text = str(value or "").replace("CDN$", "CAD ")
        names = {"canadian dollar": "CAD", "us dollar": "USD", "japanese yen": "JPY"}
        return names.get(text.casefold().strip()) or _explicit_currency(text)

    currencies = {
        value for value in (
            explicit_currency(raw.get("currency")),
            explicit_currency(pricing.get("currency")),
            explicit_currency(price_text),
        ) if value
    }
    currency = next(iter(currencies)) if len(currencies) == 1 else None
    price = None
    if not isinstance(price_value, bool) and isinstance(price_value, (int, float)):
        if math.isfinite(price_value) and price_value > 0:
            price = float(price_value)
    elif price_text:
        # Reject ranges, financing text, coupons, and multiple prices.
        match = re.fullmatch(
            r"(?:CAD|USD|JPY|EUR|GBP|CDN\$|CA\$|C\$|US\$|JP¥|[$€£¥￥])?\s*"
            r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
            r"\s*(?:CAD|USD|JPY|EUR|GBP)?", price_text, re.IGNORECASE,
        )
        if match:
            parsed = float(match.group(1).replace(",", ""))
            if math.isfinite(parsed) and parsed > 0:
                price = parsed
    availability_text = _text(raw.get("availability"), 200)
    stock_text = (availability_text or "").casefold().strip(" .")
    availability = "unknown"
    if stock_text in {"in stock", "instock", "in_stock", "https://schema.org/instock"} or re.fullmatch(r"only \d+ left in stock(?: - order soon)?", stock_text):
        availability = "in_stock"
    elif stock_text in {"out of stock", "outofstock", "out_of_stock", "currently unavailable", "https://schema.org/outofstock"}:
        availability = "out_of_stock"
    elif stock_text in {"discontinued", "https://schema.org/discontinued"}:
        availability = "discontinued"
    condition = _text(raw.get("condition"), 100) or "Not specified"
    return {
        "price": price, "price_text": price_text, "currency": currency,
        "currency_source": "explicit" if currency else None,
        "availability": availability, "availability_text": availability_text,
        "condition": condition,
    }


class ScraperAPIAmazonRefreshClient(ScraperAPIAmazonClient):
    provider_name = "ScraperAPI product discovery"
    provider_mode = "scraperapi_amazon_refresh"

    def __init__(self, api_key=None, cache_dir: Path | None = None, transport=None):
        super().__init__(api_key=api_key, cache_dir=cache_dir, transport=transport)
        try:
            self.request_limit = max(0, min(16, int(os.getenv("SCRAPERAPI_REFRESH_MAX_CALLS", "16"))))
        except ValueError:
            self.request_limit = 0

    def _get(self, endpoint: str, params: dict, identity: str) -> dict:
        path = self.cache_dir / (hashlib.sha256(identity.encode()).hexdigest() + ".json") if self.cache_dir else None
        if path and path.is_file():
            try:
                value = json.loads(path.read_text())
                if 0 <= time.time() - value["cached_at"] < self.cache_seconds:
                    return {**value["result"], "cached": True}
            except (OSError, ValueError, TypeError, KeyError):
                pass
        if not self.configured:
            raise SearchError("SEARCH_NOT_CONFIGURED", "ScraperAPI requires a configured key.")
        with self._lock:
            if self._blocked_error:
                raise SearchError(*self._blocked_error)
            if self.request_attempts >= self.request_limit or not self.max_credits:
                raise SearchError("AMAZON_LIMIT_REACHED", "ScraperAPI refresh request limit reached for this job.")
            self.request_attempts += 1
        try:
            with httpx.Client(timeout=httpx.Timeout(75, connect=10), transport=self.transport, follow_redirects=False) as client:
                response = client.get(endpoint, params={**params, "max_cost": self.max_credits}, headers={"x-sapi-api_key": self._api_key})
            if response.status_code in (401, 403, 429):
                self._blocked_error = ("SEARCH_AUTHENTICATION_FAILED", "ScraperAPI rejected the key, quota, request cost or rate limit.", 503)
                raise SearchError(*self._blocked_error, provider_attempted=True)
            if response.status_code >= 300:
                raise SearchError("SEARCH_PROVIDER_ERROR", f"ScraperAPI returned HTTP {response.status_code}.", 502, provider_attempted=True)
            if len(response.content) > 2_000_000:
                raise ValueError("Response too large")
            raw = response.json()
            if not isinstance(raw, dict):
                raise ValueError("Invalid response")
        except httpx.TimeoutException:
            raise SearchError("SEARCH_TIMEOUT", "ScraperAPI request timed out.", 504, provider_attempted=True) from None
        except (httpx.HTTPError, ValueError, TypeError):
            raise SearchError("SEARCH_CONNECTION_FAILED", "ScraperAPI returned no usable response.", 502, provider_attempted=True) from None

        # Build a minimal, secret-free response; never persist opaque provider URLs.
        country = params["country_code"]
        if endpoint == "https://api.scraperapi.com/structured/google/search":
            items = raw.get("organic_results")
            if not isinstance(items, list):
                raise SearchError("SEARCH_PROVIDER_ERROR", "ScraperAPI returned an invalid Google search response.", 502, provider_attempted=True)
            results, seen = [], set()
            for item in items[:40]:
                if not isinstance(item, dict):
                    continue
                title = _text(item.get("title"), 500)
                url = _safe_discovery_page(item.get("link"), country)
                if not title or not url or url in seen or self._api_key and self._api_key in url:
                    continue
                if self._api_key:
                    title = title.replace(self._api_key, "[REDACTED]")
                seen.add(url)
                results.append({"title": title, "url": url})
            # Amazon already has a dedicated fallback. Spend the short page
            # budget on independent sites before duplicate market/language URLs.
            results.sort(key=lambda row: (
                2 if (urlsplit(row["url"]).hostname or "").removeprefix("www.").startswith("amazon.")
                else 0 if (urlsplit(row["url"]).hostname or "").removeprefix("www.") in _MARKET_RETAILERS[country]
                else 1))
            distinct, hosts = [], set()
            for row in results:
                host = (urlsplit(row["url"]).hostname or "").removeprefix("www.")
                if host in hosts:
                    continue
                hosts.add(host)
                distinct.append(row)
                if len(distinct) == 3:
                    break
            results = distinct
            result = {"results": results, "fetched_at": datetime.now(UTC).isoformat()}
        elif endpoint.endswith("/search"):
            items = raw.get("results")
            if not isinstance(items, list):
                raise SearchError("SEARCH_PROVIDER_ERROR", "Amazon returned an invalid search response.", 502, provider_attempted=True)
            results = []
            for item in items[:100]:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    continue
                asin = str(item.get("asin") or "").upper()
                if not _ASIN.fullmatch(asin):
                    continue
                url = _safe_product_url(item.get("url"), country, asin)
                if url:
                    results.append({"asin": asin, "title": " ".join(item["name"].split())[:500], "url": url})
            result = {"results": results, "fetched_at": datetime.now(UTC).isoformat()}
        else:
            asin = params["asin"]
            raw_info = raw.get("product_information") if isinstance(raw.get("product_information"), dict) else {}
            info = {
                str(key)[:100]: text
                for key, value in list(raw_info.items())[:100]
                if (text := _text(value, 2000)) is not None
            }
            # Retailer-provided fields are independent of the Amazon ASIN.
            brand = info.get("brand") or info.get("manufacturer") or _text(raw.get("brand"))
            model = info.get("model_number") or info.get("item_model_number") or info.get("model_name") or _text(raw.get("model"))
            mpn = info.get("manufacturer_part_number") or info.get("mfr_part_number") or info.get("part_number") or _text(raw.get("manufacturer_part_number")) or _text(raw.get("mpn"))
            gtin = info.get("upc") or info.get("ean") or info.get("gtin") or info.get("global_trade_identification_number") or _text(raw.get("gtin")) or _text(raw.get("upc")) or _text(raw.get("ean"))
            title = _text(raw.get("name"), 500)
            details = {
                "brand": brand, "model_number": model,
                "manufacturer_part_number": mpn, "gtin": gtin,
                "product_information": info, "name": title,
                "feature_bullets": [text for value in raw.get("feature_bullets", [])[:30] if (text := _text(value, 2000))]
                if isinstance(raw.get("feature_bullets"), list) else [],
                "full_description": _text(raw.get("full_description"), 30000),
            }
            result = {
                "details": details, "title": title,
                "offer": _current_offer(raw),
                "source_url": f"https://{_HOSTS[country]}/dp/{asin}",
                "fetched_at": datetime.now(UTC).isoformat(),
            }
        if path:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps({"cached_at": time.time(), "result": result}))
                temporary.replace(path)
            except OSError:
                pass
        return {**result, "cached": False}

    def discover(self, query: str, component: str, country: str = "ca", limit: int = 5, *, location=None) -> dict:
        if component not in COMPONENT_TERMS or country not in _TLDS or not isinstance(query, str) or not 2 <= len(query.strip()) <= 160 or not 1 <= limit <= 10:
            raise SearchError("INVALID_SEARCH", "Invalid targeted product search.", 422)
        query = " ".join(query.split())
        params = {"query": query, "country_code": country, "tld": _TLDS[country]}
        result = self._get("https://api.scraperapi.com/structured/amazon/search", params, json.dumps(["targeted_search_v1", query, country]))
        return {**result, "results": result["results"][:limit]}

    def discover_pages(self, query: str, component: str, country: str = "ca", limit: int = 3) -> dict:
        """Find up to three page leads; search snippets never become facts."""
        if component not in COMPONENT_TERMS or country not in _TLDS or not isinstance(query, str) or not 2 <= len(query.strip()) <= 160 or not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 3:
            raise SearchError("INVALID_SEARCH", "Invalid targeted product page search.", 422)
        query = " ".join(query.split())
        params = {"query": query, "country_code": country, "tld": _TLDS[country], "gl": country}
        result = self._get("https://api.scraperapi.com/structured/google/search", params,
                           json.dumps(["targeted_product_pages_v2", query, country]))
        return {**result, "results": result["results"][:limit]}

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        asin = str(page_token or "").upper()
        if country not in _TLDS or not _ASIN.fullmatch(asin):
            raise SearchError("INVALID_PRODUCT", "Invalid Amazon listing identifier.", 422)
        params = {"asin": asin, "country_code": country, "tld": _TLDS[country]}
        return self._get("https://api.scraperapi.com/structured/amazon/product", params, json.dumps(["targeted_product_v2", country, asin]))
