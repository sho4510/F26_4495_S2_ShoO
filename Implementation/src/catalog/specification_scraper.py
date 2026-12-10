"""Safely fetch and parse evidence-backed product specifications.

The scraper follows robots.txt, rejects private-network destinations, limits
redirects and response sizes, and accepts scraped fields only when the page
exposes identifiers matching the candidate. Missing values remain unknown.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from Implementation.src.catalog.specification_enrichment import (
    SpecificationEnricher,
    extract_identifiers,
)
from Implementation.src.catalog.specification_store import normalize_identifiers
from Implementation.src.catalog.amazon_offer_parser import parse_amazon_offer

USER_AGENT = "PartscopeSpecificationBot/1.0 (+local research project)"
MAX_HTML_BYTES = 2_000_000
MAX_REDIRECTS = 3
MANUFACTURER_DOMAINS = {
    "amd.com",
    "intel.com",
    "nvidia.com",
    "asus.com",
    "asrock.com",
    "gigabyte.com",
    "msi.com",
    "pny.com",
    "powercolor.com",
    "sapphiretech.com",
    "corsair.com",
    "kingston.com",
    "crucial.com",
    "gskill.com",
    "teamgroupinc.com",
    "samsung.com",
    "westerndigital.com",
    "seagate.com",
    "nzxt.com",
    "fractal-design.com",
    "coolermaster.com",
    "thermaltake.com",
    "noctua.at",
    "bequiet.com",
    "seasonic.com",
}


class SpecificationScrapeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _read_html_response(response: httpx.Response, unsupported_message: str) -> str:
    """Accept declared HTML or conservatively sniff an ambiguous MIME type."""
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().casefold()
    declared_html = content_type in {"text/html", "application/xhtml+xml"}
    if not declared_html and content_type not in {"", "text/plain", "application/octet-stream"}:
        raise SpecificationScrapeError("UNSUPPORTED_CONTENT", unsupported_message)
    content = bytearray()
    for chunk in response.iter_bytes():
        content.extend(chunk)
        if len(content) > MAX_HTML_BYTES:
            raise SpecificationScrapeError("PAGE_TOO_LARGE", "The specification page is too large.")
    if not declared_html:
        prefix = bytes(content[:1024]).lstrip()
        if prefix.startswith(b"\xef\xbb\xbf"):
            prefix = prefix[3:].lstrip()
        if not re.match(br"(?:<!doctype\s+html(?:\s|>)|<html(?:\s|>))", prefix, re.IGNORECASE):
            raise SpecificationScrapeError("UNSUPPORTED_CONTENT", unsupported_message)
    return content.decode(response.encoding or "utf-8", errors="replace")


def _host_is_manufacturer(host: str) -> bool:
    host = host.casefold().removeprefix("www.")
    return any(
        host == domain or host.endswith(f".{domain}") for domain in MANUFACTURER_DOMAINS
    )


def _normalized(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _public_host(host: str) -> bool:
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        }
    except (OSError, UnicodeError):
        return False
    if not addresses:
        return False
    for value in addresses:
        address = ipaddress.ip_address(value)
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
        ):
            return False
    return True


def _validated_url(value: object) -> str:
    if not isinstance(value, str) or len(value) > 4096:
        raise SpecificationScrapeError(
            "INVALID_URL", "The specification URL is invalid."
        )
    parsed = urlparse(value)
    try:
        port = parsed.port
    except ValueError:
        port = -1
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or not _public_host(parsed.hostname)
    ):
        raise SpecificationScrapeError(
            "UNSAFE_URL", "Only public HTTPS specification pages are allowed."
        )
    return value


class _ProductHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pairs: list[tuple[str, str]] = []
        self.json_ld: list[object] = []
        self.title = ""
        self._script_json = False
        self._script_chunks: list[str] = []
        self._title = False
        self._title_chunks: list[str] = []
        self._row: list[list[str]] | None = None
        self._cell: list[str] | None = None
        self._term: list[str] | None = None
        self._description: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name.casefold(): value or "" for name, value in attrs}
        tag = tag.casefold()
        if tag == "script" and "ld+json" in attributes.get("type", "").casefold():
            self._script_json = True
            self._script_chunks = []
        elif tag == "title":
            self._title = True
            self._title_chunks = []
        elif tag == "tr":
            self._row = []
        elif tag in ("th", "td") and self._row is not None:
            self._cell = []
        elif tag == "dt":
            self._term = []
        elif tag == "dd" and self._term is not None:
            self._description = []
        elif tag == "meta":
            name = (
                attributes.get("name")
                or attributes.get("property")
                or attributes.get("itemprop")
            )
            content = attributes.get("content")
            if name and content:
                self.pairs.append((name, content))

    def handle_data(self, data: str) -> None:
        if self._script_json:
            self._script_chunks.append(data)
        if self._title:
            self._title_chunks.append(data)
        if self._cell is not None:
            self._cell.append(data)
        if self._description is not None:
            self._description.append(data)
        elif self._term is not None:
            self._term.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if tag == "script" and self._script_json:
            self._script_json = False
            try:
                value = json.loads("".join(self._script_chunks))
                self.json_ld.append(value)
            except (TypeError, ValueError):
                pass
        elif tag == "title" and self._title:
            self._title = False
            self.title = " ".join("".join(self._title_chunks).split())[:500]
        elif tag in ("th", "td") and self._cell is not None:
            value = " ".join("".join(self._cell).split())
            if value and self._row is not None:
                self._row.append([value])
            self._cell = None
        elif tag == "tr" and self._row is not None:
            values = [item[0] for item in self._row if item]
            if len(values) >= 2:
                self.pairs.append((values[0], " ".join(values[1:])))
            self._row = None
        elif tag == "dd" and self._description is not None:
            name = " ".join("".join(self._term or []).split())
            value = " ".join("".join(self._description).split())
            if name and value:
                self.pairs.append((name, value))
            self._description = None
            self._term = None


def _json_ld_products(value: object) -> list[dict]:
    products = []
    if isinstance(value, list):
        for item in value:
            products.extend(_json_ld_products(item))
    elif isinstance(value, dict):
        kind = value.get("@type")
        kinds = kind if isinstance(kind, list) else [kind]
        if any(str(item).casefold() == "product" for item in kinds):
            products.append(value)
        graph = value.get("@graph")
        if graph is not None:
            products.extend(_json_ld_products(graph))
    return products


def _product_pairs(parser: _ProductHTMLParser) -> list[tuple[str, str]]:
    pairs = list(parser.pairs)
    for document in parser.json_ld:
        for product in _json_ld_products(document):
            brand = product.get("brand")
            if isinstance(brand, dict):
                brand = brand.get("name")
            for label, key in (
                ("Brand", "brand"),
                ("MPN", "mpn"),
                ("Model", "model"),
                ("SKU", "sku"),
                ("GTIN", "gtin"),
                ("GTIN-12", "gtin12"),
                ("GTIN-13", "gtin13"),
                ("GTIN-14", "gtin14"),
                ("Description", "description"),
            ):
                value = brand if key == "brand" else product.get(key)
                if isinstance(value, (str, int)) and not isinstance(value, bool):
                    pairs.append((label, str(value)))
            properties = product.get("additionalProperty") or []
            if isinstance(properties, dict):
                properties = [properties]
            for item in properties:
                if (
                    isinstance(item, dict)
                    and item.get("name")
                    and item.get("value") is not None
                ):
                    pairs.append((str(item["name"]), str(item["value"])))
    if parser.title:
        pairs.append(("Page title", parser.title))
    return list(dict.fromkeys(pairs))[:2000]


def _identity_matches(expected: dict, observed: dict) -> bool:
    expected = normalize_identifiers(expected)
    observed = normalize_identifiers(observed)
    if any(
        expected.get(name)
        and observed.get(name)
        and _normalized(expected[name]) != _normalized(observed[name])
        for name in ("brand", "mpn", "gtin")
    ):
        return False
    if expected.get("gtin") and expected["gtin"] == observed.get("gtin"):
        return True
    expected_brand = _normalized(expected.get("brand"))
    observed_brand = _normalized(observed.get("brand"))
    if not expected_brand or expected_brand != observed_brand:
        return False
    for name in ("mpn", "model"):
        left, right = _normalized(expected.get(name)), _normalized(observed.get(name))
        if left and right and left == right:
            return True
    return False


def _product_identifiers(product: dict) -> dict:
    brand = product.get("brand")
    if isinstance(brand, dict):
        brand = brand.get("name")
    return extract_identifiers(
        {
            "brand": brand,
            "mpn": product.get("mpn"),
            "model": product.get("model"),
            "gtin": product.get("gtin")
            or product.get("gtin12")
            or product.get("gtin13")
            or product.get("gtin14"),
        }
    )


def _structured_offer(parser: _ProductHTMLParser, expected: dict) -> dict | None:
    """Read one unambiguous price only from the identity-matched product node."""
    matches = []
    for document in parser.json_ld:
        for product in _json_ld_products(document):
            observed = _product_identifiers(product)
            if not _identity_matches(expected, observed):
                continue
            offers = product.get("offers")
            if isinstance(offers, dict):
                offers = [offers]
            if (
                not isinstance(offers, list)
                or len(offers) != 1
                or not isinstance(offers[0], dict)
            ):
                continue
            offer = offers[0]
            if str(offer.get("@type", "Offer")).casefold() != "offer":
                continue
            try:
                price = float(offer.get("price"))
            except (TypeError, ValueError):
                continue
            currency = str(offer.get("priceCurrency") or "").upper()
            if (
                not math.isfinite(price)
                or price <= 0
                or currency not in {"CAD", "USD", "JPY"}
            ):
                continue
            availability = (
                str(offer.get("availability") or "").split("/")[-1].casefold()
            )
            stock = {
                "instock": "in_stock",
                "outofstock": "out_of_stock",
                "soldout": "out_of_stock",
                "discontinued": "discontinued",
            }.get(availability, "unknown")
            matches.append(
                {"price": price, "currency": currency, "availability": stock}
            )
    return matches[0] if len(matches) == 1 else None


class SpecificationScraper:
    def __init__(
        self,
        cache_dir: Path,
        *,
        transport: httpx.BaseTransport | None = None,
        cache_seconds: int = 7 * 24 * 60 * 60,
        enable_scraperapi: bool = True,
    ):
        self.cache_dir = cache_dir
        self.transport = transport
        self.cache_seconds = cache_seconds
        self.scraperapi_key = os.getenv("SCRAPERAPI_KEY", "").strip() if enable_scraperapi else ""
        try:
            self.scraperapi_limit = max(0, min(100, int(os.getenv("SCRAPERAPI_MAX_CALLS", "10"))))
        except ValueError:
            self.scraperapi_limit = 0
        self.scraperapi_attempts = 0
        self.scraperapi_blocked = False
        self._scraperapi_lock = threading.Lock()
        # Reuse robots rules only within this scraper instance and briefly;
        # still check each path separately against the parsed rules.
        self._robots_cache: dict[str, tuple[float, RobotFileParser | None]] = {}
        self._robots_cache_lock = threading.Lock()

    def _robots_allowed(self, client: httpx.Client, url: str) -> bool:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        with self._robots_cache_lock:
            cached = self._robots_cache.get(robots_url)
        if cached and time.monotonic() - cached[0] < 300:
            return cached[1] is None or cached[1].can_fetch(USER_AGENT, url)
        try:
            response = client.get(robots_url)
            if response.status_code >= 400:
                if response.status_code == 404:
                    with self._robots_cache_lock:
                        self._robots_cache[robots_url] = (time.monotonic(), None)
                    return True
                return False
            if len(response.content) > 256_000:
                return False
            robot = RobotFileParser(robots_url)
            robot.parse(response.text.splitlines())
            with self._robots_cache_lock:
                self._robots_cache[robots_url] = (time.monotonic(), robot)
            return robot.can_fetch(USER_AGENT, url)
        except httpx.HTTPError:
            return False

    def _fetch(
        self, url: str, *, max_cache_age: int | None = None, allow_commercial: bool = True
    ) -> tuple[str, str, bool, float]:
        try:
            return self._fetch_direct(url, max_cache_age=max_cache_age)
        except SpecificationScrapeError as exc:
            if not allow_commercial or not self.scraperapi_key or exc.code not in {"HTTP_ERROR", "TIMEOUT", "CONNECTION_FAILED"}:
                raise
        return self._fetch_via_scraperapi(url)

    def _fetch_via_scraperapi(self, url: str) -> tuple[str, str, bool, float]:
        url = _validated_url(url)
        # Check the site's policy independently before sending a request to a proxy.
        with httpx.Client(timeout=70, transport=self.transport, follow_redirects=False,
                          headers={"User-Agent": USER_AGENT}) as client:
            if not self._robots_allowed(client, url):
                raise SpecificationScrapeError("ROBOTS_DENIED", "robots.txt does not allow this page.")
            with self._scraperapi_lock:
                if self.scraperapi_blocked:
                    raise SpecificationScrapeError("SCRAPERAPI_BLOCKED", "ScraperAPI requests stopped after an authentication, quota, or rate-limit error.")
                if self.scraperapi_attempts >= self.scraperapi_limit:
                    raise SpecificationScrapeError("SCRAPERAPI_LIMIT", "ScraperAPI request limit reached for this backend process.")
                self.scraperapi_attempts += 1
            try:
                with client.stream("GET", "https://api.scraperapi.com/", params={"url": url, "max_cost": 10, "follow_redirect": "false"}, headers={"x-sapi-api_key": self.scraperapi_key}) as response:
                    if response.status_code in (401, 403, 429):
                        with self._scraperapi_lock:
                            self.scraperapi_blocked = True
                    if response.status_code >= 300:
                        raise SpecificationScrapeError("SCRAPERAPI_ERROR", f"ScraperAPI returned HTTP {response.status_code}.")
                    html = _read_html_response(response, "ScraperAPI response is not HTML.")
            except httpx.HTTPError:
                raise SpecificationScrapeError("SCRAPERAPI_CONNECTION_FAILED", "ScraperAPI request failed.") from None
        observed_at = time.time()
        path = self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"cached_at": observed_at, "url": url, "html": html}))
            temporary.replace(path)
        except OSError:
            pass
        return url, html, False, observed_at

    def _fetch_direct(
        self, url: str, *, max_cache_age: int | None = None
    ) -> tuple[str, str, bool, float]:
        url = _validated_url(url)
        identity = hashlib.sha256(url.encode()).hexdigest()
        path = self.cache_dir / f"{identity}.json"
        if path.is_file():
            try:
                cached = json.loads(path.read_text())
                allowed_age = (
                    self.cache_seconds
                    if max_cache_age is None
                    else min(self.cache_seconds, max_cache_age)
                )
                if 0 <= time.time() - cached["cached_at"] < allowed_age:
                    return cached["url"], cached["html"], True, cached["cached_at"]
            except (OSError, TypeError, ValueError, KeyError):
                pass
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        }
        try:
            with httpx.Client(
                timeout=httpx.Timeout(15, connect=8),
                transport=self.transport,
                follow_redirects=False,
                headers=headers,
            ) as client:
                if not self._robots_allowed(client, url):
                    raise SpecificationScrapeError(
                        "ROBOTS_DENIED", "robots.txt does not allow this page."
                    )
                current = url
                for _ in range(MAX_REDIRECTS + 1):
                    with client.stream("GET", current) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location:
                                raise SpecificationScrapeError(
                                    "INVALID_REDIRECT",
                                    "The page returned an invalid redirect.",
                                )
                            redirected = _validated_url(urljoin(current, location))
                            if urlparse(redirected).hostname != urlparse(
                                current
                            ).hostname and not self._robots_allowed(client, redirected):
                                raise SpecificationScrapeError(
                                    "ROBOTS_DENIED",
                                    "robots.txt does not allow the redirected page.",
                                )
                            current = redirected
                            continue
                        if response.status_code >= 400:
                            raise SpecificationScrapeError(
                                "HTTP_ERROR",
                                f"The specification page returned HTTP {response.status_code}.",
                            )
                        html = _read_html_response(response, "The specification page is not HTML.")
                        break
                else:
                    raise SpecificationScrapeError(
                        "TOO_MANY_REDIRECTS",
                        "The specification page redirected too many times.",
                    )
        except httpx.TimeoutException:
            raise SpecificationScrapeError(
                "TIMEOUT", "The specification page timed out."
            ) from None
        except httpx.HTTPError:
            raise SpecificationScrapeError(
                "CONNECTION_FAILED", "The specification page could not be downloaded."
            ) from None
        observed_at = time.time()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps({"cached_at": observed_at, "url": current, "html": html})
            )
            temporary.replace(path)
        except OSError:
            pass
        return current, html, False, observed_at

    def scrape(
        self,
        component: str,
        url: str,
        identifiers: dict,
        current: dict,
        *,
        known_model: str | None = None,
        force_refresh: bool = False,
        allow_commercial: bool = True,
    ) -> dict:
        # Product prices change faster than specification data. A short cache
        # avoids repeated requests while preserving the actual observation time.
        final_url, html, cached, observed_at = self._fetch(
            url, max_cache_age=0 if force_refresh else 15 * 60,
            allow_commercial=allow_commercial,
        )
        return self._parse_response(
            component, final_url, html, cached, observed_at, identifiers, current,
            known_model=known_model,
        )

    def discover_product(
        self,
        component: str,
        url: str,
        *,
        force_refresh: bool = False,
        allow_commercial: bool = True,
    ) -> dict:
        """Read a new, independently identified product from a search lead.

        Search titles, snippets and URL tokens never establish identity or
        specifications. A unique Product node must provide its own identifiers.
        The returned product is a new listing; callers must separately decide
        whether it matches an existing candidate.
        """
        final_url, html, cached, observed_at = self._fetch(
            url, max_cache_age=0 if force_refresh else 15 * 60,
            allow_commercial=allow_commercial,
        )
        parser = _ProductHTMLParser()
        parser.feed(html)
        products = [
            product
            for document in parser.json_ld
            for product in _json_ld_products(document)
        ]
        if len(products) != 1:
            raise SpecificationScrapeError(
                "PRODUCT_IDENTITY_AMBIGUOUS",
                "Product discovery requires exactly one independently identified Product node.",
            )
        product = products[0]
        identifiers = _product_identifiers(product)
        if not (
            identifiers.get("gtin")
            or identifiers.get("brand")
            and (identifiers.get("mpn") or identifiers.get("model"))
        ):
            raise SpecificationScrapeError(
                "IDENTITY_NOT_CONFIRMED",
                "The product page did not provide its own GTIN or brand plus MPN/model.",
            )
        name = product.get("name")
        title = " ".join(str(name).split())[:500] if isinstance(name, str) else ""
        if not title:
            # The page heading can advertise another variant. Use only this
            # Product node's own identity when its name is absent.
            title = " ".join(filter(None, (
                identifiers.get("brand"),
                identifiers.get("model") or identifiers.get("mpn") or identifiers.get("gtin"),
            )))[:500]
        if not title:
            raise SpecificationScrapeError(
                "IDENTITY_NOT_CONFIRMED", "The product page did not identify a product name."
            )
        result = self._parse_response(
            component, final_url, html, cached, observed_at, identifiers, {},
        )
        return {
            **result,
            "title": title,
            "details": {
                **identifiers,
                "name": title,
                "specifications": [
                    {"name": name, "value": value}
                    for name, value in _product_pairs(parser)
                ],
            },
            "independent_product": True,
            # A newly discovered retailer listing must expose its own explicit
            # offer currency; do not borrow prices from page-level fragments.
            "offer_update": _structured_offer(parser, identifiers),
        }

    def _parse_response(
        self, component: str, final_url: str, html: str, cached: bool,
        observed_at: float, identifiers: dict, current: dict,
        *, known_model: str | None = None,
    ) -> dict:
        """Parse a fetched response without issuing another network request."""
        parser = _ProductHTMLParser()
        parser.feed(html)
        products = [
            product
            for document in parser.json_ld
            for product in _json_ld_products(document)
        ]
        if len(products) > 1:
            matching = [
                product
                for product in products
                if _identity_matches(identifiers, _product_identifiers(product))
            ]
            if len(matching) != 1:
                raise SpecificationScrapeError(
                    "IDENTITY_NOT_CONFIRMED",
                    "The page did not contain exactly one matching product.",
                )
            # Page-level tables and metadata can refer to a different variant.
            parser.json_ld = matching
            parser.pairs = []
            parser.title = ""
        pairs = _product_pairs(parser)
        details = {
            "specifications": [{"name": name, "value": value} for name, value in pairs]
        }
        matched_products = [
            product
            for product in products
            if _identity_matches(identifiers, _product_identifiers(product))
        ]
        observed = (
            _product_identifiers(matched_products[0])
            if len(matched_products) == 1
            else extract_identifiers({}, details)
        )
        if not _identity_matches(identifiers, observed):
            raise SpecificationScrapeError(
                "IDENTITY_NOT_CONFIRMED",
                "The page did not expose matching GTIN or brand plus MPN/model.",
            )
        source_type = (
            "manufacturer"
            if _host_is_manufacturer(urlparse(final_url).hostname or "")
            else "retailer"
        )
        result = SpecificationEnricher().enrich(
            component,
            current,
            details,
            source_url=final_url,
            known_model=known_model,
            source_type=source_type,
        )
        return {
            **result,
            "source_type": source_type,
            "source_url": final_url,
            "identifiers": {**identifiers, **observed},
            "cached": cached,
            "retrieved_at": datetime.fromtimestamp(observed_at, UTC).isoformat(),
            "offer_update": _structured_offer(parser, identifiers) or parse_amazon_offer(html, final_url),
        }
