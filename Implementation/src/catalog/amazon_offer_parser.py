"""Read an Amazon product's own displayed offer without using related items.

The ASIN check binds the page to the requested retailer listing. It does not
establish the manufacturer's product identity; callers must verify that too.
Missing prices and availability remain unknown.
"""
from __future__ import annotations

import math
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_PRICE_SCOPES = {
    "corePrice_feature_div", "corePriceDisplay_desktop_feature_div",
    "corePrice_desktop", "price_inside_buybox", "priceblock_ourprice",
    "priceblock_dealprice",
}
_AVAILABILITY_SCOPES = {"availability", "availability_feature_div", "outOfStock", "outOfStockBuyBox_feature_div"}
_AMAZON_HOSTS = {"amazon.ca", "www.amazon.ca", "amazon.com", "www.amazon.com", "amazon.co.jp", "www.amazon.co.jp"}


def _money(text: str, currency: str) -> float | None:
    text = " ".join(text.split()).strip()
    symbols = {"CAD": ("CAD", "CA$", "C$", "$"), "USD": ("USD", "US$", "$"), "JPY": ("JPY", "JP¥", "¥", "￥")}[currency]
    for symbol in symbols:
        if text.startswith(symbol):
            text = text[len(symbol):].strip()
            break
    if text.endswith(currency):
        text = text[:-3].strip()
    if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?", text):
        return None
    value = float(text.replace(",", ""))
    return value if math.isfinite(value) and value > 0 else None


class _OfferParser(HTMLParser):
    def __init__(self, asin: str):
        super().__init__(convert_charrefs=True)
        self.asin = asin
        self.asins: set[str] = set()
        self.currencies: set[str] = set()
        self.stack: list[dict] = []
        self.prices: list[str] = []
        self.availability: list[str] = []
        self.price_not_available: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs = {key.lower(): value or "" for key, value in attrs}
        identifier = attrs.get("id", "")
        if tag == "input" and attrs.get("type", "").lower() == "hidden":
            if identifier.lower() == "asin" or (not identifier and attrs.get("name", "").lower() == "asin"):
                self.asins.add(attrs.get("value", "").upper())
            if identifier == "currencyOfPreference" or attrs.get("name") == "currencyOfPreference":
                self.currencies.add(attrs.get("value", "").upper())
        parent = self.stack[-1] if self.stack else {}
        classes = set(attrs.get("class", "").split())
        hidden = parent.get("hidden", False) or "hidden" in attrs or bool(classes & {"aok-hidden", "a-hidden"}) or bool(re.search(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", attrs.get("style", ""), re.I))
        related = bool(re.search(r"sponsored|recommend|carousel|sims-", identifier, re.I)) or "a-carousel-card" in classes
        matching = parent.get("matching", True) and not related and all(attrs.get(key, self.asin).upper() == self.asin for key in ("data-csa-c-asin", "data-asin"))
        price_scope = parent.get("price_scope", False) or identifier in _PRICE_SCOPES
        struck = parent.get("struck", False) or "a-text-price" in classes or attrs.get("data-a-strike", "").lower() == "true"
        frame = {"tag": tag, "hidden": hidden, "matching": matching, "price_scope": price_scope, "struck": struck, "capture": None, "text": []}
        if matching and not hidden:
            if price_scope and not struck and ("a-offscreen" in classes or identifier in {"price_inside_buybox", "priceblock_ourprice", "priceblock_dealprice"}):
                frame["capture"] = "prices"
            elif identifier in _AVAILABILITY_SCOPES:
                frame["capture"] = "availability"
            elif identifier == "priceNotAvailable_feature_div":
                frame["capture"] = "price_not_available"
        if tag not in _VOID:
            self.stack.append(frame)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if any(frame["tag"] in {"script", "style"} for frame in self.stack):
            return
        for frame in self.stack:
            if frame["capture"]:
                frame["text"].append(data)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                for frame in self.stack[index:]:
                    if frame["capture"]:
                        getattr(self, frame["capture"]).append(" ".join("".join(frame["text"]).split()))
                del self.stack[index:]
                break


def parse_amazon_offer(html: str, source_url: str) -> dict | None:
    """Return explicit current-listing offer values, preserving unknown fields.

    Currency must be present in Amazon's hidden currency preference input and
    the current ASIN input must agree with the requested product URL. Prices
    outside the main product price elements are never used.
    """
    try:
        url = urlsplit(source_url)
    except (TypeError, ValueError):
        return None
    match = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:/|$)", url.path, re.I)
    if url.scheme != "https" or url.hostname not in _AMAZON_HOSTS or not match or url.username or url.password:
        return None
    asin = match[1].upper()
    parser = _OfferParser(asin)
    try:
        parser.feed(html)
        parser.close()
    except (TypeError, ValueError):
        return None
    if parser.asins != {asin} or len(parser.currencies) != 1:
        return None
    currency = next(iter(parser.currencies))
    if currency not in {"CAD", "USD", "JPY"}:
        return None
    availability_text = " ".join(parser.availability).casefold()
    out_of_stock = bool(re.search(r"\b(?:currently unavailable|temporarily unavailable|out of stock|sold out|not in stock)\b", availability_text))
    in_stock = bool(re.search(r"\bin stock\b", availability_text)) and not out_of_stock
    availability = "out_of_stock" if out_of_stock else "in_stock" if in_stock else "unknown"
    prices = {price for text in parser.prices if (price := _money(text, currency)) is not None}
    price = next(iter(prices)) if len(prices) == 1 and not out_of_stock else None
    result = {"price": price, "currency": currency, "availability": availability}
    unavailable_text = " ".join(parser.price_not_available).casefold()
    if price is None and re.search(r"add (?:this |the )?item to (?:your )?cart|add to cart", unavailable_text):
        result["price_unavailable_reason"] = "retailer_requires_cart"
    return result
