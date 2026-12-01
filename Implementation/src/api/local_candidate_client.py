"""Zero-credit candidate search over previously collected local snapshots."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

from Implementation.src.api.searchapi_client import SearchError, safe_url
from Implementation.src.catalog.specification_store import SpecificationStore

GENERIC_TERMS = {
    "amd",
    "atx",
    "card",
    "compatible",
    "cpu",
    "desktop",
    "graphics",
    "kit",
    "memory",
    "new",
    "nvme",
    "pc",
    "performance",
    "power",
    "processor",
    "supply",
    "tower",
}


def _tokens(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", value.casefold())
        if len(token) >= 2 and token not in GENERIC_TERMS
    ]


def _observation_time(offer: dict) -> float | None:
    value = offer.get("price_observed_at")
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            return None
        timestamp = moment.timestamp()
        return timestamp if timestamp <= datetime.now(UTC).timestamp() else None
    except (ValueError, OverflowError, OSError):
        return None


class LocalCandidateClient:
    """Expose the existing candidate snapshots through the search interface."""

    provider_name = "Local candidate inventory"
    provider_mode = "local"

    def __init__(
        self, pool_root: Path, specification_store: SpecificationStore | None = None
    ):
        self.pool_root = pool_root
        self.specification_store = specification_store

    @property
    def configured(self) -> bool:
        return True

    @property
    def provider_blocked(self) -> bool:
        return False

    def _candidates(self) -> list[dict]:
        candidates: dict[tuple[str, str], dict] = {}
        paths = sorted(
            self.pool_root.glob("pool_*/pool.json") if self.pool_root.is_dir() else [],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        # Curated offers carry explicit product identities and unknown price age.
        # They never inherit an unrelated cached provider product ID.
        paths.extend(
            sorted((self.pool_root.parent / "catalog").glob("research_offers_*.json"))
        )
        for path in paths:
            try:
                pool = json.loads(path.read_text())
            except (OSError, TypeError, ValueError):
                continue
            for candidate in pool.get("candidates", []):
                component = candidate.get("component")
                identity = str(candidate.get("id") or "")
                if not component or not identity:
                    continue
                key = (component, identity)
                if key not in candidates:
                    candidates[key] = candidate
                    continue
                known = candidates[key]
                known["features"] = {
                    **candidate.get("features", {}),
                    **known.get("features", {}),
                }
                offer_keys = {
                    (row.get("url"), row.get("merchant"), row.get("price"))
                    for row in known.get("offers", [])
                }
                for offer in candidate.get("offers", []):
                    offer_key = (
                        offer.get("url"),
                        offer.get("merchant"),
                        offer.get("price"),
                    )
                    if offer_key not in offer_keys:
                        known.setdefault("offers", []).append(offer)
                        offer_keys.add(offer_key)
        for candidate in candidates.values():
            latest = {}
            for index, offer in enumerate(candidate.get("offers", [])):
                url = offer.get("url")
                key = (
                    (url, offer.get("merchant"), offer.get("currency"))
                    if url
                    else (None, index)
                )
                current = latest.get(key)
                observed = _observation_time(offer)
                current_observed = _observation_time(current) if current else None
                if current is None or (
                    observed is not None
                    and (current_observed is None or observed > current_observed)
                ):
                    latest[key] = offer
            candidate["offers"] = list(latest.values())
        return list(candidates.values())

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
        del location
        if country not in {"ca", "us", "jp"} or not 1 <= limit <= 20:
            raise SearchError(
                "INVALID_SEARCH", "Choose a supported market and limit.", 422
            )
        currency = {"ca": "CAD", "us": "USD", "jp": "JPY"}[country]
        terms = _tokens(query)
        results = []
        broad_results = []
        verified_results = []
        for candidate in self._candidates():
            if candidate.get("component") != component:
                continue
            haystack = " ".join(
                (
                    str(candidate.get("name") or ""),
                    json.dumps(candidate.get("features", {}), ensure_ascii=False),
                    json.dumps(candidate.get("identifiers", {}), ensure_ascii=False),
                )
            ).casefold()
            exact_match = not terms or all(term in haystack for term in terms)
            if not exact_match and min_price is None and max_price is None:
                continue
            identifiers = candidate.get("identifiers", {})
            stored = (
                self.specification_store.lookup(component, identifiers)
                if self.specification_store is not None
                and (min_price is not None or max_price is not None)
                else None
            )
            verified = bool(
                stored
                and stored.get("source_type") in {"manufacturer", "manual_verified"}
            )
            for offer in candidate.get("offers", []):
                price = offer.get("price")
                if (
                    isinstance(price, bool)
                    or not isinstance(price, (int, float))
                    or not math.isfinite(price)
                    or price < 0
                    or (offer.get("currency") or currency) != currency
                    or min_price is not None
                    and price < min_price
                    or max_price is not None
                    and price > max_price
                ):
                    continue
                url = safe_url(offer.get("url"))
                if not url:
                    continue
                identity = hashlib.sha256(
                    f"{component}:{candidate.get('id')}:{url}".encode()
                ).hexdigest()[:20]
                target = (
                    verified_results
                    if verified
                    else results
                    if exact_match
                    else broad_results
                )
                target.append(
                    {
                        "id": identity,
                        "product_id": identifiers.get("provider_product_id"),
                        "page_token": None,
                        "title": candidate.get("name") or offer.get("title"),
                        "merchant": offer.get("merchant") or "Saved offer",
                        "price": float(price),
                        "price_text": offer.get("price_text"),
                        "currency": currency,
                        "currency_source": offer.get("currency_source") or "saved_offer",
                        "url": url,
                        "thumbnail": safe_url(offer.get("thumbnail")),
                        "delivery": offer.get("delivery") or "Previously collected",
                        "rating": offer.get("rating"),
                        "reviews": offer.get("reviews"),
                        "condition": offer.get("condition") or "Not specified",
                        "price_observed_at": offer.get("price_observed_at"),
                        "availability": offer.get("availability", "unknown"),
                        "brand": identifiers.get("brand"),
                        "mpn": identifiers.get("mpn"),
                        "model_number": identifiers.get("model"),
                        "gtin": identifiers.get("gtin"),
                    }
                )
        # Price-band collection must not become empty only because a saved title
        # says 512 GB while the generated query says 500 GB. For interactive
        # searches without a price band, keep strict token matching.
        selected = verified_results + (results or broad_results)
        reverse = sort_by == 2
        selected.sort(
            key=lambda row: (
                0 if row in verified_results else 1,
                -row["price"] if reverse else row["price"],
                str(row["title"]),
                row["id"],
            )
        )
        return {
            "source": self.provider_name,
            "cached": True,
            "fetched_at": datetime.now(UTC).isoformat(),
            "component": component,
            "query": query,
            "country": country,
            "results": selected[:limit],
        }

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        del page_token, country
        raise SearchError(
            "LOCAL_DETAILS_UNAVAILABLE",
            "The local provider reuses stored specifications instead of a commercial product-detail API.",
        )
