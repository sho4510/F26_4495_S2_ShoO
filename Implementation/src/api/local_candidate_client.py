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
from Implementation.src.candidates.candidate_pool import sanitize_candidate_snapshot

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


def _same_offer_key(component: str, candidate: dict, offer: dict, default_currency: str | None = None) -> tuple | None:
    """Key identical listings without conflating model variants or markets."""
    url = safe_url(offer.get("url"))
    if not url:
        return None
    normalize = lambda value: " ".join(str(value or "").casefold().split())
    return (
        component,
        url,
        normalize(offer.get("merchant")),
        normalize(offer.get("title") or candidate.get("name")),
        normalize(offer.get("currency") or default_currency),
    )


def _not_available(value: object) -> bool:
    token = str(value or "").casefold().rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9]", "", token) in {"outofstock", "soldout", "discontinued"}


def _is_newer_offer(candidate: dict, previous: dict) -> bool:
    """Prefer dated observations and do not revive equally dated sold-out offers."""
    current_time, previous_time = _observation_time(candidate), _observation_time(previous)
    if current_time is not None and previous_time is None:
        return True
    if current_time is None and previous_time is not None:
        return False
    if current_time is not None and previous_time is not None and current_time != previous_time:
        return current_time > previous_time
    return _not_available(candidate.get("availability")) and not _not_available(previous.get("availability"))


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
                latest_features = dict(known.get("features", {}))
                historical_evidence = {
                    field: row for field, row in candidate.get("compatibility_evidence", {}).items()
                    if field not in latest_features or candidate.get("features", {}).get(field) == latest_features[field]
                }
                known["features"] = {
                    **candidate.get("features", {}),
                    **known.get("features", {}),
                }
                known["compatibility_evidence"] = {
                    **historical_evidence, **known.get("compatibility_evidence", {})
                }
                offer_keys = {
                    (row.get("url"), row.get("merchant"), row.get("price"),
                     row.get("price_observed_at"), row.get("availability"), row.get("title"), row.get("currency"))
                    for row in known.get("offers", [])
                }
                for offer in candidate.get("offers", []):
                    offer_key = (
                        offer.get("url"),
                        offer.get("merchant"),
                        offer.get("price"),
                        offer.get("price_observed_at"),
                        offer.get("availability"),
                        offer.get("title"),
                        offer.get("currency"),
                    )
                    if offer_key not in offer_keys:
                        known.setdefault("offers", []).append(offer)
                        offer_keys.add(offer_key)
        for candidate in candidates.values():
            sanitized = sanitize_candidate_snapshot(candidate, self.specification_store)
            candidate.update(features=sanitized["features"], compatibility_evidence=sanitized["compatibility_evidence"],
                sanitization_issues=sanitized["sanitization_issues"])
            latest = {}
            for index, offer in enumerate(candidate.get("offers", [])):
                url = offer.get("url")
                key = _same_offer_key(candidate.get("component", ""), candidate, offer) if url else (None, index)
                current = latest.get(key)
                if current is None or _is_newer_offer(offer, current):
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
        _fallback_only: bool = False,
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
        candidates = self._candidates()
        latest_fallback = {}
        if _fallback_only:
            for candidate in candidates:
                if candidate.get("component") != component:
                    continue
                for offer in candidate.get("offers", []):
                    key = _same_offer_key(component, candidate, offer, currency)
                    if key is None:
                        continue
                    previous = latest_fallback.get(key)
                    if previous is None or _is_newer_offer(offer, previous[1]):
                        latest_fallback[key] = (candidate, offer)
        for candidate in candidates:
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
                and (_fallback_only or min_price is not None or max_price is not None)
                else None
            )
            if _fallback_only and not stored:
                continue
            verified = bool(
                stored
                and stored.get("source_type") in {"manufacturer", "manual_verified"}
            )
            for offer in candidate.get("offers", []):
                if _fallback_only:
                    key = _same_offer_key(component, candidate, offer, currency)
                    winner = latest_fallback.get(key)
                    if winner is None or winner[0] is not candidate or winner[1] is not offer:
                        continue
                price = offer.get("price")
                if (
                    _fallback_only
                    and (
                        offer.get("currency_source") in {"market_inferred_unverified", "market_inferred"}
                        or _not_available(offer.get("availability"))
                    )
                    or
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
                        "inventory_candidate_id": candidate.get("id"),
                        "product_id": identifiers.get("provider_product_id"),
                        "page_token": None,
                        "title": offer.get("title") or candidate.get("name"),
                        "merchant": offer.get("merchant") or "Saved offer",
                        "price": float(price),
                        "price_text": offer.get("price_text"),
                        "currency": currency,
                        "currency_source": offer.get("currency_source") or "saved_offer",
                        "url": url,
                        "source_url_type": offer.get("source_url_type"),
                        "thumbnail": safe_url(offer.get("thumbnail")),
                        "delivery": offer.get("delivery") or "Previously collected",
                        "rating": offer.get("rating"),
                        "reviews": offer.get("reviews"),
                        "condition": offer.get("condition") or "Not specified",
                        "price_observed_at": offer.get("price_observed_at"),
                        "price_source": offer.get("price_source"),
                        "price_confirmation": offer.get("price_confirmation"),
                        "identity_verified": offer.get("identity_verified", False),
                        "candidate_source": "local_inventory",
                        "inventory_features": dict(candidate.get("features", {})),
                        "inventory_evidence": dict(candidate.get("compatibility_evidence", {})),
                        "inventory_sanitization_issues": list(candidate.get("sanitization_issues", [])),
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
        selected = (
            verified_results + results + broad_results
            if _fallback_only
            else verified_results + (results or broad_results)
        )
        reverse = sort_by == 2
        def rank(row):
            return (
                0 if row in verified_results else 1,
                -row["price"] if reverse else row["price"],
                str(row["title"]),
                row["id"],
            )
        selected.sort(key=rank)
        # Saved snapshots can contain the same offer under many historical
        # candidate IDs. Deduplicate listings before the result limit, then
        # reserve space for different products rather than twenty aliases of
        # the cheapest incomplete case. This only diversifies results; it never
        # merges specifications between variants.
        listings = {}
        for row in selected:
            key = _same_offer_key(component, {"name": row["title"]}, row, currency)
            previous = listings.get(key)
            richer = bool(previous and
                _observation_time(row) == _observation_time(previous) and
                row.get("availability") == previous.get("availability") and
                len(row.get("inventory_evidence", {})) > len(previous.get("inventory_evidence", {})))
            if previous is None or _is_newer_offer(row, previous) or richer:
                listings[key] = row
        diversified, counts = [], {}
        for row in sorted(listings.values(), key=rank):
            if _not_available(row.get("availability")) or (
                (_fallback_only or min_price is not None or max_price is not None)
                and row.get("currency_source") in {"market_inferred_unverified", "market_inferred"}
            ):
                continue
            normalized = lambda value: re.sub(r"[^a-z0-9]", "", str(value or "").casefold())
            if row.get("gtin"):
                product = ("gtin", str(row["gtin"]).zfill(14))
            elif row.get("brand") and (row.get("mpn") or row.get("model_number")):
                product = (normalized(row["brand"]), normalized(row.get("mpn") or row["model_number"]))
            else:
                product = (row.get("inventory_candidate_id"),)
            if counts.get(product, 0) >= 2:
                continue
            counts[product] = counts.get(product, 0) + 1
            diversified.append(row)
            if len(diversified) >= limit:
                break
        return {
            "source": self.provider_name,
            "cached": True,
            "fetched_at": datetime.now(UTC).isoformat(),
            "component": component,
            "query": query,
            "country": country,
            "results": diversified,
        }

    def fallback_search(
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
        """Filter unusable saved offers before applying the fallback limit."""
        return self.search(
            query,
            component,
            country,
            limit,
            location=location,
            min_price=min_price,
            max_price=max_price,
            sort_by=sort_by,
            _fallback_only=True,
        )

    def product_details(self, page_token: str, country: str = "ca") -> dict:
        del page_token, country
        raise SearchError(
            "LOCAL_DETAILS_UNAVAILABLE",
            "The local provider reuses stored specifications instead of a commercial product-detail API.",
        )
