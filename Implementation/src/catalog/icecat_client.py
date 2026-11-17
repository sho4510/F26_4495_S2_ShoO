"""Exact-identifier Open Icecat product specification lookup."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx

ICECAT_API = "https://live.icecat.biz/api"


class IcecatError(Exception):
    """A safe error that never includes credentials or provider URLs."""


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


class IcecatClient:
    """Fetch one JSON datasheet by GTIN or exact brand and MPN."""

    def __init__(
        self,
        username: str | None = None,
        api_token: str | None = None,
        content_token: str | None = None,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_seconds: int = 30 * 24 * 60 * 60,
    ):
        self.username = (username or os.getenv("ICECAT_USERNAME") or "").strip()
        self.api_token = api_token or os.getenv("ICECAT_API_TOKEN") or ""
        self.content_token = (
            content_token or os.getenv("ICECAT_CONTENT_TOKEN") or ""
        )
        self.cache_dir = cache_dir
        self.transport = transport
        self.cache_seconds = cache_seconds

    @property
    def configured(self) -> bool:
        return bool(self.username or self.api_token)

    @staticmethod
    def can_lookup(identifiers: dict | None) -> bool:
        identifiers = identifiers or {}
        return bool(
            identifiers.get("gtin")
            or identifiers.get("brand") and identifiers.get("mpn")
        )

    @staticmethod
    def _specifications(data: dict) -> list[dict[str, str]]:
        rows = []
        for group in data.get("FeaturesGroups") or []:
            if not isinstance(group, dict):
                continue
            for item in group.get("Features") or []:
                if not isinstance(item, dict):
                    continue
                feature = item.get("Feature") or {}
                name = ((feature.get("Name") or {}).get("Value"))
                value = (
                    item.get("PresentationValue")
                    or item.get("LocalValue")
                    or item.get("RawValue")
                    or item.get("Value")
                )
                name, value = _text(name), _text(value)
                if name and value:
                    rows.append({"name": name[:300], "value": value[:1000]})
        return rows

    @staticmethod
    def _matches(identifiers: dict, general: dict) -> bool:
        gtin = re.sub(r"\D", "", str(identifiers.get("gtin") or ""))
        if gtin:
            actual = {
                re.sub(r"\D", "", str(value))
                for value in general.get("GTIN") or []
            }
            return gtin in actual
        return bool(
            _key(identifiers.get("brand"))
            and _key(identifiers.get("brand")) == _key(general.get("Brand"))
            and _key(identifiers.get("mpn"))
            == _key(general.get("BrandPartCode"))
        )

    def lookup(self, identifiers: dict, language: str = "EN") -> dict:
        if not self.configured:
            return {"configured": False, "found": False, "cached": False}
        if not self.can_lookup(identifiers):
            return {"configured": True, "found": False, "cached": False}
        params = {"lang": language.upper()}
        if not self.api_token:
            params["shopname"] = self.username
        if identifiers.get("gtin"):
            params["GTIN"] = str(identifiers["gtin"])
        else:
            params.update(
                {
                    "Brand": str(identifiers["brand"]),
                    "ProductCode": str(identifiers["mpn"]),
                }
            )
        identity = hashlib.sha256(
            json.dumps([language.upper(), params.get("GTIN"), params.get("Brand"), params.get("ProductCode")]).encode()
        ).hexdigest()
        path = self.cache_dir / f"{identity}.json" if self.cache_dir else None
        if path and path.is_file():
            try:
                cached = json.loads(path.read_text())
                if time.time() - cached["cached_at"] < self.cache_seconds:
                    return {**cached["result"], "cached": True}
            except (OSError, KeyError, TypeError, ValueError):
                pass
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["api-token"] = self.api_token
        if self.content_token:
            headers["content-token"] = self.content_token
        try:
            with httpx.Client(
                timeout=httpx.Timeout(30, connect=10),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = client.get(ICECAT_API, params=params, headers=headers)
            if response.status_code in (400, 404):
                result = {"configured": True, "found": False, "cached": False}
            elif response.status_code in (401, 403):
                raise IcecatError("Open Icecat authentication failed.")
            elif response.status_code >= 400 or len(response.content) > 8_000_000:
                raise IcecatError("Open Icecat could not return this datasheet.")
            else:
                payload = response.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                general = data.get("GeneralInfo") if isinstance(data, dict) else None
                if not isinstance(general, dict) or not self._matches(
                    identifiers, general
                ):
                    result = {
                        "configured": True,
                        "found": False,
                        "cached": False,
                    }
                else:
                    icecat_id = general.get("IcecatId")
                    result = {
                        "configured": True,
                        "found": True,
                        "cached": False,
                        "source_url": f"https://live.icecat.biz/api?lang={language.upper()}&icecat_id={icecat_id}",
                        "identifiers": {
                            "brand": general.get("Brand"),
                            "mpn": general.get("BrandPartCode"),
                            "gtin": (general.get("GTIN") or [None])[0],
                        },
                        "details": {
                            "product_results": {
                                "specifications": self._specifications(data)
                            }
                        },
                    }
        except IcecatError:
            raise
        except (httpx.HTTPError, TypeError, ValueError):
            raise IcecatError("Open Icecat is temporarily unavailable.") from None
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
