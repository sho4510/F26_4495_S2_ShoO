"""Persistent, evidence-backed compatibility specifications.

Records are resolved only by explicit product identifiers.  Product titles are
not accepted as compatibility evidence because visually similar variants can
have different dimensions, connectors, sockets, or BIOS support.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from Implementation.src.catalog.storage_interface import storage_interfaces

COMPONENTS = {
    "CPU",
    "GPU",
    "Motherboard",
    "RAM",
    "SSD",
    "PSU",
    "Case",
    "Cooler",
}


class SpecificationIdentityConflict(ValueError):
    """An observation cannot be safely attached to a catalog product."""

SOURCE_PRIORITY = {
    "manual_verified": 100,
    "manufacturer": 90,
    # Preserve priority for records previously saved by the retired provider.
    "searchapi_google_product": 50,
    # Retained so previously persisted evidence remains readable.
    "serpapi_immersive_product": 50,
    "retailer": 30,
    # ScraperAPI returns retailer/product-page evidence.  Keep it below a
    # manufacturer or manually verified value, but above an unclassified
    # source so a successful enrichment can actually fill missing fields.
    "scraperapi_amazon_product": 40,
    "scraperapi_google_product": 40,
    "scraperapi_product": 40,
    "provider_product": 0,
}


def _text(value: object) -> str | None:
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return None
    result = re.sub(r"\s+", " ", str(value)).strip()
    return result[:500] if result else None


def _key(value: object) -> str | None:
    value = _text(value)
    if value is None:
        return None
    result = re.sub(r"[^a-z0-9]+", "", value.casefold())
    return result or None


def _gtin(value: object) -> str | None:
    value = _text(value)
    if value is None:
        return None
    digits = re.sub(r"\D", "", value)
    return digits if len(digits) in {8, 12, 13, 14} else None


def normalize_identifiers(value: dict[str, object] | None) -> dict[str, str]:
    value = value or {}
    result = {}
    for name in ("brand", "mpn", "model", "provider_product_id"):
        item = _text(value.get(name))
        if item:
            result[name] = item
    gtin = _gtin(value.get("gtin"))
    if gtin:
        result["gtin"] = gtin
    return result


def has_exact_identity(identifiers: dict[str, object] | None) -> bool:
    identifiers = normalize_identifiers(identifiers)
    return bool(
        identifiers.get("gtin")
        or identifiers.get("provider_product_id")
        or identifiers.get("brand")
        and (identifiers.get("mpn") or identifiers.get("model"))
    )


def sanitize_specifications(
    component: str,
    features: dict[str, object] | None,
    evidence: dict[str, object] | None,
    identifiers: dict[str, object] | None,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, str]]]:
    """Remove or correct specification claims unsupported by their evidence.

    Returns copies and explanatory issues; it does not infer a replacement slot
    width.  An exact catalog SKU is not proof that a separate seller offer is
    that SKU, so callers must verify offer identity independently.
    """
    cleaned = dict(features or {})
    sources = dict(evidence or {})
    issues: list[dict[str, str]] = []
    if component == "Motherboard" and "required_power_connectors" in cleaned:
        field = "required_power_connectors"
        connectors = cleaned[field]
        source = sources.get(field)
        label = re.sub(r"[^a-z0-9]+", " ", str(source.get("source_label") or "").casefold()).strip() if isinstance(source, dict) else ""
        value = str(source.get("source_value") or "") if isinstance(source, dict) else ""
        counts = {
            re.sub(r"[^a-z0-9]+", "", str(key).casefold()): count
            for key, count in connectors.items()
        } if isinstance(connectors, dict) else {}
        main = any("24" in key and isinstance(count, (int, float)) and not isinstance(count, bool) and count > 0
                   for key, count in counts.items())
        cpu = any(("eps" in key or "cpu" in key or "atx12v" in key)
                  and ("8" in key or "4" in key)
                  and isinstance(count, (int, float)) and not isinstance(count, bool) and count > 0
                  for key, count in counts.items())
        # A main-connector-only label/value cannot substantiate CPU/EPS power,
        # even if a previously assembled map appears to contain it.
        source_incomplete = bool(value) and not re.search(
            r"(?<!\d)(?:4|8)\s*[- ]?pin|(?<!\d)4\s*\+\s*4\s*[- ]?pin",
            value, re.IGNORECASE,
        )
        main_only_label = bool(re.search(r"\bmain\s+power\s+connector", label))
        if not main or not cpu or source_incomplete or main_only_label:
            cleaned.pop(field, None)
            sources.pop(field, None)
            issues.append({
                "field": field,
                "code": "MOTHERBOARD_POWER_CONNECTORS_INCOMPLETE",
                "message": "The source does not establish the complete motherboard and CPU power connector requirements; verify both.",
            })
    if component == "RAM" and cleaned.get("capacity_gb") == 32:
        source = sources.get("capacity_gb")
        url = str(source.get("source_url") or "") if isinstance(source, dict) else ""
        try:
            parsed = urlsplit(url)
            hostname, path = (parsed.hostname or "").casefold(), parsed.path
        except ValueError:
            hostname, path = "", ""
        # This exact manufacturer page describes a 16 GB kit, while the
        # observation claims 32 GB. It is not evidence that this unidentified
        # listing is the 16 GB SKU either: leave its capacity unknown.
        if hostname in {"corsair.com", "www.corsair.com"} and re.match(
            r"^/us/en/p/memory/cmw16gx4m2c3200c16(?:/|$)", path, re.I
        ):
            cleaned.pop("capacity_gb", None)
            sources.pop("capacity_gb", None)
            issues.append({
                "field": "capacity_gb",
                "code": "RAM_CAPACITY_SOURCE_CONFLICT",
                "message": "The recorded capacity conflicts with the cited manufacturer SKU; verify the exact kit and capacity.",
            })
    if component == "Case":
        slot_source = sources.get("max_gpu_slots")
        slot_label = re.sub(r"[^a-z0-9]+", " ", str(slot_source.get("source_label") or "").casefold()).strip() if isinstance(slot_source, dict) else ""
        if "max_gpu_slots" in cleaned and re.search(r"\bexpansion\s+slots?\b", slot_label):
            cleaned.pop("max_gpu_slots", None)
            sources.pop("max_gpu_slots", None)
            issues.append({
                "field": "max_gpu_slots",
                "code": "CASE_EXPANSION_SLOTS_NOT_GPU_CLEARANCE",
                "message": "The case expansion-slot count does not establish maximum GPU thickness; verify GPU clearance.",
            })
        # These values describe space *inside* a desktop PC enclosure.
        # More than two metres indicates corrupt units or a bad extraction;
        # do not try to guess the intended value from the source text.
        for field in ("max_gpu_length_mm", "max_cooler_height_mm", "max_psu_length_mm"):
            value = cleaned.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and (
                not math.isfinite(value) or value > 2000
            ):
                cleaned.pop(field, None)
                sources.pop(field, None)
                issues.append({
                    "field": field,
                    "code": "CASE_CLEARANCE_IMPLAUSIBLE",
                    "message": "The recorded case clearance is non-finite or over 2,000 mm; verify the actual specification and units.",
                })
    if component in {"Motherboard", "SSD"}:
        field = "storage_interfaces" if component == "Motherboard" else "interface"
        source = sources.get(field)
        if field in cleaned and isinstance(source, dict) and source.get("source_value"):
            explicit = storage_interfaces(str(source["source_value"]))
            corrected: object = explicit if component == "Motherboard" else (explicit[0] if len(explicit) == 1 else None)
            if not corrected:
                cleaned.pop(field, None)
                sources.pop(field, None)
            else:
                cleaned[field] = corrected
            if corrected != (features or {}).get(field):
                issues.append({
                    "field": field,
                    "code": "STORAGE_INTERFACE_EVIDENCE_MISMATCH",
                    "message": "The stored storage-interface claim was limited to what its recorded source explicitly supports; verify ambiguous M.2, SATA, and NVMe support.",
                })
    if component != "GPU":
        return cleaned, sources, issues
    slot_source = sources.get("slots")
    if "slots" in cleaned and isinstance(slot_source, dict):
        label = str(slot_source.get("source_label") or "")
        value = str(slot_source.get("source_value") or "")
        text = f"{label} {value}"
        lane_width = re.search(r"\b(?:x\s*(?:1|4|8|16)|(?:1|4|8|16)\s*x)\b", text, re.I)
        interface = re.search(r"\bpci(?:e|[ -]?express)\b", text, re.I)
        physical_width = re.search(r"\b(\d+(?:[.,]\d+)?)\s*[- ]?slots?\b", value, re.I)
        if lane_width and interface and not physical_width:
            cleaned.pop("slots", None)
            sources.pop("slots", None)
            issues.append({
                "field": "slots",
                "code": "GPU_SLOT_WIDTH_IS_PCIE_LANES",
                "message": "PCIe lane width does not establish physical graphics-card thickness; verify the exact board's slot width.",
            })
        elif physical_width and isinstance(cleaned["slots"], (int, float)) and not isinstance(cleaned["slots"], bool) and float(cleaned["slots"]) != float(physical_width.group(1).replace(",", ".")):
            cleaned.pop("slots", None)
            sources.pop("slots", None)
            issues.append({
                "field": "slots",
                "code": "GPU_SLOT_WIDTH_EVIDENCE_MISMATCH",
                "message": "The cached graphics-card slot width disagrees with its recorded evidence; verify it before use.",
            })
    ids = normalize_identifiers(identifiers)
    if not (ids.get("gtin") or ids.get("brand") and ids.get("mpn")):
        issues.append({
            "field": "identifiers",
            "code": "GPU_BOARD_IDENTITY_UNVERIFIED",
            "message": "The exact GPU board variant requires independent GTIN or brand and MPN confirmation.",
        })
    return cleaned, sources, issues


class SpecificationStore:
    """Small SQLite catalog shared by collection jobs and API processes."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 20000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS component_specifications (
                    spec_id TEXT PRIMARY KEY,
                    component TEXT NOT NULL,
                    brand TEXT,
                    brand_key TEXT,
                    mpn TEXT,
                    mpn_key TEXT,
                    gtin TEXT,
                    provider_product_id TEXT,
                    model TEXT,
                    model_key TEXT,
                    features_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_url TEXT,
                    status TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS specs_gtin
                    ON component_specifications(component, gtin)
                    WHERE gtin IS NOT NULL;
                CREATE UNIQUE INDEX IF NOT EXISTS specs_brand_mpn
                    ON component_specifications(component, brand_key, mpn_key)
                    WHERE brand_key IS NOT NULL AND mpn_key IS NOT NULL;
                CREATE INDEX IF NOT EXISTS specs_brand_model
                    ON component_specifications(component, brand_key, model_key);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(component_specifications)"
                )
            }
            if "provider_product_id" not in columns:
                connection.execute(
                    "ALTER TABLE component_specifications ADD COLUMN provider_product_id TEXT"
                )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS specs_provider_product
                ON component_specifications(component, provider_product_id)
                WHERE provider_product_id IS NOT NULL
                """
            )

    @staticmethod
    def _public(row: sqlite3.Row) -> dict[str, Any]:
        result = {
            "spec_id": row["spec_id"],
            "component": row["component"],
            "identifiers": {
                name: row[name]
                for name in (
                    "brand",
                    "mpn",
                    "gtin",
                    "model",
                    "provider_product_id",
                )
                if row[name]
            },
            "features": json.loads(row["features_json"]),
            "evidence": json.loads(row["evidence_json"]),
            "source_type": row["source_type"],
            "source_url": row["source_url"],
            "status": row["status"],
            "retrieved_at": row["retrieved_at"],
            "updated_at": row["updated_at"],
        }
        result["features"], result["evidence"], result["sanitization_issues"] = sanitize_specifications(
            result["component"], result["features"], result["evidence"], result["identifiers"]
        )
        return result

    def lookup(
        self, component: str, identifiers: dict[str, object] | None
    ) -> dict | None:
        if component not in COMPONENTS:
            return None
        identifiers = normalize_identifiers(identifiers)
        clauses: list[tuple[str, tuple[object, ...]]] = []
        if identifiers.get("gtin"):
            clauses.append(("gtin = ?", (identifiers["gtin"],)))
        if identifiers.get("provider_product_id"):
            clauses.append(
                (
                    "provider_product_id = ?",
                    (identifiers["provider_product_id"],),
                )
            )
        brand_key = _key(identifiers.get("brand"))
        mpn_key = _key(identifiers.get("mpn"))
        model_key = _key(identifiers.get("model"))
        if brand_key and mpn_key:
            clauses.append(("brand_key = ? AND mpn_key = ?", (brand_key, mpn_key)))
        if brand_key and model_key:
            clauses.append(("brand_key = ? AND model_key = ?", (brand_key, model_key)))
        with self._connect() as connection:
            for clause, parameters in clauses:
                row = connection.execute(
                    f"SELECT * FROM component_specifications WHERE component = ? AND {clause} LIMIT 1",
                    (component, *parameters),
                ).fetchone()
                if row is not None:
                    record = self._public(row)
                    known = record["identifiers"]
                    # A matching provider ID must not override conflicting product
                    # identifiers from another source. Different model labels may
                    # be aliases, so only compare explicit unambiguous identifiers.
                    conflicts = any(
                        identifiers.get(name)
                        and known.get(name)
                        and _key(identifiers[name]) != _key(known[name])
                        for name in ("brand", "mpn", "gtin", "provider_product_id")
                    )
                    if not conflicts:
                        return record
        return None

    def _lookup_merge_target(
        self, component: str, identifiers: dict[str, str]
    ) -> dict | None:
        """Find the row that a new observation must merge into.

        ``lookup`` deliberately rejects conflicting identifiers because it is
        used to prove that a candidate matches a catalog item.  Persistence has
        a different job: SQLite also has a unique ``(component, brand, mpn)``
        key, so two observations of the same SKU (for example one with a
        provider id and one with a GTIN) must be merged rather than causing the
        entire collection job to fail.  We only merge on explicit identifiers;
        a free-form title is never enough.
        """
        clauses: list[tuple[str, tuple[object, ...]]] = []
        if identifiers.get("gtin"):
            clauses.append(("gtin = ?", (identifiers["gtin"],)))
        if identifiers.get("provider_product_id"):
            clauses.append(
                ("provider_product_id = ?", (identifiers["provider_product_id"],))
            )
        brand_key = _key(identifiers.get("brand"))
        mpn_key = _key(identifiers.get("mpn"))
        if brand_key and mpn_key:
            clauses.append(
                ("brand_key = ? AND mpn_key = ?", (brand_key, mpn_key))
            )
        model_key = _key(identifiers.get("model"))
        if brand_key and model_key:
            clauses.append(
                ("brand_key = ? AND model_key = ?", (brand_key, model_key))
            )
        with self._connect() as connection:
            for clause, parameters in clauses:
                row = connection.execute(
                    f"SELECT * FROM component_specifications WHERE component = ? AND {clause} LIMIT 1",
                    (component, *parameters),
                ).fetchone()
                if row is not None:
                    return self._public(row)
        return None

    @staticmethod
    def _priority(source_type: object) -> int:
        return SOURCE_PRIORITY.get(str(source_type or ""), 0)

    def upsert(
        self,
        component: str,
        identifiers: dict[str, object],
        features: dict[str, object],
        evidence: dict[str, object] | None = None,
        *,
        source_type: str,
        source_url: str | None = None,
        status: str = "PARTIAL_SPECIFICATIONS",
        retrieved_at: str | None = None,
    ) -> dict:
        if component not in COMPONENTS:
            raise ValueError(f"Unsupported component: {component}")
        identifiers = normalize_identifiers(identifiers)
        if not has_exact_identity(identifiers):
            raise ValueError(
                "A provider product ID, GTIN, or brand with MPN/model is required"
            )
        incoming_identifiers = dict(identifiers)
        evidence = dict(evidence or {})
        features, evidence, incoming_issues = sanitize_specifications(
            component, features, evidence, identifiers
        )
        now = datetime.now(UTC).isoformat()
        retrieved_at = retrieved_at or now
        # Use the strict resolver first.  If a record is already present under
        # the unique brand+MPN key but carries a different provider id/GTIN,
        # fall back to the persistence resolver so refresh jobs remain
        # idempotent and do not die on SQLite UNIQUE constraints.
        existing = self.lookup(component, identifiers)
        if existing is None:
            existing = self._lookup_merge_target(component, identifiers)

        merged_features = dict(existing["features"] if existing else {})
        merged_evidence = dict(existing["evidence"] if existing else {})
        incoming_priority = self._priority(source_type)
        for name, value in features.items():
            if value is None:
                continue
            old_source = (merged_evidence.get(name) or {}).get("source_type")
            if name not in merged_features or incoming_priority >= self._priority(
                old_source
            ):
                merged_features[name] = value
                field_evidence = dict(evidence.get(name) or {})
                field_evidence.setdefault("source_type", source_type)
                field_evidence.setdefault("source_url", source_url)
                field_evidence.setdefault("retrieved_at", retrieved_at)
                merged_evidence[name] = field_evidence

        previous_identifiers = existing["identifiers"] if existing else {}
        # Do not replace an established explicit identifier with a conflicting
        # observation.  Fill only missing fields; the row's primary identity is
        # preserved while evidence from both observations is retained.
        identifiers = dict(previous_identifiers)
        for name, value in incoming_identifiers.items():
            if value and name not in identifiers:
                identifiers[name] = value
        identity = (
            identifiers.get("gtin")
            or identifiers.get("provider_product_id")
            or ":".join(
                [
                    identifiers.get("brand", ""),
                    identifiers.get("mpn") or identifiers.get("model", ""),
                ]
            )
        )
        spec_id = (
            existing["spec_id"]
            if existing
            else hashlib.sha256(f"{component}:{identity}".encode()).hexdigest()[:24]
        )
        effective_source = (
            source_type
            if not existing
            or incoming_priority >= self._priority(existing.get("source_type"))
            else existing["source_type"]
        )
        effective_url = source_url or (existing.get("source_url") if existing else None)
        effective_status = (
            "SOURCE_CONFIRMED"
            if status == "SOURCE_CONFIRMED"
            or existing
            and existing["status"] == "SOURCE_CONFIRMED"
            else "PARTIAL_SPECIFICATIONS"
        )
        payload = (
            spec_id,
            component,
            identifiers.get("brand"),
            _key(identifiers.get("brand")),
            identifiers.get("mpn"),
            _key(identifiers.get("mpn")),
            identifiers.get("gtin"),
            identifiers.get("provider_product_id"),
            identifiers.get("model"),
            _key(identifiers.get("model")),
            json.dumps(
                merged_features, sort_keys=True, ensure_ascii=False, allow_nan=False
            ),
            json.dumps(
                merged_evidence, sort_keys=True, ensure_ascii=False, allow_nan=False
            ),
            effective_source,
            effective_url,
            effective_status,
            retrieved_at,
            now,
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO component_specifications (
                    spec_id, component, brand, brand_key, mpn, mpn_key, gtin,
                    provider_product_id, model, model_key, features_json,
                    evidence_json, source_type, source_url, status, retrieved_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(spec_id) DO UPDATE SET
                    brand=excluded.brand, brand_key=excluded.brand_key,
                    mpn=excluded.mpn, mpn_key=excluded.mpn_key, gtin=excluded.gtin,
                    provider_product_id=excluded.provider_product_id,
                    model=excluded.model, model_key=excluded.model_key,
                    features_json=excluded.features_json,
                    evidence_json=excluded.evidence_json,
                    source_type=excluded.source_type, source_url=excluded.source_url,
                    status=excluded.status, retrieved_at=excluded.retrieved_at,
                    updated_at=excluded.updated_at
                """,
                payload,
            )
        result = self.lookup(component, identifiers)
        if result is None:  # Defensive: the just-written exact identity must resolve.
            raise RuntimeError("Saved specification could not be resolved")
        for issue in incoming_issues:
            if issue not in result["sanitization_issues"]:
                result["sanitization_issues"].append(issue)
        return result

    def search(
        self, component: str | None = None, query: str = "", limit: int = 50
    ) -> list[dict]:
        if component is not None and component not in COMPONENTS:
            return []
        query_key = _key(query)
        where, parameters = [], []
        if component:
            where.append("component = ?")
            parameters.append(component)
        if query_key:
            where.append(
                "(brand_key LIKE ? OR mpn_key LIKE ? OR model_key LIKE ? "
                "OR gtin LIKE ? OR provider_product_id LIKE ?)"
            )
            pattern = f"%{query_key}%"
            parameters.extend(
                [
                    pattern,
                    pattern,
                    pattern,
                    f"%{re.sub(r'\D', '', query)}%",
                    f"%{query}%",
                ]
            )
        statement = "SELECT * FROM component_specifications"
        if where:
            statement += " WHERE " + " AND ".join(where)
        statement += " ORDER BY component, brand_key, model_key LIMIT ?"
        parameters.append(max(1, min(int(limit), 200)))
        with self._connect() as connection:
            return [
                self._public(row) for row in connection.execute(statement, parameters)
            ]

    def stats(self) -> dict:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT component, COUNT(*) AS count FROM component_specifications GROUP BY component"
            ).fetchall()
            total = connection.execute(
                "SELECT COUNT(*) FROM component_specifications"
            ).fetchone()[0]
        return {
            "database": self.path.name,
            "records": total,
            "by_component": {row["component"]: row["count"] for row in rows},
        }
