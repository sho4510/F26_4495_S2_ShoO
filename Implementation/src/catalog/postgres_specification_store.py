"""Durable PostgreSQL catalog for evidence-backed compatibility facts.

This implements the same public operations as the SQLite SpecificationStore.
The database URL is supplied by the host and must never be returned in API
responses or log messages.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from Implementation.src.catalog.specification_store import (
    COMPONENTS,
    SOURCE_PRIORITY,
    SpecificationIdentityConflict,
    SpecificationStore,
    _key,
    has_exact_identity,
    normalize_identifiers,
    sanitize_specifications,
)


class PostgresSpecificationStore:
    """Postgres implementation of lookup, upsert, search, and stats."""

    def __init__(self, database_url: str):
        if not isinstance(database_url, str) or not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("A PostgreSQL connection URL is required")
        self._database_url = database_url
        self._initialize()

    def _connect(self):
        return psycopg.connect(self._database_url, row_factory=dict_row, connect_timeout=10)

    def _initialize(self) -> None:
        statements = (
            """CREATE TABLE IF NOT EXISTS component_specifications (
                spec_id TEXT PRIMARY KEY,
                component TEXT NOT NULL,
                brand TEXT, brand_key TEXT, mpn TEXT, mpn_key TEXT,
                gtin TEXT, provider_product_id TEXT, model TEXT, model_key TEXT,
                features_json TEXT NOT NULL, evidence_json TEXT NOT NULL,
                source_type TEXT NOT NULL, source_url TEXT, status TEXT NOT NULL,
                retrieved_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )""",
            "CREATE UNIQUE INDEX IF NOT EXISTS specs_gtin ON component_specifications(component, gtin) WHERE gtin IS NOT NULL",
            "CREATE UNIQUE INDEX IF NOT EXISTS specs_brand_mpn ON component_specifications(component, brand_key, mpn_key) WHERE brand_key IS NOT NULL AND mpn_key IS NOT NULL",
            "CREATE UNIQUE INDEX IF NOT EXISTS specs_provider_product ON component_specifications(component, provider_product_id) WHERE provider_product_id IS NOT NULL",
            "CREATE INDEX IF NOT EXISTS specs_brand_model ON component_specifications(component, brand_key, model_key)",
        )
        with self._connect() as connection:
            # Serialize schema creation if multiple app instances start together.
            connection.execute("SELECT pg_advisory_xact_lock(hashtext('pc_component_specifications'))")
            for statement in statements:
                connection.execute(statement)

    @staticmethod
    def _public(row: dict[str, Any]) -> dict[str, Any]:
        return SpecificationStore._public(row)

    @staticmethod
    def _candidates(connection, component: str, identifiers: dict[str, str]) -> list[dict]:
        clauses, parameters = [], [component]
        if identifiers.get("gtin"):
            clauses.append("gtin = %s")
            parameters.append(identifiers["gtin"])
        if identifiers.get("provider_product_id"):
            clauses.append("provider_product_id = %s")
            parameters.append(identifiers["provider_product_id"])
        brand_key = _key(identifiers.get("brand"))
        mpn_key = _key(identifiers.get("mpn"))
        model_key = _key(identifiers.get("model"))
        if brand_key and mpn_key:
            clauses.append("(brand_key = %s AND mpn_key = %s)")
            parameters.extend([brand_key, mpn_key])
        if brand_key and model_key:
            clauses.append("(brand_key = %s AND model_key = %s)")
            parameters.extend([brand_key, model_key])
        if not clauses:
            return []
        return connection.execute(
            "SELECT * FROM component_specifications WHERE component = %s AND ("
            + " OR ".join(clauses) + ") ORDER BY spec_id", parameters
        ).fetchall()

    @staticmethod
    def _conflicts(known: dict[str, str], incoming: dict[str, str]) -> bool:
        return any(
            known.get(name) and incoming.get(name)
            and _key(known[name]) != _key(incoming[name])
            for name in ("brand", "mpn", "gtin")
        )

    def lookup(self, component: str, identifiers: dict[str, object] | None) -> dict | None:
        if component not in COMPONENTS:
            return None
        identifiers = normalize_identifiers(identifiers)
        with self._connect() as connection:
            matches = []
            for row in self._candidates(connection, component, identifiers):
                record = self._public(row)
                if self._conflicts(record["identifiers"], identifiers):
                    continue
                known = record["identifiers"]
                # Different provider IDs can refer to the same SKU, but only
                # when independently matched by GTIN or brand plus MPN.
                if (known.get("provider_product_id") and identifiers.get("provider_product_id")
                        and known["provider_product_id"] != identifiers["provider_product_id"]
                        and not (known.get("gtin") and known["gtin"] == identifiers.get("gtin")
                                 or known.get("brand") and known.get("mpn") and identifiers.get("brand") and identifiers.get("mpn")
                                 and _key(known["brand"]) == _key(identifiers["brand"])
                                 and _key(known["mpn"]) == _key(identifiers["mpn"]))):
                    continue
                matches.append(record)
        # A model name alone is not a unique key: ambiguous results are not a match.
        return matches[0] if len(matches) == 1 else None

    def upsert(self, component: str, identifiers: dict[str, object], features: dict[str, object],
               evidence: dict[str, object] | None = None, *, source_type: str,
               source_url: str | None = None, status: str = "PARTIAL_SPECIFICATIONS",
               retrieved_at: str | None = None) -> dict:
        if component not in COMPONENTS:
            raise ValueError(f"Unsupported component: {component}")
        identifiers = normalize_identifiers(identifiers)
        if not has_exact_identity(identifiers):
            raise ValueError("A provider product ID, GTIN, or brand with MPN/model is required")
        features, evidence, issues = sanitize_specifications(component, features, dict(evidence or {}), identifiers)
        now = datetime.now(UTC).isoformat()
        retrieved_at = retrieved_at or now
        with self._connect() as connection:
            # One transaction covers identity matching, evidence priority, and
            # write, so concurrent jobs cannot lose fields or race unique keys.
            connection.execute("SELECT pg_advisory_xact_lock(hashtext('pc_component_specifications'))")
            candidates = [self._public(row) for row in self._candidates(connection, component, identifiers)]
            matches = []
            for record in candidates:
                known = record["identifiers"]
                same_gtin = bool(known.get("gtin") and known.get("gtin") == identifiers.get("gtin"))
                same_sku = bool(known.get("brand") and known.get("mpn") and identifiers.get("brand") and identifiers.get("mpn")
                    and _key(known["brand"]) == _key(identifiers["brand"]) and _key(known["mpn"]) == _key(identifiers["mpn"]))
                same_provider = bool(known.get("provider_product_id") and known.get("provider_product_id") == identifiers.get("provider_product_id"))
                same_model_only = bool(not known.get("mpn") and not identifiers.get("mpn")
                    and known.get("brand") and known.get("model") and identifiers.get("brand") and identifiers.get("model")
                    and _key(known["brand"]) == _key(identifiers["brand"]) and _key(known["model"]) == _key(identifiers["model"]))
                if self._conflicts(known, identifiers):
                    # Shared unique keys cannot be inserted as a new record;
                    # reject the observation rather than mix product variants.
                    if same_gtin or same_sku or same_provider:
                        raise SpecificationIdentityConflict("Conflicting explicit product identifiers")
                    continue
                if same_gtin or same_sku or same_provider or same_model_only:
                    matches.append(record)
            if len(matches) > 1:
                raise SpecificationIdentityConflict("Identifiers resolve to more than one product")
            existing = matches[0] if matches else None
            previous_ids = existing["identifiers"] if existing else {}
            merged_ids = dict(previous_ids)
            for key, value in identifiers.items():
                if key not in merged_ids:
                    merged_ids[key] = value
            merged_features = dict(existing["features"] if existing else {})
            merged_evidence = dict(existing["evidence"] if existing else {})
            priority = SOURCE_PRIORITY.get(source_type, 0)
            for name, value in features.items():
                if value is None:
                    continue
                previous_source = (merged_evidence.get(name) or {}).get("source_type")
                if name not in merged_features or priority >= SOURCE_PRIORITY.get(previous_source, 0):
                    field_evidence = dict(evidence.get(name) or {})
                    field_evidence.setdefault("source_type", source_type)
                    field_evidence.setdefault("source_url", source_url)
                    field_evidence.setdefault("retrieved_at", retrieved_at)
                    merged_features[name] = value
                    merged_evidence[name] = field_evidence
            identity = (merged_ids.get("gtin") or merged_ids.get("provider_product_id")
                        or ":".join([merged_ids.get("brand", ""), merged_ids.get("mpn") or merged_ids.get("model", "")]))
            spec_id = existing["spec_id"] if existing else hashlib.sha256(f"{component}:{identity}".encode()).hexdigest()[:24]
            effective_source = (source_type if not existing or priority >= SOURCE_PRIORITY.get(existing.get("source_type"), 0) else existing["source_type"])
            effective_url = source_url if effective_source == source_type and source_url else existing.get("source_url") if existing else source_url
            effective_status = "SOURCE_CONFIRMED" if status == "SOURCE_CONFIRMED" or existing and existing["status"] == "SOURCE_CONFIRMED" else "PARTIAL_SPECIFICATIONS"
            payload = (spec_id, component, merged_ids.get("brand"), _key(merged_ids.get("brand")), merged_ids.get("mpn"), _key(merged_ids.get("mpn")),
                merged_ids.get("gtin"), merged_ids.get("provider_product_id"), merged_ids.get("model"), _key(merged_ids.get("model")),
                json.dumps(merged_features, sort_keys=True, ensure_ascii=False, allow_nan=False),
                json.dumps(merged_evidence, sort_keys=True, ensure_ascii=False, allow_nan=False),
                effective_source, effective_url, effective_status, retrieved_at, now)
            row = connection.execute("""
                INSERT INTO component_specifications (spec_id, component, brand, brand_key, mpn, mpn_key, gtin,
                    provider_product_id, model, model_key, features_json, evidence_json,
                    source_type, source_url, status, retrieved_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (spec_id) DO UPDATE SET
                    brand=EXCLUDED.brand, brand_key=EXCLUDED.brand_key, mpn=EXCLUDED.mpn, mpn_key=EXCLUDED.mpn_key,
                    gtin=EXCLUDED.gtin, provider_product_id=EXCLUDED.provider_product_id, model=EXCLUDED.model,
                    model_key=EXCLUDED.model_key, features_json=EXCLUDED.features_json, evidence_json=EXCLUDED.evidence_json,
                    source_type=EXCLUDED.source_type, source_url=EXCLUDED.source_url, status=EXCLUDED.status,
                    retrieved_at=EXCLUDED.retrieved_at, updated_at=EXCLUDED.updated_at
                RETURNING *
            """, payload).fetchone()
        result = self._public(row)
        for issue in issues:
            if issue not in result["sanitization_issues"]:
                result["sanitization_issues"].append(issue)
        return result

    def search(self, component: str | None = None, query: str = "", limit: int = 50) -> list[dict]:
        if component is not None and component not in COMPONENTS:
            return []
        query_key = _key(query)
        where, parameters = [], []
        if component:
            where.append("component = %s")
            parameters.append(component)
        if query_key:
            terms = ["brand_key LIKE %s", "mpn_key LIKE %s", "model_key LIKE %s", "provider_product_id LIKE %s"]
            pattern = f"%{query_key}%"
            parameters.extend([pattern, pattern, pattern, f"%{query}%"])
            digits = re.sub(r"\D", "", query)
            if digits:
                terms.append("gtin LIKE %s")
                parameters.append(f"%{digits}%")
            where.append("(" + " OR ".join(terms) + ")")
        statement = "SELECT * FROM component_specifications"
        if where:
            statement += " WHERE " + " AND ".join(where)
        statement += " ORDER BY component, brand_key, model_key LIMIT %s"
        parameters.append(max(1, min(int(limit), 200)))
        with self._connect() as connection:
            return [self._public(row) for row in connection.execute(statement, parameters).fetchall()]

    def stats(self) -> dict:
        with self._connect() as connection:
            rows = connection.execute("SELECT component, COUNT(*) AS count FROM component_specifications GROUP BY component").fetchall()
        return {"database": "postgresql", "records": sum(row["count"] for row in rows),
                "by_component": {row["component"]: row["count"] for row in rows}}
