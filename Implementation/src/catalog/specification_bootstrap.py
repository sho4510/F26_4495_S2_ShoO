"""Initialize a PostgreSQL catalog without overwriting existing records."""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
from pathlib import Path

import psycopg

from Implementation.src.catalog.migrate_sqlite_to_postgres import migrate_rows, read_snapshot


def bootstrap_catalog(database_url: str, bundled_sqlite: Path) -> dict:
    """Import a temporary snapshot and bundled SQLite rows, preserving conflicts.

    The optional snapshot is split into environment-variable chunks so it can
    be transported without making the PostgreSQL instance publicly accessible.
    Existing rows are never replaced. The normal steady state has no chunks.
    """
    raw_count = os.getenv("SPECIFICATION_SNAPSHOT_PARTS", "0")
    try:
        count = int(raw_count)
    except ValueError:
        raise ValueError("Invalid specification snapshot configuration") from None
    if count < 0 or count > 20:
        raise ValueError("Invalid specification snapshot configuration")
    results = {}
    if count:
        chunks = [os.getenv(f"SPECIFICATION_SNAPSHOT_PART_{i}", "") for i in range(1, count + 1)]
        if not all(chunks):
            raise ValueError("Specification snapshot is incomplete")
        try:
            payload = json.loads(gzip.decompress(base64.b64decode("".join(chunks), validate=True)))
        except (ValueError, OSError, EOFError):
            raise ValueError("Specification snapshot cannot be decoded") from None
        snapshots = ([{"origin": "imported_snapshot", "records": payload}]
                     if isinstance(payload, list) else payload.get("snapshots")
                     if isinstance(payload, dict) else None)
        if (not isinstance(snapshots, list) or not snapshots or len(snapshots) > 10
                or any(not isinstance(item, dict) or not isinstance(item.get("origin"), str)
                       or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", item["origin"])
                       or not isinstance(item.get("records"), list) for item in snapshots)
                or len({item["origin"] for item in snapshots}) != len(snapshots)
                or sum(len(item["records"]) for item in snapshots) > 100_000):
            raise ValueError("Invalid specification snapshot records")
        for item in snapshots:
            with psycopg.connect(database_url, connect_timeout=10) as connection:
                name = "snapshot" if item["origin"] == "imported_snapshot" else "snapshot_" + item["origin"]
                results[name] = migrate_rows(connection, item["records"], skip_conflicts=True,
                                             origin=item["origin"])
    if bundled_sqlite.is_file():
        rows = read_snapshot(bundled_sqlite)
        with psycopg.connect(database_url, connect_timeout=10) as connection:
            results["bundled"] = migrate_rows(connection, rows, skip_conflicts=True,
                                              origin="bundled_seed")
    return results
