"""Copy specification records from SQLite to PostgreSQL without merging them.

The target schema must already exist. The PostgreSQL connection string is read
from SPECIFICATION_DATABASE_URL, never printed or accepted as a command-line argument. A
SQLite read transaction includes any committed WAL data, unlike copying only
the database file. Conflicts abort the entire import; existing rows are never
overwritten. Use --dry-run to inspect the proposed transfer and conflicts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any


IMPLEMENTATION = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = IMPLEMENTATION / "data/catalog/component_specs.sqlite3"
COLUMNS = (
    "spec_id", "component", "brand", "brand_key", "mpn", "mpn_key", "gtin",
    "provider_product_id", "model", "model_key", "features_json", "evidence_json",
    "source_type", "source_url", "status", "retrieved_at", "updated_at",
)
JSON_COLUMNS = {"features_json", "evidence_json"}


def read_snapshot(path: Path) -> list[dict[str, Any]]:
    """Read a consistent, read-only snapshot without creating a missing file."""
    path = path.expanduser().resolve(strict=True)
    uri = path.as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as source:
        source.row_factory = sqlite3.Row
        source.execute("BEGIN")
        columns = ", ".join(COLUMNS)
        rows = [dict(row) for row in source.execute(
            f"SELECT {columns} FROM component_specifications ORDER BY spec_id"
        )]
        for row in rows:
            if not row["spec_id"] or not row["component"]:
                raise ValueError("The source contains a record without an ID or component")
            for name in JSON_COLUMNS:
                if not isinstance(json.loads(row[name]), dict):
                    raise ValueError(f"Source {name} must be a JSON object")
        return rows


def _same_record(existing: Any, incoming: dict[str, Any]) -> bool:
    values = (existing[name] for name in COLUMNS) if isinstance(existing, dict) else existing
    for name, old in zip(COLUMNS, values, strict=True):
        new = incoming[name]
        if name in JSON_COLUMNS:
            old = json.loads(old) if isinstance(old, str) else old
            new = json.loads(new) if isinstance(new, str) else new
        if old != new:
            return False
    return True


def migrate_rows(connection: Any, rows: list[dict[str, Any]], *, dry_run: bool = False,
                 skip_conflicts: bool = False, origin: str = "sqlite_snapshot") -> dict:
    """Archive exact source rows and insert nonconflicting active rows atomically.

    The destination is expected to have the same named columns and unique
    indexes as the SQLite store. Archive entries are immutable and never queried
    as compatibility facts. Collisions are reported and cause rollback unless
    ``skip_conflicts`` is enabled. The caller owns and must close the connection.
    """
    if not isinstance(origin, str) or not origin.strip() or len(origin) > 120:
        raise ValueError("Snapshot origin must be non-empty text of at most 120 characters")
    origin = origin.strip()
    column_list = ", ".join(COLUMNS)
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    find = f"SELECT {column_list} FROM component_specifications WHERE spec_id = %s FOR UPDATE"
    insert = (
        f"INSERT INTO component_specifications ({column_list}) VALUES ({placeholders}) "
        "ON CONFLICT DO NOTHING RETURNING spec_id"
    )
    summary: dict[str, Any] = {
        "source_records": len(rows), "inserted": 0, "already_identical": 0,
        "conflicts": [], "dry_run": dry_run, "committed": False,
        "skip_conflicts": skip_conflicts, "archived": 0, "already_archived": 0,
    }
    try:
        # Match the store's write lock so live collection and bootstrap do not
        # race while checking identifiers and inserting rows.
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('pc_component_specifications'))")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS component_specification_archive (
                archive_hash TEXT PRIMARY KEY,
                origin TEXT NOT NULL,
                source_spec_id TEXT NOT NULL,
                component TEXT NOT NULL,
                row_json TEXT NOT NULL,
                archived_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        for row in rows:
            # Snapshot only the defined raw columns, without normalizing JSON,
            # statuses, timestamps, or merging evidence between variants.
            raw_row = {name: row[name] for name in COLUMNS}
            serialized = json.dumps(raw_row, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False)
            identity = hashlib.sha256((origin + "\0" + serialized).encode("utf-8")).hexdigest()
            archived = connection.execute("""
                INSERT INTO component_specification_archive
                    (archive_hash, origin, source_spec_id, component, row_json)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (archive_hash) DO NOTHING RETURNING archive_hash
            """, (identity, origin, row["spec_id"], row["component"], serialized)).fetchone()
            summary["archived" if archived else "already_archived"] += 1
            existing = connection.execute(find, (row["spec_id"],)).fetchone()
            if existing is not None:
                if _same_record(existing, row):
                    summary["already_identical"] += 1
                else:
                    summary["conflicts"].append({"spec_id": row["spec_id"],
                        "component": row["component"], "reason": "same_id_different_record"})
                continue
            result = connection.execute(insert, tuple(row[name] for name in COLUMNS)).fetchone()
            if result is None:
                summary["conflicts"].append({"spec_id": row["spec_id"],
                    "component": row["component"], "reason": "unique_identifier_collision"})
            else:
                summary["inserted"] += 1
        if dry_run or (summary["conflicts"] and not skip_conflicts):
            connection.rollback()
        else:
            connection.commit()
            summary["committed"] = True
    except Exception:
        connection.rollback()
        raise
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SOURCE,
                        help="Existing SQLite catalog (opened read-only)")
    parser.add_argument("--dry-run", action="store_true", help="Check all rows without committing")
    parser.add_argument("--skip-conflicts", action="store_true", help="Commit non-conflicting rows while reporting conflicts")
    parser.add_argument("--origin", default="sqlite_snapshot", help="Short source label for the immutable migration archive")
    args = parser.parse_args()
    dsn = os.environ.get("SPECIFICATION_DATABASE_URL", "").strip()
    if not dsn:
        parser.error("SPECIFICATION_DATABASE_URL must be configured in the environment")
    rows = read_snapshot(args.sqlite)
    try:
        import psycopg
    except ImportError:
        parser.error("psycopg is required for PostgreSQL migration")
    try:
        with psycopg.connect(dsn) as connection:
            result = migrate_rows(connection, rows, dry_run=args.dry_run, skip_conflicts=args.skip_conflicts, origin=args.origin)
    except Exception as exc:
        # Never print a driver's exception: connection URLs can contain secrets.
        raise SystemExit(f"Migration failed ({type(exc).__name__}); no records were committed.") from None
    print(json.dumps(result, indent=2))
    if result["conflicts"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
