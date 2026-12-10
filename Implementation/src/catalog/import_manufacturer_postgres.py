"""Archive the current PostgreSQL catalog and import reviewed manufacturer facts.

The connection string comes only from SPECIFICATION_DATABASE_URL. Import is
incremental: a conflict in one item is reported without hiding other results.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from Implementation.src.catalog.migrate_sqlite_to_postgres import COLUMNS, migrate_rows
from Implementation.src.catalog.postgres_specification_store import PostgresSpecificationStore
from Implementation.src.catalog.specification_store import SpecificationIdentityConflict


def import_records(records: list[dict], database_url: str) -> dict:
    if not database_url:
        raise ValueError("SPECIFICATION_DATABASE_URL is not configured")
    import psycopg
    from psycopg.rows import dict_row

    # Preserve the full pre-import catalog before touching any active facts.
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        rows = connection.execute(
            f"SELECT {', '.join(COLUMNS)} FROM component_specifications ORDER BY spec_id"
        ).fetchall()
        backup = migrate_rows(connection, rows, origin="before_manufacturer_specs_20261210")
    if not backup["committed"]:
        raise RuntimeError("Catalog archive failed; import stopped")

    store = PostgresSpecificationStore(database_url)
    imported, conflicts = [], []
    for record in records:
        try:
            result = store.upsert(
                record["component"], record["identifiers"], record["features"],
                record.get("evidence"), source_type="manufacturer",
                source_url=record["source_url"], status="PARTIAL_SPECIFICATIONS",
            )
        except SpecificationIdentityConflict:
            conflicts.append({"component": record["component"], "identifiers": record["identifiers"]})
            continue
        imported.append({"component": result["component"], "identifiers": result["identifiers"],
                         "fields": sorted(record["features"]),
                         "sanitization_issues": result.get("sanitization_issues", [])})
    return {"archived": backup["archived"], "already_archived": backup["already_archived"],
            "imported": imported, "identity_conflicts": conflicts, "stats": store.stats()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    try:
        result = import_records(payload["records"], os.environ.get("SPECIFICATION_DATABASE_URL", ""))
    except Exception as exc:
        # Database errors can include credentials; do not include exception text.
        raise SystemExit(f"Import stopped ({type(exc).__name__}); check the archive and imported records.") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
