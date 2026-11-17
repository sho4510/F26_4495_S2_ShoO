"""Import reviewed component specifications into the local SQLite catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from Implementation.src.catalog.specification_store import SpecificationStore

IMPLEMENTATION = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--database",
        type=Path,
        default=IMPLEMENTATION / "data/catalog/component_specs.sqlite3",
    )
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    records = payload.get("records", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise TypeError("Input must be a JSON list or an object with a records list")
    store = SpecificationStore(args.database)
    imported = []
    for record in records:
        imported.append(
            store.upsert(
                record["component"],
                record["identifiers"],
                record["features"],
                record.get("evidence"),
                source_type=record.get("source_type", "manual_verified"),
                source_url=record.get("source_url"),
                status=record.get("status", "SOURCE_CONFIRMED"),
                retrieved_at=record.get("retrieved_at"),
            )
        )
    print(json.dumps({"imported": len(imported), "stats": store.stats()}, indent=2))


if __name__ == "__main__":
    main()
