import copy
import json

import pytest

from Implementation.src.catalog.migrate_sqlite_to_postgres import COLUMNS, migrate_rows, read_snapshot
from Implementation.src.catalog.specification_store import SpecificationStore


class Cursor:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return self.value


class FakePostgres:
    """Exercise transactional migration behavior without network or credentials."""

    def __init__(self, rows=(), *, dict_rows=False):
        self.committed = {row["spec_id"]: copy.deepcopy(row) for row in rows}
        self.working = copy.deepcopy(self.committed)
        self.dict_rows = dict_rows
        self.locked = False

    def execute(self, sql, params=None):
        if "pg_advisory_xact_lock" in sql:
            self.locked = True
            return Cursor(None)
        assert self.locked
        if sql.startswith("SELECT "):
            row = self.working.get(params[0])
            return Cursor(None if row is None else row if self.dict_rows else tuple(row[k] for k in COLUMNS))
        if sql.startswith("INSERT "):
            row = dict(zip(COLUMNS, params, strict=True))
            for old in self.working.values():
                same_component = old["component"] == row["component"]
                if old["spec_id"] == row["spec_id"] or same_component and (
                    row["gtin"] and row["gtin"] == old["gtin"]
                    or row["provider_product_id"] and row["provider_product_id"] == old["provider_product_id"]
                    or row["brand_key"] and row["mpn_key"] and (row["brand_key"], row["mpn_key"]) == (old["brand_key"], old["mpn_key"])
                ):
                    return Cursor(None)
            self.working[row["spec_id"]] = row
            return Cursor((row["spec_id"],))
        raise AssertionError(f"Unexpected SQL: {sql}")

    def commit(self):
        self.committed = copy.deepcopy(self.working)

    def rollback(self):
        self.working = copy.deepcopy(self.committed)


@pytest.fixture
def records(tmp_path):
    path = tmp_path / "source.sqlite3"
    store = SpecificationStore(path)
    store.upsert("GPU", {"brand": "Example", "mpn": "A"}, {"slots": 2},
                 {"slots": {"source_url": "https://example.org/a", "source_type": "manufacturer"}},
                 source_type="manufacturer", source_url="https://example.org/a", status="PARTIAL_SPECIFICATIONS")
    store.upsert("CPU", {"brand": "Example", "mpn": "B"}, {"socket": "AM5"},
                 source_type="manufacturer", source_url="https://example.org/b")
    return read_snapshot(path)


@pytest.mark.parametrize("dict_rows", [False, True])
def test_exact_copy_is_idempotent_and_preserves_evidence(records, dict_rows):
    destination = FakePostgres(dict_rows=dict_rows)
    first = migrate_rows(destination, records)
    assert first["inserted"] == 2 and first["committed"] and not first["conflicts"]
    assert destination.committed == {row["spec_id"]: row for row in records}
    assert json.loads(destination.committed[records[0]["spec_id"]]["evidence_json"]) == json.loads(records[0]["evidence_json"])
    second = migrate_rows(destination, records)
    assert second["already_identical"] == 2 and second["inserted"] == 0
    assert second["committed"] and not second["conflicts"]


def test_conflicting_ids_rollback_unless_explicitly_skipped(records):
    conflicting = copy.deepcopy(records[0])
    conflicting["features_json"] = '{"conflicting": true}'
    destination = FakePostgres([conflicting])
    report = migrate_rows(destination, records)
    assert not report["committed"] and report["conflicts"][0]["reason"] == "same_id_different_record"
    assert destination.committed == {conflicting["spec_id"]: conflicting}
    report = migrate_rows(destination, records, skip_conflicts=True)
    assert report["committed"] and report["inserted"] == 1 and len(report["conflicts"]) == 1
    assert destination.committed[conflicting["spec_id"]] == conflicting


def test_unique_identifier_collision_never_merges_and_dry_run_rolls_back(records):
    colliding = copy.deepcopy(records[0])
    colliding["spec_id"] = "other-id"
    destination = FakePostgres([colliding])
    report = migrate_rows(destination, records, skip_conflicts=True, dry_run=True)
    assert not report["committed"] and report["conflicts"][0]["reason"] == "unique_identifier_collision"
    assert destination.committed == {"other-id": colliding}
    assert destination.working == destination.committed


def test_missing_sqlite_source_is_not_created(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        read_snapshot(path)
    assert not path.exists()
