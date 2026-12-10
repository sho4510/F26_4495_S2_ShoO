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
        self.archive_committed = {}
        self.archive_working = {}
        self.dict_rows = dict_rows
        self.locked = False

    def execute(self, sql, params=None):
        if "pg_advisory_xact_lock" in sql:
            self.locked = True
            return Cursor(None)
        assert self.locked
        if "CREATE TABLE IF NOT EXISTS component_specification_archive" in sql:
            return Cursor(None)
        if "INSERT INTO component_specification_archive" in sql:
            archive_hash, origin, spec_id, component, row_json = params
            if archive_hash in self.archive_working:
                return Cursor(None)
            self.archive_working[archive_hash] = {
                "origin": origin, "spec_id": spec_id, "component": component,
                "row": json.loads(row_json),
            }
            return Cursor((archive_hash,))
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
        self.archive_committed = copy.deepcopy(self.archive_working)

    def rollback(self):
        self.working = copy.deepcopy(self.committed)
        self.archive_working = copy.deepcopy(self.archive_committed)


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
    assert first["archived"] == 2 and len(destination.archive_committed) == 2
    assert destination.committed == {row["spec_id"]: row for row in records}
    assert json.loads(destination.committed[records[0]["spec_id"]]["evidence_json"]) == json.loads(records[0]["evidence_json"])
    second = migrate_rows(destination, records)
    assert second["already_identical"] == 2 and second["inserted"] == 0
    assert second["already_archived"] == 2 and second["archived"] == 0
    assert second["committed"] and not second["conflicts"]


def test_conflicting_ids_rollback_unless_explicitly_skipped(records):
    conflicting = copy.deepcopy(records[0])
    conflicting["features_json"] = '{"conflicting": true}'
    destination = FakePostgres([conflicting])
    report = migrate_rows(destination, records)
    assert not report["committed"] and report["conflicts"][0]["reason"] == "same_id_different_record"
    assert destination.committed == {conflicting["spec_id"]: conflicting}
    assert not destination.archive_committed and not destination.archive_working
    report = migrate_rows(destination, records, skip_conflicts=True)
    assert report["committed"] and report["inserted"] == 1 and len(report["conflicts"]) == 1
    assert destination.committed[conflicting["spec_id"]] == conflicting
    assert any(entry["row"] == records[0] for entry in destination.archive_committed.values())
    assert json.loads(destination.committed[records[0]["spec_id"]]["features_json"]) == {"conflicting": True}


def test_unique_identifier_collision_never_merges_and_dry_run_rolls_back(records):
    colliding = copy.deepcopy(records[0])
    colliding["spec_id"] = "other-id"
    destination = FakePostgres([colliding])
    report = migrate_rows(destination, records, skip_conflicts=True, dry_run=True)
    assert not report["committed"] and report["conflicts"][0]["reason"] == "unique_identifier_collision"
    assert destination.committed == {"other-id": colliding}
    assert destination.working == destination.committed
    assert not destination.archive_committed and not destination.archive_working
    report = migrate_rows(destination, records, skip_conflicts=True, origin="railway")
    assert report["committed"] and report["conflicts"][0]["reason"] == "unique_identifier_collision"
    assert destination.committed["other-id"] == colliding
    assert any(entry["origin"] == "railway" and entry["row"] == records[0]
               for entry in destination.archive_committed.values())


def test_archive_keeps_distinct_source_origins_and_versions(records):
    destination = FakePostgres()
    first = migrate_rows(destination, records[:1], origin="local")
    second = migrate_rows(destination, records[:1], origin="railway")
    changed = copy.deepcopy(records[0])
    changed["features_json"] = '{"changed":true}'
    third = migrate_rows(destination, [changed], origin="railway", skip_conflicts=True)
    assert first["archived"] == second["archived"] == third["archived"] == 1
    assert len(destination.archive_committed) == 3
    assert destination.committed[records[0]["spec_id"]] == records[0]
    assert any(entry["origin"] == "railway" and entry["row"] == changed
               for entry in destination.archive_committed.values())


def test_missing_sqlite_source_is_not_created(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        read_snapshot(path)
    assert not path.exists()
