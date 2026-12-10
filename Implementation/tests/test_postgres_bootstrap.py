import base64
import gzip
import json
import os
import uuid

import psycopg
import pytest

from Implementation.src.catalog.migrate_sqlite_to_postgres import read_snapshot
from Implementation.src.catalog.postgres_specification_store import PostgresSpecificationStore
from Implementation.src.catalog.specification_bootstrap import bootstrap_catalog
from Implementation.src.catalog.specification_store import SpecificationStore


def test_bootstrap_snapshot_is_idempotent_and_keeps_evidence(tmp_path, monkeypatch):
    url = os.getenv("SPECIFICATION_POSTGRES_TEST_URL")
    if not url:
        pytest.skip("Set SPECIFICATION_POSTGRES_TEST_URL to a disposable test database")
    sku = uuid.uuid4().hex
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    ids = {"brand": "test-" + sku, "mpn": "sku-" + sku}
    original = store.upsert("GPU", ids, {"length_mm": 210},
                            source_type="manufacturer", source_url="https://example.com/spec")
    snapshot = read_snapshot(source)
    encoded = base64.b64encode(gzip.compress(json.dumps(snapshot).encode())).decode()
    middle = len(encoded) // 2
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PARTS", "2")
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PART_1", encoded[:middle])
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PART_2", encoded[middle:])
    target = PostgresSpecificationStore(url)
    first = bootstrap_catalog(url, tmp_path / "missing.sqlite3")["snapshot"]
    second = bootstrap_catalog(url, tmp_path / "missing.sqlite3")["snapshot"]
    assert first["inserted"] == 1 and not first["conflicts"]
    assert second["already_identical"] == 1 and not second["conflicts"]
    saved = target.lookup("GPU", ids)
    assert saved["features"] == original["features"]
    assert saved["evidence"] == original["evidence"]


def test_incomplete_snapshot_fails_explicitly(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PARTS", "2")
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PART_1", "part")
    monkeypatch.delenv("SPECIFICATION_SNAPSHOT_PART_2", raising=False)
    with pytest.raises(ValueError, match="incomplete"):
        bootstrap_catalog("postgresql://not-used", tmp_path / "missing.sqlite3")


def test_two_snapshot_origins_archive_conflicts_without_overwriting(tmp_path, monkeypatch):
    url = os.getenv("SPECIFICATION_POSTGRES_TEST_URL")
    if not url:
        pytest.skip("Set SPECIFICATION_POSTGRES_TEST_URL to a disposable test database")
    suffix = uuid.uuid4().hex
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    ids = {"brand": "test-" + suffix, "mpn": "sku-" + suffix}
    store.upsert("CPU", ids, {"socket": "AM5"}, source_type="manufacturer")
    local_row = read_snapshot(source)[0]
    railway_row = dict(local_row, features_json='{"socket":"AM4"}')
    payload = {"snapshots": [
        {"origin": "local", "records": [local_row]},
        {"origin": "railway", "records": [railway_row]},
    ]}
    encoded = base64.b64encode(gzip.compress(json.dumps(payload).encode())).decode()
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PARTS", "1")
    monkeypatch.setenv("SPECIFICATION_SNAPSHOT_PART_1", encoded)
    target = PostgresSpecificationStore(url)
    result = bootstrap_catalog(url, tmp_path / "missing.sqlite3")
    assert result["snapshot_local"]["inserted"] == 1
    assert len(result["snapshot_railway"]["conflicts"]) == 1
    assert target.lookup("CPU", ids)["features"]["socket"] == "AM5"
    with psycopg.connect(url) as connection:
        archived = connection.execute(
            "SELECT origin, row_json FROM component_specification_archive "
            "WHERE source_spec_id = %s ORDER BY origin", (local_row["spec_id"],),
        ).fetchall()
    assert [row[0] for row in archived] == ["local", "railway"]
    assert json.loads(archived[1][1])["features_json"] == railway_row["features_json"]
