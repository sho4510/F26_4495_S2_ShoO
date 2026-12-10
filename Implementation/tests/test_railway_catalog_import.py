"""Real PostgreSQL tests for the optional Railway Function import worker."""

import base64
import gzip
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import psycopg
import pytest

from Implementation.src.catalog.migrate_sqlite_to_postgres import migrate_rows, read_snapshot
from Implementation.src.catalog.specification_store import SpecificationStore

SCRIPT = Path(__file__).resolve().parents[1] / "src/catalog/railway_catalog_import.ts"


def test_unconfigured_worker_stops_without_connecting():
    if not shutil.which("npx"):
        pytest.skip("npx/Bun is required for worker tests")
    env = {key: value for key, value in os.environ.items() if not key.startswith("SPECIFICATION_")}
    result = subprocess.run(["npx", "--yes", "bun", str(SCRIPT)], env=env, text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0
    assert json.loads(result.stdout)["status"] == "waiting_for_configuration"


def _worker(rows, origin="local"):
    url = os.getenv("SPECIFICATION_POSTGRES_TEST_URL")
    if not url or not shutil.which("npx"):
        pytest.skip("Set SPECIFICATION_POSTGRES_TEST_URL and provide npx/Bun for worker tests")
    payload = json.dumps({"snapshots": [{"origin": origin, "records": rows}]}, ensure_ascii=False).encode()
    env = os.environ.copy()
    env["SPECIFICATION_DATABASE_URL"] = url
    env["SPECIFICATION_SNAPSHOT_PARTS"] = "1"
    env["SPECIFICATION_SNAPSHOT_PART_1"] = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    return subprocess.run(["npx", "--yes", "bun", str(SCRIPT)], env=env, text=True, capture_output=True, timeout=60)


def test_worker_preserves_records_and_is_compatible_with_python_importer(tmp_path):
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    sku = uuid.uuid4().hex
    store.upsert("GPU", {"brand": "test-" + sku, "mpn": "sku-" + sku}, {"length_mm": 210},
                 source_type="manufacturer", source_url="https://example.com/spec")
    rows = read_snapshot(source)
    first = _worker(rows)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["snapshots"][0]["inserted"] == 1
    second = _worker(rows)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["snapshots"][0]["identical"] == 1
    with psycopg.connect(os.environ["SPECIFICATION_POSTGRES_TEST_URL"]) as connection:
        report = migrate_rows(connection, rows, skip_conflicts=True, origin="local")
    assert report["already_identical"] == 1 and report["already_archived"] == 1
    assert not report["conflicts"]


def test_worker_archives_conflict_without_overwriting_active_row(tmp_path):
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    sku = uuid.uuid4().hex
    store.upsert("CPU", {"brand": "test-" + sku, "mpn": "sku-" + sku}, {"socket": "AM5"},
                 source_type="manufacturer")
    original = read_snapshot(source)[0]
    assert _worker([original]).returncode == 0
    changed = dict(original, features_json='{"socket":"AM4"}')
    result = _worker([changed])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["snapshots"][0]["conflicts"] == 1
    with psycopg.connect(os.environ["SPECIFICATION_POSTGRES_TEST_URL"]) as connection:
        active = connection.execute("SELECT features_json FROM component_specifications WHERE spec_id=%s", (original["spec_id"],)).fetchone()
        archived = connection.execute("SELECT count(*) FROM component_specification_archive WHERE source_spec_id=%s", (original["spec_id"],)).fetchone()
    assert json.loads(active[0]) == {"socket": "AM5"}
    assert archived[0] == 2


def test_worker_rolls_back_on_database_error(tmp_path):
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    store.upsert("CPU", {"brand": "test-" + uuid.uuid4().hex, "mpn": "sku"}, {"socket": "AM5"}, source_type="manufacturer")
    row = dict(read_snapshot(source)[0], status=None)
    origin = "rollback-" + uuid.uuid4().hex
    result = _worker([row], origin)
    assert result.returncode != 0
    assert "local-worker-test" not in result.stderr
    with psycopg.connect(os.environ["SPECIFICATION_POSTGRES_TEST_URL"]) as connection:
        count = connection.execute("SELECT count(*) FROM component_specification_archive WHERE origin=%s", (origin,)).fetchone()[0]
    assert count == 0
