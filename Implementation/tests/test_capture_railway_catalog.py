import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from Implementation.src.catalog.capture_railway_catalog import (
    MARKER,
    _remote_program,
    _validate_snapshot,
    capture_catalog,
)
from Implementation.src.catalog.specification_store import SpecificationStore


def _captured_output(tmp_path):
    source = tmp_path / "source.sqlite3"
    store = SpecificationStore(source)
    store.upsert("CPU", {"brand": "Example", "mpn": "CPU-123"}, {"socket": "AM5"},
                 source_type="manufacturer", source_url="https://example.com/spec")
    result = subprocess.run([sys.executable, "-c", _remote_program(str(source))],
                            capture_output=True, text=True, check=True)
    return result.stdout


def test_remote_program_reads_consistent_sqlite_snapshot(tmp_path):
    output = _captured_output(tmp_path)
    assert output.startswith(MARKER)
    encoded, count = _validate_snapshot(output)
    assert count == 1 and encoded


def test_capture_writes_private_snapshot_without_displaying_data(tmp_path, monkeypatch, capsys):
    payload = _captured_output(tmp_path)
    calls = []
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.shutil.which", lambda name: "/usr/bin/railway")
    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=payload, stderr="never display me")
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.subprocess.run", fake_run)
    output = tmp_path / "snapshot.b64"
    assert capture_catalog(project="project", environment="production", service="app", output=output) == 1
    assert _validate_snapshot(MARKER + output.read_text())[1] == 1
    assert output.stat().st_mode & 0o777 == 0o600
    assert calls[0][:3] == ["railway", "ssh", "--project"]
    assert capsys.readouterr().out == ""
    with pytest.raises(FileExistsError):
        capture_catalog(project="project", environment="production", service="app", output=output)


def test_failed_ssh_never_exposes_stderr_or_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.shutil.which", lambda name: "/usr/bin/railway")
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="secret-token"))
    output = tmp_path / "snapshot.b64"
    with pytest.raises(RuntimeError) as error:
        capture_catalog(project="project", environment="production", service="app", output=output)
    assert "secret-token" not in str(error.value)
    assert not output.exists()


def test_malformed_snapshot_is_not_written(tmp_path, monkeypatch):
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.shutil.which", lambda name: "/usr/bin/railway")
    monkeypatch.setattr("Implementation.src.catalog.capture_railway_catalog.subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=MARKER + "not-base64", stderr=""))
    output = tmp_path / "snapshot.b64"
    with pytest.raises(ValueError):
        capture_catalog(project="project", environment="production", service="app", output=output)
    assert not output.exists()
