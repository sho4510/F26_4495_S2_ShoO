"""Capture a running Railway service's SQLite catalog without restarting it.

The output is a private base64-encoded gzip JSON snapshot accepted by the
PostgreSQL bootstrap. Railway CLI authentication and a registered Railway SSH
key are required; this tool never handles Railway credentials itself.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from Implementation.src.catalog.migrate_sqlite_to_postgres import COLUMNS

REMOTE_DATABASE = "/app/Implementation/data/catalog/component_specs.sqlite3"
MARKER = "PC_SPEC_SNAPSHOT_V1:"
MAX_ENCODED_BYTES = 16 * 1024 * 1024
MAX_ROWS = 100_000


def _remote_program(database: str = REMOTE_DATABASE) -> str:
    """Build a read-only program that runs inside the existing app container."""
    return (
        "import base64,gzip,json,sqlite3;from pathlib import Path;"
        f"p=Path({database!r}).resolve(strict=True);"
        "c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True);"
        "c.row_factory=sqlite3.Row;c.execute('BEGIN');"
        f"cols={COLUMNS!r};"
        "rows=[dict(r) for r in c.execute('SELECT '+', '.join(cols)+' FROM component_specifications ORDER BY spec_id')];"
        "c.close();"
        "blob=json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode('utf-8');"
        f"print({MARKER!r}+base64.b64encode(gzip.compress(blob,mtime=0)).decode('ascii'))"
    )


def _validate_snapshot(output: str) -> tuple[str, int]:
    lines = [line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER)]
    if len(lines) != 1 or len(lines[0]) > MAX_ENCODED_BYTES:
        raise ValueError("The Railway service did not return a valid catalog snapshot")
    encoded = lines[0]
    try:
        rows = json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))
    except (ValueError, OSError, EOFError):
        raise ValueError("The Railway service returned an invalid catalog snapshot") from None
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        raise ValueError("The Railway catalog contains invalid records")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(COLUMNS) or not row.get("spec_id") or not row.get("component"):
            raise ValueError("The Railway catalog contains an invalid record")
        try:
            valid_json = all(isinstance(json.loads(row[name]), dict) for name in ("features_json", "evidence_json"))
        except (ValueError, TypeError):
            valid_json = False
        if not valid_json:
            raise ValueError("The Railway catalog contains invalid specification evidence")
    return encoded, len(rows)


def capture_catalog(*, project: str, environment: str, service: str, output: Path) -> int:
    """Write a new mode-0600 snapshot file; never overwrite an existing file."""
    if output.exists():
        raise FileExistsError("Snapshot output already exists; choose a new filename")
    if shutil.which("railway"):
        executable = ["railway"]
    elif shutil.which("npx"):
        executable = ["npx", "--yes", "@railway/cli"]
    else:
        raise RuntimeError("Install Railway CLI or npm/npx before capturing the catalog")
    # OpenSSH runs a remote shell. Quote the entire Python program as one
    # argument, and pass project/service identifiers as local argv, not shell.
    remote_command = "python3 -c " + shlex.quote(_remote_program())
    command = [*executable, "ssh", "--project", project, "--environment", environment,
               "--service", service, "--", remote_command]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("Railway SSH could not complete; check CLI login and SSH access") from None
    if result.returncode != 0:
        # CLI stderr may contain identifiers or credentials. Do not print it.
        raise RuntimeError("Railway SSH failed; check CLI login and a registered SSH key")
    encoded, count = _validate_snapshot(result.stdout)
    try:
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(encoded)
            stream.write("\n")
    except FileExistsError:
        raise FileExistsError("Snapshot output already exists; choose a new filename") from None
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Railway project ID")
    parser.add_argument("--environment", required=True, help="Railway environment name or ID")
    parser.add_argument("--service", required=True, help="Railway app service name or ID")
    parser.add_argument("--output", required=True, type=Path, help="New private .b64 snapshot file")
    args = parser.parse_args()
    try:
        count = capture_catalog(project=args.project, environment=args.environment,
                                service=args.service, output=args.output)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f"Captured {count} specification records to {args.output}. The running database was not modified.")


if __name__ == "__main__":
    main()
