"""Durable request deduplication and recovery for the local job service."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from functools import wraps

from fastapi import HTTPException
from pydantic import BaseModel


def now() -> str:
    return datetime.now(UTC).isoformat()


def _process_start(pid: int) -> str | None:
    try:
        from pathlib import Path
        # Linux/WSL process start ticks also protect against PID reuse.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


class JobRegistry:
    def __init__(self, store):
        self.store = store
        self.instance_id = uuid.uuid4().hex
        self.pid = os.getpid()
        self.process_start = _process_start(self.pid)
        self.lock = threading.RLock()

    def idempotent(self, operation: str):
        def decorate(function):
            @wraps(function)
            def wrapped(*args, **kwargs):
                request = kwargs.get("request")
                key = request.headers.get("Idempotency-Key") if request else None
                if key and not re.fullmatch(r"[A-Za-z0-9._-]{8,128}", key):
                    raise HTTPException(422, "Invalid Idempotency-Key.")
                values = {
                    name: value.model_dump(mode="json") if isinstance(value, BaseModel) else value
                    for name, value in kwargs.items()
                    if name not in {"request", "background_tasks"}
                }
                fingerprint = hashlib.sha256(json.dumps(
                    [operation, values], sort_keys=True, allow_nan=False
                ).encode()).hexdigest()
                with self.lock:
                    path = None
                    if key:
                        path = self.store.root / "_requests" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
                        if path.is_file():
                            try:
                                previous = json.loads(path.read_text())
                            except (OSError, ValueError):
                                raise HTTPException(503, "The saved request could not be read. Retry with the same key.") from None
                            if previous.get("fingerprint") != fingerprint:
                                raise HTTPException(409, "This request key was already used for different search conditions.")
                            return previous["response"]
                    response = function(*args, **kwargs)
                    if path is not None:
                        self.store._write(path, {"created_at": now(),
                            "fingerprint": fingerprint, "response": response})
                    return response
            # FastAPI must see evaluated original types, not this module's globals.
            wrapped.__signature__ = inspect.signature(function, eval_str=True)
            return wrapped
        return decorate

    def register(self, pool_id: str, stage: str) -> None:
        read = self.store.read_status if stage == "collection" else self.store.read_optimization_status
        write = self.store.write_status if stage == "collection" else self.store.write_optimization_status
        status = read(pool_id)
        status.update(owner_instance_id=self.instance_id, owner_pid=self.pid,
            owner_process_start=self.process_start, updated_at=now(), phase="queued",
            retryable=False, control_pool_id=pool_id, control_stage=stage)
        status.setdefault("request", self.request_for(pool_id))
        write(pool_id, status)
        self.store._write(self.store.directory(pool_id) / f"control_{stage}.json",
            {"cancel_requested": False})

    def request_for(self, pool_id: str) -> dict:
        try:
            return json.loads((self.store.directory(pool_id) / "plan.json").read_text())["request"]
        except (OSError, ValueError, KeyError):
            return {}

    def recover_interrupted(self) -> None:
        if not self.store.root.exists():
            return
        for filename, active in (("status.json", {"QUEUED", "COLLECTING"}),
                                 ("optimization_status.json", {"QUEUED", "OPTIMIZING", "REFINING"}),
                                 ("workflow_status.json", {"QUEUED", "OPTIMIZING", "REFINING"})):
            for path in self.store.root.glob(f"pool_*/{filename}"):
                try:
                    status = json.loads(path.read_text())
                    if status.get("status") not in active or status.get("owner_instance_id") == self.instance_id:
                        continue
                    old_pid = status.get("owner_pid")
                    if isinstance(old_pid, int) and old_pid > 0:
                        try:
                            os.kill(old_pid, 0)
                            old_start = status.get("owner_process_start")
                            if old_start is None or _process_start(old_pid) == old_start:
                                continue
                        except OSError:
                            pass
                    pool_id = path.parent.name
                    status.update(status="INTERRUPTED", phase="interrupted",
                        updated_at=now(), completed_at=now(), retryable=True,
                        error_code="SERVICE_RESTARTED",
                        message="The previous service stopped before this job finished. Saved results remain available; retry to continue.")
                    status.setdefault("request", self.request_for(pool_id))
                    if filename in {"optimization_status.json", "workflow_status.json"}:
                        status["result_available"] = (path.parent / "optimization.json").is_file()
                    self.store._write(path, status)
                except (OSError, ValueError, TypeError):
                    continue
