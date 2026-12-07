"""Cooperative, persisted cancellation and bounded deadlines for local jobs."""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import UTC, datetime, timedelta


class JobCancelled(Exception):
    """The user requested cancellation between job operations."""


class JobDeadlineExceeded(Exception):
    """The job reached its bounded wall-clock deadline."""


class JobControl:
    def __init__(self, store, pool_id: str, stage: str = "collection", deadline_seconds: float = 900):
        if stage not in {"collection", "optimization"}:
            raise ValueError("Unsupported background job stage")
        if not math.isfinite(deadline_seconds) or deadline_seconds < 0:
            raise ValueError("Invalid background job deadline")
        self.store, self.pool_id, self.stage = store, pool_id, stage
        self.path = store.directory(pool_id) / f"control_{stage}.json"
        self._deadline = time.monotonic() + deadline_seconds
        self.deadline_at = (datetime.now(UTC) + timedelta(seconds=deadline_seconds)).isoformat()
        self.phase = "queued"
        self._cancelled = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self, reason: str = "Cancellation requested.") -> None:
        self._cancelled.set()
        self.store._write(self.path, {"cancel_requested": True, "reason": reason[:300]})

    def checkpoint(self, phase: str | None = None) -> None:
        if phase:
            self.phase = phase
        if not self._cancelled.is_set():
            try:
                value = json.loads(self.path.read_text())
                if isinstance(value, dict) and value.get("cancel_requested") is True:
                    self._cancelled.set()
            except (OSError, ValueError, TypeError):
                pass
        if self._cancelled.is_set():
            raise JobCancelled("The background job was cancelled.")
        if time.monotonic() >= self._deadline:
            raise JobDeadlineExceeded("The background job reached its time limit.")
