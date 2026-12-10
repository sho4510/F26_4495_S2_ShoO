"""Shared provider identifiers and safe helpers for candidate collection."""

from __future__ import annotations

from urllib.parse import urlparse

MARKETS = {
    "ca": ("google.ca", "CAD"),
    "us": ("google.com", "USD"),
    "jp": ("google.co.jp", "JPY"),
}
COMPONENT_TERMS = {
    "CPU": "processor", "GPU": "graphics card", "RAM": "memory kit",
    "SSD": "SSD", "HDD": "hard drive", "Motherboard": "motherboard",
    "PSU": "power supply", "Case": "PC case", "Cooler": "CPU cooler",
}


class SearchError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 503,
                 *, provider_attempted: bool = False):
        super().__init__(message)
        self.code, self.status_code = code, status_code
        self.provider_attempted = provider_attempted


def safe_url(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 4096:
        return None
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    return (value if parsed.scheme in ("http", "https") and parsed.netloc
            and not parsed.username and not parsed.password else None)
