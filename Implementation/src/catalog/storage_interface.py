"""Conservative storage-interface normalization for compatibility evidence."""

from __future__ import annotations

import re


def storage_interfaces(value: str) -> list[str]:
    """Keep form factor and protocol distinct when the source is ambiguous.

    A bare M.2 connector or an unqualified NVMe protocol does not prove
    M.2/NVMe support. Separate statements about SATA ports cannot prove that
    an M.2 slot supports SATA devices.
    """
    found: list[str] = []

    def add(item: str) -> None:
        if item not in found:
            found.append(item)

    text = str(value or "").casefold()
    for segment in re.split(r"[,;|/]|\band\b", text):
        m2 = bool(re.search(r"(?<![a-z0-9])m[.\s_-]*2(?![a-z0-9])", segment))
        u2 = bool(re.search(r"(?<![a-z0-9])u[.\s_-]*2(?![a-z0-9])", segment))
        nvme = bool(re.search(r"\bnvme\b", segment))
        sata = bool(re.search(r"\bsata\b", segment))
        if m2 and nvme and not u2:
            add("M.2 NVMe")
        elif nvme:
            add("NVMe")
        # Mentioning a slot and separate SATA ports in one sentence does not
        # establish that the slot accepts a SATA drive. Require an explicit
        # adjacent relationship rather than an arbitrary distance match.
        m2_sata = bool(re.search(
            r"\bm[.\s_-]*2\s+(?:(?:slot|interface)\s+)?(?:supports?\s+)?sata\b"
            r"|\bsata\s+(?:in\s+)?m[.\s_-]*2\b", segment
        ))
        if m2 and sata and not nvme and m2_sata:
            add("M.2 SATA")
        elif sata:
            add("SATA")
        if m2 and not ((nvme and not u2) or (sata and not nvme and m2_sata)):
            add("M.2")
        if not (m2 or nvme or sata) and re.search(r"\bpci(?:e|[ -]?express)\b", segment):
            add("PCIe")
    return found
