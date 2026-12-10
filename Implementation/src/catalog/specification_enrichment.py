"""Normalize structured product details into compatibility-verifier fields.

The parser only accepts explicit label/value specification pairs. Product titles
are identifiers for matching and are never interpreted as compatibility proof.
Every accepted field retains source evidence for later audit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime

from Implementation.src.catalog.storage_interface import storage_interfaces

REQUIRED_FIELDS = {
    "CPU": ("model", "socket", "tdp_w"),
    "GPU": (
        "interface",
        "length_mm",
        "slots",
        "board_power_w",
        "required_power_connectors",
    ),
    "Motherboard": (
        "socket",
        "supported_cpu_models",
        "memory_types",
        "memory_slots",
        "form_factor",
        "pcie_x16_slots",
        "storage_interfaces",
        "required_power_connectors",
    ),
    "RAM": ("memory_type", "capacity_gb", "module_count"),
    "SSD": ("interface", "capacity_gb"),
    "PSU": ("wattage", "form_factor", "power_connectors"),
    "Case": (
        "motherboard_form_factors",
        "psu_form_factors",
        "max_gpu_length_mm",
        "max_gpu_slots",
        "max_cooler_height_mm",
    ),
    "Cooler": ("supported_sockets", "height_mm", "cooling_capacity_w"),
}


def _text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _label(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _text(value).casefold()).strip()


def _pairs(value: object, *, depth: int = 0) -> list[tuple[str, str]]:
    """Flatten common JSON specification shapes into explicit label/value pairs."""

    if depth > 8:
        return []
    output: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        name = next(
            (
                value.get(key)
                for key in ("name", "label", "title", "specification", "feature")
                if isinstance(value.get(key), str)
            ),
            None,
        )
        scalar = next(
            (
                value.get(key)
                for key in ("value", "text", "description", "display_value")
                if isinstance(value.get(key), (str, int, float))
                and not isinstance(value.get(key), bool)
            ),
            None,
        )
        if name is not None and scalar is not None:
            output.append((_text(name), _text(scalar)))
        for key, item in value.items():
            if isinstance(item, (str, int, float)) and not isinstance(item, bool):
                if key == "description":
                    output.append(("description", _text(item)))
                if key not in {
                    "name",
                    "label",
                    "title",
                    "value",
                    "text",
                    "description",
                    "display_value",
                    "price",
                    "rating",
                    "reviews",
                }:
                    output.append((_text(key), _text(item)))
            elif isinstance(item, (Mapping, list, tuple)):
                output.extend(_pairs(item, depth=depth + 1))
    elif isinstance(value, (list, tuple)):
        for item in value[:1000]:
            output.extend(_pairs(item, depth=depth + 1))
    # Stable de-duplication keeps the first occurrence as the evidence source.
    return list(dict.fromkeys(output))


def _number(value: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:[.,]\d+)?", value.replace(",", ""))
    if not match:
        return None
    result = float(match.group().replace(",", "."))
    return result if math.isfinite(result) and result >= 0 else None


def _count(value: str) -> float | None:
    number = _number(value)
    if number is not None:
        return number
    words = {
        "one": 1.0,
        "single": 1.0,
        "two": 2.0,
        "dual": 2.0,
        "three": 3.0,
        "triple": 3.0,
        "four": 4.0,
        "quad": 4.0,
    }
    lowered = value.casefold()
    return next((number for word, number in words.items() if re.search(rf"\b{word}\b", lowered)), None)


def _unit_number(value: str, unit: str) -> float | None:
    number = _number(value)
    if number is None:
        return None
    lowered = value.casefold()
    if unit == "mm":
        if re.search(r"\bcm\b", lowered):
            return number * 10
        if re.search(r"(?:\bin(?:ch(?:es)?)?\b|\")", lowered):
            return number * 25.4
    if unit == "gb" and re.search(r"\btb\b", lowered):
        return number * 1000
    return number


def _power_watts(value: str) -> float | None:
    """Return one explicit watt rating, excluding thermal conductivity.

    Product pages sometimes label thermal-paste conductivity (for example,
    ``14 W/mK``) as "cooling capacity".  It is not a cooler TDP rating and
    must never be compared with CPU package power.
    """

    if re.search(r"w\s*/\s*m(?:k|\b)", value, re.IGNORECASE):
        return None
    matches = {
        float(number.replace(",", "."))
        for number in re.findall(
            r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*w(?:att)?s?\b",
            value,
            re.IGNORECASE,
        )
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _gpu_slot_width(value: str) -> float | None:
    """Parse physical GPU thickness without confusing PCIe link width."""

    if re.search(r"pci(?:e| express)", value, re.IGNORECASE):
        return None
    match = re.search(
        r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(?:[- ]?slot|slots?)\b",
        value,
        re.IGNORECASE,
    )
    return float(match.group(1).replace(",", ".")) if match else None


def _gpu_unit_value(value: str, units: Mapping[str, float], *, ignore_case: bool = False) -> float | None:
    """Parse a single explicit measurement and convert it to the requested unit.

    Case matters for bandwidth: GB/s is bytes, while Gb/s is bits. Multiple
    distinct measurements (for example a clock range) remain ambiguous.
    """
    if re.search(r"\d(?:[\d,.]*)\s*[-–—]\s*\d", value):
        return None
    unit_pattern = "|".join(sorted((re.escape(unit) for unit in units), key=len, reverse=True))
    pattern = rf"(?<![\w.,])(?P<number>\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(?P<unit>{unit_pattern})(?![\w])"
    flags = re.IGNORECASE if ignore_case else 0
    converted = set()
    for match in re.finditer(pattern, value, flags):
        unit = match.group("unit")
        factor = next((factor for name, factor in units.items() if name.casefold() == unit.casefold()), None) if ignore_case else units[unit]
        number = float(match.group("number").replace(",", ""))
        if factor is not None and math.isfinite(number) and number > 0:
            converted.add(number * factor)
    return next(iter(converted)) if len(converted) == 1 else None


def _gpu_core_count(value: str) -> int | None:
    """A core count must be a count, not a memory size or product model."""
    match = re.fullmatch(
        r"\s*(\d+(?:,\d{3})*)\s*(?:(?:cuda|shader|stream)\s+)?(?:cores?|processors?)?\s*",
        value, re.IGNORECASE,
    )
    count = int(match.group(1).replace(",", "")) if match else 0
    return count if count > 0 else None


def _capacity_gb(value: str, *, require_unit: bool = False) -> float | None:
    """Parse one unambiguous advertised capacity."""

    matches = re.findall(
        r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(TB|GB)\b",
        value,
        re.IGNORECASE,
    )
    if matches:
        capacities = {
            float(number.replace(",", "."))
            * (1000 if found_unit.casefold() == "tb" else 1)
            for number, found_unit in matches
        }
        return next(iter(capacities)) if len(capacities) == 1 else None
    return None if require_unit else _number(value)


def _tokens(value: str) -> list[str]:
    return [
        token.strip()
        for token in re.split(r"[,;/|]", value)
        if token.strip()
    ]


def _form_factors(value: str) -> list[str]:
    found = []
    for pattern, token in (
        (r"\be[ -]?atx\b", "E-ATX"),
        (r"\bmicro[ -]?atx\b|\bmatx\b", "Micro-ATX"),
        (r"\bmini[ -]?itx\b", "Mini-ITX"),
        (r"\bmini[ -]?dtx\b", "Mini-DTX"),
        (r"\batx\b", "ATX"),
        (r"\bsfx(?:-l)?\b", "SFX"),
    ):
        if re.search(pattern, value, re.IGNORECASE) and token not in found:
            found.append(token)
    return found


def _memory_types(value: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\bDDR[2345]\b", value.upper())))


def _sockets(value: str) -> list[str]:
    patterns = re.findall(
        r"\b(?:AM[345]|TRX40|sTRX4|sWRX8|LGA\s*\d{3,4})\b",
        value,
        re.IGNORECASE,
    )
    return [re.sub(r"\s+", "", item).upper() for item in dict.fromkeys(patterns)]


def _storage_interfaces(value: str) -> list[str]:
    return storage_interfaces(value)


def _connectors(value: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for pattern, name in (
        (r"12v[- ]?2x6", "12V-2x6"),
        (r"12vhpwr", "12VHPWR"),
        (r"(?:eps|cpu)[ -]?8[ -]?pin", "EPS 8-pin"),
        (r"pcie[ -]?8[ -]?pin|(?:^|\D)8[ -]?pin pcie", "PCIe 8-pin"),
        (r"pcie[ -]?6[ -]?pin|(?:^|\D)6[ -]?pin pcie", "PCIe 6-pin"),
        (r"24[ -]?pin", "ATX 24-pin"),
    ):
        matches = list(re.finditer(pattern, value, re.IGNORECASE))
        if matches:
            count_match = re.search(
                rf"(\d+)\s*[x×]\s*(?:{pattern})", value, re.IGNORECASE
            )
            result[name] = int(count_match.group(1)) if count_match else len(matches)
    return result


def _first(
    pairs: list[tuple[str, str]], patterns: tuple[str, ...]
) -> tuple[str, str] | None:
    for name, value in pairs:
        normalized = _label(name)
        if any(re.search(pattern, normalized) for pattern in patterns):
            return name, value
    return None


def _put(
    fields: dict,
    evidence: dict,
    name: str,
    value: object,
    pair: tuple[str, str] | None,
    source_url: str | None,
) -> None:
    if value in (None, "", [], {}):
        return
    fields[name] = value
    evidence[name] = {
        "source_type": "provider_product",
        "source_url": source_url,
        "source_label": pair[0] if pair else None,
        "source_value": pair[1] if pair else None,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "parser_version": "compatibility_specs_v1",
    }


def extract_identifiers(
    listing: Mapping[str, object] | None = None,
    details: object | None = None,
) -> dict[str, str]:
    """Return only explicit provider identifiers; never derive them from a title."""

    listing = listing or {}
    pairs = _pairs(details or {})

    def direct(*names: str) -> str | None:
        for name in names:
            value = listing.get(name)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                value = _text(value)
                if value:
                    return value
        return None

    def labeled(*patterns: str) -> str | None:
        item = _first(pairs, tuple(patterns))
        return _text(item[1]) if item else None

    brand = direct("brand", "manufacturer") or labeled(
        r"^brand$", r"^manufacturer$"
    )
    mpn = direct("mpn", "manufacturer_part_number") or labeled(
        r"^mpn$", r"manufacturer part number", r"^part number$"
    )
    model = direct("model_number", "model") or labeled(
        r"^model number$", r"^product model$", r"^model$"
    )
    gtin_value = direct("gtin", "upc", "ean") or labeled(
        r"^gtin$", r"^upc$", r"^ean$", r"barcode"
    )
    gtin = re.sub(r"\D", "", gtin_value or "")
    if len(gtin) not in {8, 12, 13, 14}:
        gtin = ""
    return {
        name: value
        for name, value in {
            "brand": brand,
            "mpn": mpn,
            "model": model,
            "gtin": gtin or None,
            "provider_product_id": direct(
                "provider_product_id", "product_id"
            ),
        }.items()
        if value
    }


class SpecificationEnricher:
    """Extract normalized, evidence-backed compatibility fields."""

    def enrich(
        self,
        component: str,
        current: Mapping[str, object] | None,
        details: object | None,
        *,
        source_url: str | None = None,
        known_model: str | None = None,
        source_type: str = "provider_product",
    ) -> dict:
        fields = dict(current or {})
        extracted: dict[str, object] = {}
        evidence: dict[str, dict] = {}
        pairs = _pairs(details or {})

        def pair(*patterns: str):
            return _first(pairs, tuple(patterns))

        def value(item):
            return item[1] if item else ""

        description_item = pair(r"^description$")
        description = value(description_item)

        if component == "CPU":
            if known_model:
                _put(extracted, evidence, "model", known_model, None, source_url)
                evidence["model"]["source_type"] = "local_catalog_match"
            else:
                item = pair(r"processor model", r"cpu model", r"^model$")
                _put(extracted, evidence, "model", value(item) or None, item, source_url)
            item = pair(r"^(?:cpu )?socket$", r"socket type")
            sockets = _sockets(value(item))
            _put(extracted, evidence, "socket", sockets[0] if sockets else None, item, source_url)
            item = pair(r"^(?:processor )?tdp$", r"thermal design power")
            _put(extracted, evidence, "tdp_w", _unit_number(value(item), "w"), item, source_url)

        elif component == "Motherboard":
            item = pair(r"^(?:cpu )?socket$", r"socket type")
            sockets = _sockets(value(item))
            _put(extracted, evidence, "socket", sockets[0] if sockets else None, item, source_url)
            item = pair(r"supported (?:cpu|processor)", r"compatible (?:cpu|processor)")
            _put(extracted, evidence, "supported_cpu_models", _tokens(value(item)), item, source_url)
            item = pair(r"memory type", r"supported memory", r"^ram type$")
            memory_types = _memory_types(value(item)) or _memory_types(description)
            _put(
                extracted,
                evidence,
                "memory_types",
                memory_types,
                item or description_item,
                source_url,
            )
            item = pair(r"maximum memory", r"max memory")
            _put(extracted, evidence, "max_memory_gb", _capacity_gb(value(item)), item, source_url)
            item = pair(r"memory slots", r"dimm slots")
            _put(extracted, evidence, "memory_slots", _number(value(item)), item, source_url)
            item = pair(r"^form factor$", r"motherboard form factor")
            forms = _form_factors(value(item))
            _put(extracted, evidence, "form_factor", forms[0] if forms else None, item, source_url)
            item = pair(r"pcie.*x16.*slots", r"pci express.*x16")
            pcie_slots = _number(value(item))
            if pcie_slots is None and re.search(r"pci(?:e| express)[^.;,]{0,30}x16", description, re.IGNORECASE):
                pcie_slots = 1.0
            _put(
                extracted,
                evidence,
                "pcie_x16_slots",
                pcie_slots,
                item or description_item,
                source_url,
            )
            item = pair(r"pcie generation", r"pci express version")
            _put(extracted, evidence, "pcie_generation", _number(value(item)), item, source_url)
            item = pair(r"storage interface", r"storage connectors", r"m 2.*sata")
            _put(extracted, evidence, "storage_interfaces", _storage_interfaces(value(item)), item, source_url)
            # A listing's "main power connector" (usually 24-pin) alone is
            # not the complete set of motherboard power requirements. Only
            # accept a combined connector specification that also identifies
            # CPU power; otherwise the compatibility check must remain UNKNOWN.
            item = pair(r"^power connectors$", r"^power connector$",
                        r"^motherboard power connectors$", r"^internal power connectors$")
            connector_text = value(item)
            connectors = _connectors(connector_text)
            if "ATX 24-pin" in connectors and "EPS 8-pin" not in connectors:
                # Motherboard manuals commonly put the 8-pin count before the
                # CPU/EPS designation (e.g. "8-pin CPU_PWR" / "8-pin ATX 12V").
                cpu_eight = re.search(
                    r"(?<!\d)(?:(\d+)\s*[x×]\s*)?8\s*[- ]?pin\s*"
                    r"(?:cpu(?:_pwr)?|eps|atx\s*12v|\+12v)\b",
                    connector_text, re.IGNORECASE,
                )
                if cpu_eight:
                    connectors["EPS 8-pin"] = int(cpu_eight.group(1) or 1)
            if "ATX 24-pin" in connectors and "EPS 8-pin" in connectors:
                _put(extracted, evidence, "required_power_connectors", connectors, item, source_url)

        elif component == "RAM":
            item = pair(r"memory type", r"ram type", r"^type$")
            types = _memory_types(value(item)) or _memory_types(description)
            _put(
                extracted,
                evidence,
                "memory_type",
                types[0] if types else None,
                item or description_item,
                source_url,
            )
            item = pair(r"capacity", r"memory size")
            capacity_source = item or description_item
            _put(
                extracted,
                evidence,
                "capacity_gb",
                _capacity_gb(
                    value(capacity_source), require_unit=capacity_source is description_item
                ),
                capacity_source,
                source_url,
            )
            item = pair(
                r"module count",
                r"number of modules",
                r"modules in kit",
                r"number of sticks",
            )
            _put(extracted, evidence, "module_count", _count(value(item)), item, source_url)

        elif component == "GPU":
            item = pair(r"^(?:vram|video memory|gpu memory|graphics memory|graphics card memory|graphics card ram|memory size|video memory size|gpu memory size|graphics memory size)$")
            _put(extracted, evidence, "vram_gb", _capacity_gb(value(item), require_unit=True), item, source_url)
            item = pair(r"^(?:gpu |graphics |video )?memory bandwidth$")
            _put(extracted, evidence, "bandwidth_gbs", _gpu_unit_value(value(item), {
                "GB/s": 1.0, "GB/sec": 1.0, "GBps": 1.0,
                "TB/s": 1000.0, "TB/sec": 1000.0, "TBps": 1000.0,
                "Gb/s": 0.125, "Gbit/s": 0.125, "Gbps": 0.125,
                "Tb/s": 125.0, "Tbit/s": 125.0, "Tbps": 125.0,
            }), item, source_url)
            item = pair(r"^(?:number of )?(?:cuda cores?|stream processors?|shader cores?|shaders?)$")
            _put(extracted, evidence, "shaders", _gpu_core_count(value(item)), item, source_url)
            item = pair(r"^(?:gpu|graphics|core|boost|gpu boost|graphics boost|gpu core|graphics core) clock(?: speed| frequency)?$")
            _put(extracted, evidence, "gpu_clock_mhz", _gpu_unit_value(value(item), {"MHz": 1.0, "GHz": 1000.0}, ignore_case=True), item, source_url)
            item = pair(r"^(?:fp32|single precision)(?: compute| performance| throughput| compute performance)?$")
            _put(extracted, evidence, "fp32_tflops", _gpu_unit_value(value(item), {"TFLOPS": 1.0, "GFLOPS": 0.001}, ignore_case=True), item, source_url)
            item = pair(r"bus interface", r"interface")
            interface_match = re.search(
                r"pci(?:e| express)(?:\s*(?:gen)?\s*\d(?:\.\d)?)?"
                r"(?:\s*x\s*(1|4|8|16))?",
                value(item),
                re.IGNORECASE,
            )
            interface = (
                f"PCIe x{interface_match.group(1)}"
                if interface_match and interface_match.group(1)
                else "PCIe"
                if interface_match
                else None
            )
            _put(extracted, evidence, "interface", interface, item, source_url)
            item = pair(r"pcie generation", r"pci express version")
            _put(extracted, evidence, "pcie_generation", _number(value(item)), item, source_url)
            item = pair(r"(?:card|product|gpu) length", r"^length$", r"^depth$")
            _put(extracted, evidence, "length_mm", _unit_number(value(item), "mm"), item, source_url)
            item = pair(
                r"^(?:gpu |card )?slot(?: width| thickness)$",
                r"^slots? occupied$",
                r"^width in slots$",
            )
            _put(
                extracted,
                evidence,
                "slots",
                _gpu_slot_width(value(item)),
                item,
                source_url,
            )
            item = pair(r"^board power$", r"^graphics card power$", r"^total board power$", r"^tdp$", r"^gpu tdp$")
            gpu_power = _power_watts(value(item))
            _put(extracted, evidence, "board_power_w", gpu_power, item, source_url)
            _put(extracted, evidence, "tdp_w", gpu_power, item, source_url)
            item = pair(r"recommended (?:system )?(?:power|psu)")
            _put(extracted, evidence, "recommended_psu_w", _number(value(item)), item, source_url)
            item = pair(r"power connectors", r"supplementary power")
            _put(extracted, evidence, "required_power_connectors", _connectors(value(item)), item, source_url)

        elif component == "SSD":
            item = pair(r"interface", r"storage interface")
            interface_source = item or description_item
            interfaces = _storage_interfaces(value(interface_source))
            _put(
                extracted,
                evidence,
                "interface",
                interfaces[0] if len(interfaces) == 1 else None,
                interface_source,
                source_url,
            )
            item = pair(r"capacity", r"storage size")
            capacity_source = item or description_item
            _put(
                extracted,
                evidence,
                "capacity_gb",
                _capacity_gb(
                    value(capacity_source), require_unit=capacity_source is description_item
                ),
                capacity_source,
                source_url,
            )

        elif component == "PSU":
            item = pair(r"wattage", r"total power", r"rated power", r"power output")
            _put(extracted, evidence, "wattage", _number(value(item)), item, source_url)
            item = pair(r"^form factor$", r"psu form factor")
            forms = _form_factors(value(item))
            _put(extracted, evidence, "form_factor", forms[0] if forms else None, item, source_url)
            item = pair(r"connectors", r"cables")
            _put(extracted, evidence, "power_connectors", _connectors(value(item)), item, source_url)

        elif component == "Case":
            item = pair(r"motherboard (?:support|form factor)", r"supported motherboards")
            _put(extracted, evidence, "motherboard_form_factors", _form_factors(value(item)), item, source_url)
            item = pair(r"psu (?:support|form factor)", r"power supply form factor")
            _put(extracted, evidence, "psu_form_factors", _form_factors(value(item)), item, source_url)
            item = pair(r"max(?:imum)? gpu length", r"graphics card clearance")
            _put(extracted, evidence, "max_gpu_length_mm", _unit_number(value(item), "mm"), item, source_url)
            # Total expansion slots do not specify the maximum GPU thickness.
            item = pair(r"max(?:imum)? gpu slots", r"max(?:imum)? graphics card slots")
            _put(extracted, evidence, "max_gpu_slots", _number(value(item)), item, source_url)
            item = pair(r"max(?:imum)? (?:cpu )?cooler height", r"cooler clearance")
            _put(extracted, evidence, "max_cooler_height_mm", _unit_number(value(item), "mm"), item, source_url)

        elif component == "Cooler":
            item = pair(r"supported sockets", r"socket compatibility", r"cpu socket")
            _put(extracted, evidence, "supported_sockets", _sockets(value(item)), item, source_url)
            item = pair(r"(?:cooler )?height")
            _put(extracted, evidence, "height_mm", _unit_number(value(item), "mm"), item, source_url)
            item = pair(r"cooling capacity", r"tdp support", r"thermal capacity")
            _put(
                extracted,
                evidence,
                "cooling_capacity_w",
                _power_watts(value(item)),
                item,
                source_url,
            )

        # Never overwrite a local field with a lower-priority web field.
        merged = {**extracted, **fields}
        # Evidence must describe the selected value; a skipped web value cannot
        # become provenance for an existing catalog value.
        evidence = {name: row for name, row in evidence.items() if name not in fields}
        for row in evidence.values():
            row["source_type"] = source_type
        missing = [name for name in REQUIRED_FIELDS.get(component, ()) if name not in merged]
        return {
            "features": merged,
            "status": "SOURCE_CONFIRMED" if not missing else "PARTIAL_SPECIFICATIONS",
            "missing_fields": missing,
            "evidence": evidence,
            "structured_pairs_seen": len(pairs),
        }
