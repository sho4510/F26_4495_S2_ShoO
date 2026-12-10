"""Validate whether a structured set of PC parts can form a build.

This module never infers compatibility from a product title. Missing or invalid
specifications produce UNKNOWN checks and explicit mismatches produce FAIL checks.
Exploratory optimization may retain clearly labeled unverified builds.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

PASS = "PASS"
FAIL = "FAIL"
UNKNOWN = "UNKNOWN"

REQUIRED_PARTS = (
    "CPU",
    "GPU",
    "Motherboard",
    "RAM",
    "SSD",
    "PSU",
    "Case",
    "Cooler",
)

CHECK_KEYS = ("socket", "memory", "pcie", "case_fit", "psu", "cooling")


@dataclass(frozen=True)
class RuleContext:
    """Immutable input passed to every compatibility rule."""

    build: Mapping[str, Any]
    parts: Mapping[str, Mapping[str, Any]]
    compatibility_policy: str
    psu_headroom: float
    other_components_power_w: float


@dataclass(frozen=True)
class RuleResult:
    """A rule clause plus non-gating warnings emitted by that rule."""

    clause: dict | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompatibilityRule:
    """Declarative rule registration used by the verifier engine."""

    rule_id: str
    category: str
    evaluate: Callable[[RuleContext], RuleResult]


@dataclass(frozen=True)
class CandidateRuleContext:
    """Input passed to product-listing identity sanity rules.

    These rules do not infer compatibility from a title.  They only reject an
    explicit contradiction between a listing title and an independently
    parsed specification (for example, a title saying DDR5 while the parsed
    field says DDR4).  This prevents a malformed listing from forming a
    seemingly valid build.
    """

    candidate: Mapping[str, Any]
    component: str
    name: str
    features: Mapping[str, Any]


@dataclass(frozen=True)
class CandidateRule:
    """Declarative registration for candidate-level sanity checks."""

    rule_id: str
    evaluate: Callable[[CandidateRuleContext], dict | None]


@dataclass(frozen=True)
class CandidatePairRule:
    """Rule for explicit contradictions between two listing identities.

    Pair rules are deliberately one-way: a title may disprove a combination
    when both products explicitly disagree, but a title is never sufficient to
    prove that an otherwise undocumented combination is compatible.
    """

    rule_id: str
    components: tuple[str, str]
    evaluate: Callable[[Mapping[str, Any], Mapping[str, Any]], dict | None]

TOKEN_ALIASES = {
    "matx": "micro_atx",
    "microatx": "micro_atx",
    "micro_atx": "micro_atx",
    "miniitx": "mini_itx",
    "mini_itx": "mini_itx",
    "m_2": "m2",
    "m_2_nvme": "m2_nvme",
    "nvme": "m2_nvme",
    "pcie_nvme": "m2_nvme",
    "sata_iii": "sata",
    "pcie16": "pcie_x16",
    "pcie_x_16": "pcie_x16",
    "8_pin_pcie": "pcie_8pin",
    "pcie_8_pin": "pcie_8pin",
    "12v_2x6": "12v_2x6",
    "12vhpwr": "12vhpwr",
    # Socket labels commonly differ only by spacing/punctuation.
    "am_4": "am4",
    "am_5": "am5",
    "lga_1150": "lga1150",
    "lga_1151": "lga1151",
    "lga_1200": "lga1200",
    "lga_1700": "lga1700",
    "lga_1851": "lga1851",
}


def _token(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    token = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return TOKEN_ALIASES.get(token, token)


def _tokens(value: object) -> set[str] | None:
    if isinstance(value, str):
        token = _token(value)
        return {token} if token else None
    if not isinstance(value, (list, tuple, set, frozenset)):
        return None
    result = {_token(item) for item in value}
    result.discard(None)
    return result or None


def _memory_type_tokens(value: object) -> set[str] | None:
    """Tokenize DDR4/DDR5 lists, including combined labels such as DDR4/DDR5."""

    values = [value] if isinstance(value, str) else value
    if not isinstance(values, (list, tuple, set, frozenset)):
        return None
    result: set[str] = set()
    for item in values:
        text = str(item or "").casefold()
        generations = re.findall(r"ddr\s*([2345])", text)
        if generations:
            result.update(f"ddr{generation}" for generation in generations)
            continue
        token = _token(item)
        if token:
            result.add(token)
    return result or None


def _storage_interface_tokens(value: object) -> set[str] | None:
    """Keep M.2 form factors distinct from the storage protocols they carry.

    A bare M.2 label does not establish whether a slot supports SATA, NVMe,
    or both.  Ordinary SATA connectors do not establish M.2 SATA support.
    """

    values = [value] if isinstance(value, str) else value
    if not isinstance(values, (list, tuple, set, frozenset)):
        return None
    result: set[str] = set()
    for item in values:
        text = str(item or "").casefold()
        m2_pattern = r"(?<![a-z0-9])m[.\s_-]*2(?![a-z0-9])"
        is_m2 = bool(re.search(m2_pattern, text))
        is_nvme = "nvme" in text
        is_sata = "sata" in text
        if is_nvme:
            # NVMe is also used by non-M.2 drives (for example U.2). An
            # unqualified NVMe label does not prove an M.2 physical fit.
            if is_m2 and (not is_sata or re.search(m2_pattern + r"[.\s_-]*nvme", text)):
                result.add("m2_nvme")
            else:
                result.add("nvme_unspecified")
        if is_sata:
            if not is_m2:
                result.add("sata")
            elif re.search(m2_pattern + r"[.\s_-]*sata", text):
                result.add("m2_sata")
            else:
                # "M.2 NVMe / SATA" may refer to SATA ports rather than
                # M.2 SATA support. Do not invent an explicit capability.
                result.add("ambiguous_sata")
        if is_m2 and not (is_nvme or is_sata):
            result.add("m2")
        if "pcie" in text and not (is_nvme or is_sata or is_m2):
            result.add("pcie_unspecified")
        elif not (is_nvme or is_sata or is_m2):
            token = _token(item)
            if token:
                result.add(token)
    return result or None


def _number(value: object, *, allow_zero: bool = False) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    lower_ok = value >= 0 if allow_zero else value > 0
    return value if math.isfinite(value) and lower_ok else None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _candidate_title(context: CandidateRuleContext) -> str:
    """Return the strongest available listing title for contradiction checks."""

    values = [context.name]
    for offer in context.candidate.get("offers", ()):
        if isinstance(offer, Mapping) and offer.get("title"):
            values.append(str(offer["title"]))
    return " ".join(values).casefold()


def _candidate_title_from_mapping(candidate: Mapping[str, Any]) -> str:
    values = [candidate.get("name") or ""]
    for offer in candidate.get("offers", ()):
        if isinstance(offer, Mapping) and offer.get("title"):
            values.append(str(offer["title"]))
    return " ".join(map(str, values)).casefold()


def _explicit_ddr(title: str) -> str | None:
    generations = set(re.findall(r"\bddr\s*([2345])\b", title.casefold()))
    return f"ddr{next(iter(generations))}" if len(generations) == 1 else None


def _feature_ddr(features: Mapping[str, Any]) -> str | None:
    generations = set()
    for field in ("memory_type", "generation"):
        token = _token(features.get(field))
        if token and re.fullmatch(r"ddr[2345]", token):
            generations.add(token)
    return next(iter(generations)) if len(generations) == 1 else None


def _rule_candidate_memory_generation(
    context: CandidateRuleContext,
) -> dict | None:
    if context.component != "RAM":
        return None
    title_generation = _explicit_ddr(_candidate_title(context))
    parsed_generations = {
        token
        for field in ("memory_type", "generation")
        if (token := _token(context.features.get(field)))
        and re.fullmatch(r"ddr[2345]", token)
    }
    if len(parsed_generations) > 1:
        return _clause(
            "identity.ram_generation",
            FAIL,
            "The parsed RAM memory type and generation contradict each other.",
            evidence={"RAM.parsed_generations": sorted(parsed_generations)},
        )
    feature_generation = _feature_ddr(context.features)
    if title_generation and feature_generation and title_generation != feature_generation:
        return _clause(
            "identity.ram_generation",
            FAIL,
            "The RAM title and parsed memory generation contradict each other.",
            evidence={
                "RAM.title_generation": title_generation,
                "RAM.feature_generation": feature_generation,
            },
        )
    return None


def _explicit_socket(title: str) -> str | None:
    sockets = set(
        re.findall(r"\b(?:am[45]|lga\s*\d{4}|tr4|strx4)\b", title.casefold())
    )
    normalized = {_token(value.replace(" ", "")) for value in sockets}
    normalized.discard(None)
    return next(iter(normalized)) if len(normalized) == 1 else None


def _candidate_explicit_socket(candidate: Mapping[str, Any]) -> str | None:
    return _explicit_socket(_candidate_title_from_mapping(candidate))


def _candidate_explicit_ddr(candidate: Mapping[str, Any]) -> str | None:
    return _explicit_ddr(_candidate_title_from_mapping(candidate))


def _pair_identity_clause(
    clause_id: str,
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    left_value: str | None,
    right_value: str | None,
    left_path: str,
    right_path: str,
    label: str,
) -> dict | None:
    if left_value is None or right_value is None or left_value == right_value:
        return None
    return _clause(
        clause_id,
        FAIL,
        f"{label} explicitly contradict each other in the listing titles.",
        evidence={
            left_path: left_value,
            right_path: right_value,
            "left_name": str(left.get("name") or ""),
            "right_name": str(right.get("name") or ""),
        },
    )


def _pair_socket(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict | None:
    return _pair_identity_clause(
        "identity_pair.socket", left, right,
        _candidate_explicit_socket(left), _candidate_explicit_socket(right),
        "left.title_socket", "right.title_socket", "CPU/socket-family titles",
    )


def _pair_memory(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict | None:
    return _pair_identity_clause(
        "identity_pair.memory_generation", left, right,
        _candidate_explicit_ddr(left), _candidate_explicit_ddr(right),
        "left.title_memory_generation", "right.title_memory_generation",
        "RAM and motherboard memory-generation titles",
    )


CANDIDATE_PAIR_RULES: tuple[CandidatePairRule, ...] = (
    CandidatePairRule("identity_pair.cpu_motherboard_socket", ("CPU", "Motherboard"), _pair_socket),
    CandidatePairRule("identity_pair.cpu_cooler_socket", ("CPU", "Cooler"), _pair_socket),
    CandidatePairRule("identity_pair.ram_motherboard_memory", ("RAM", "Motherboard"), _pair_memory),
)


def validate_candidate_pairs(metadata: Mapping[str, Any]) -> dict:
    """Reject only explicit cross-listing identity contradictions.

    Missing title evidence returns no failure.  That is intentional: the
    structured compatibility rules remain responsible for positive evidence,
    while these checks prevent a CPU/board/cooler or RAM/board pair whose
    listing titles explicitly name incompatible sockets or DDR generations.
    """

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    clauses: list[dict] = []
    for rule in CANDIDATE_PAIR_RULES:
        left = metadata.get(rule.components[0])
        right = metadata.get(rule.components[1])
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            continue
        clause = rule.evaluate(left, right)
        if clause is not None:
            clause["id"] = rule.rule_id
            clause["rule"] = rule.rule_id
            clauses.append(clause)
    failures = [clause["id"] for clause in clauses if clause["status"] == FAIL]
    return {
        "status": "INCOMPATIBLE" if failures else "COMPATIBLE",
        "failures": failures,
        "clauses": clauses,
        "rule_count": len(CANDIDATE_PAIR_RULES),
    }


def _rule_candidate_socket(
    context: CandidateRuleContext,
) -> dict | None:
    if context.component not in {"CPU", "Motherboard", "Cooler"}:
        return None
    title_socket = _explicit_socket(_candidate_title(context))
    if not title_socket:
        return None
    feature_socket = _token(context.features.get("socket"))
    if feature_socket is None and context.component == "Cooler":
        supported = _tokens(context.features.get("supported_sockets"))
        if supported and len(supported) == 1:
            feature_socket = next(iter(supported))
    if feature_socket and title_socket != feature_socket:
        return _clause(
            "identity.socket",
            FAIL,
            "The listing title and parsed socket specification contradict each other.",
            evidence={
                f"{context.component}.title_socket": title_socket,
                f"{context.component}.feature_socket": feature_socket,
            },
        )
    return None


def _rule_candidate_storage_interface(
    context: CandidateRuleContext,
) -> dict | None:
    if context.component != "SSD":
        return None
    title = _candidate_title(context)
    interface = _token(context.features.get("interface"))
    if not interface:
        return None
    title_nvme = bool(re.search(r"\bnvme\b", title))
    title_sata = bool(re.search(r"\bsata\b", title))
    feature_nvme = interface in {"m2_nvme", "nvme", "pcie_nvme"}
    feature_sata = interface == "sata"
    if (title_nvme and feature_sata) or (title_sata and feature_nvme):
        return _clause(
            "identity.storage_interface",
            FAIL,
            "The SSD title and parsed storage interface contradict each other.",
            evidence={
                "SSD.title_nvme": title_nvme,
                "SSD.title_sata": title_sata,
                "SSD.feature_interface": interface,
            },
        )
    return None


def _rule_candidate_gpu_slots(context: CandidateRuleContext) -> dict | None:
    """Reject an implausible parsed GPU width instead of pairing it silently."""

    if context.component != "GPU":
        return None
    slots = _number(context.features.get("slots"))
    if slots is not None and slots > 8:
        return _clause(
            "identity.gpu_slots",
            FAIL,
            "The parsed GPU slot thickness is implausibly large; verify the source units.",
            evidence={"GPU.slots": slots},
        )
    return None


def _rule_candidate_psu_wattage(
    context: CandidateRuleContext,
) -> dict | None:
    if context.component != "PSU":
        return None
    feature_wattage = _number(context.features.get("wattage"))
    if feature_wattage is None:
        return None
    title_wattages = {
        int(value)
        for value in re.findall(r"(?<!\d)(\d{3,4})\s*w(?:att)?\b", _candidate_title(context))
    }
    if len(title_wattages) == 1:
        title_wattage = next(iter(title_wattages))
        if title_wattage != int(feature_wattage):
            return _clause(
                "identity.psu_wattage",
                FAIL,
                "The PSU title and parsed wattage contradict each other.",
                evidence={
                    "PSU.title_wattage": title_wattage,
                    "PSU.feature_wattage": feature_wattage,
                },
            )
    return None


CANDIDATE_RULES: tuple[CandidateRule, ...] = (
    CandidateRule("identity.ram_generation", _rule_candidate_memory_generation),
    CandidateRule("identity.socket", _rule_candidate_socket),
    CandidateRule("identity.storage_interface", _rule_candidate_storage_interface),
    CandidateRule("identity.psu_wattage", _rule_candidate_psu_wattage),
    CandidateRule("identity.gpu_slots", _rule_candidate_gpu_slots),
)


def validate_candidate(candidate: Mapping[str, Any]) -> dict:
    """Reject explicit listing/specification contradictions before combinations.

    A title is never used as positive compatibility evidence.  If a title and
    a structured field disagree, however, the candidate is unsafe to combine
    and is marked ``INCOMPATIBLE`` at the data-quality layer.
    """

    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    component = str(candidate.get("component") or "")
    features = _mapping(candidate.get("features"))
    context = CandidateRuleContext(
        candidate=candidate,
        component=component,
        name=str(candidate.get("name") or ""),
        features=features,
    )
    clauses = [
        clause
        for rule in CANDIDATE_RULES
        if (clause := rule.evaluate(context)) is not None
    ]
    failures = [clause["id"] for clause in clauses if clause["status"] == FAIL]
    return {
        "status": "INCOMPATIBLE" if failures else "COMPATIBLE",
        "failures": failures,
        "clauses": clauses,
        "rule_count": len(CANDIDATE_RULES),
    }


def _part(build: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    parts = _mapping(build.get("parts")) or build
    raw = next(
        (
            value
            for key, value in parts.items()
            if isinstance(key, str) and key.casefold() == name.casefold()
        ),
        {},
    )
    raw = _mapping(raw)
    nested = _mapping(raw.get("specs")) or _mapping(raw.get("features"))
    return nested or raw


def _clause(
    clause_id: str,
    status: str,
    message: str,
    *,
    missing: tuple[str, ...] = (),
    evidence: Mapping[str, Any] | None = None,
) -> dict:
    return {
        "id": clause_id,
        "status": status,
        "message": message,
        "missing_fields": list(missing),
        "evidence": dict(evidence or {}),
    }


def _equal_clause(
    clause_id: str,
    left: object,
    left_path: str,
    right: object,
    right_path: str,
    label: str,
) -> dict:
    left_token, right_token = _token(left), _token(right)
    missing = tuple(
        path
        for value, path in ((left_token, left_path), (right_token, right_path))
        if value is None
    )
    if missing:
        return _clause(
            clause_id,
            UNKNOWN,
            f"{label} cannot be verified because required specifications are missing.",
            missing=missing,
        )
    passed = left_token == right_token
    return _clause(
        clause_id,
        PASS if passed else FAIL,
        f"{label} match." if passed else f"{label} do not match.",
        evidence={left_path: left_token, right_path: right_token},
    )


def _member_clause(
    clause_id: str,
    actual: object,
    actual_path: str,
    allowed: object,
    allowed_path: str,
    label: str,
) -> dict:
    actual_token, allowed_tokens = _token(actual), _tokens(allowed)
    missing = tuple(
        path
        for value, path in (
            (actual_token, actual_path),
            (allowed_tokens, allowed_path),
        )
        if value is None
    )
    if missing:
        return _clause(
            clause_id,
            UNKNOWN,
            f"{label} cannot be verified because required specifications are missing.",
            missing=missing,
        )
    passed = actual_token in allowed_tokens
    return _clause(
        clause_id,
        PASS if passed else FAIL,
        f"{label} is supported." if passed else f"{label} is not supported.",
        evidence={actual_path: actual_token, allowed_path: sorted(allowed_tokens)},
    )


def _cpu_support_clause(cpu: Mapping[str, Any], motherboard: Mapping[str, Any]) -> dict:
    """A partial allowlist establishes support but cannot establish exclusion."""
    actual = _token(cpu.get("model"))
    unsupported = _tokens(motherboard.get("unsupported_cpu_models"))
    if actual is not None and unsupported and actual in unsupported:
        return _clause(
            "socket.cpu_support", FAIL,
            "The selected CPU is explicitly listed as unsupported.",
            evidence={"CPU.model": actual, "Motherboard.unsupported_cpu_models": sorted(unsupported)},
        )
    result = _member_clause(
        "socket.cpu_support", cpu.get("model"), "CPU.model",
        motherboard.get("supported_cpu_models"), "Motherboard.supported_cpu_models",
        "CPU model support",
    )
    if result["status"] == FAIL and motherboard.get("cpu_support_list_complete") is not True:
        return _clause(
            "socket.cpu_support", UNKNOWN,
            "The CPU is absent from a partial support list; its support is unverified.",
            missing=("Motherboard.complete_cpu_support_evidence",),
            evidence=result["evidence"],
        )
    return result


def _maximum_clause(
    clause_id: str,
    actual: object,
    actual_path: str,
    maximum: object,
    maximum_path: str,
    label: str,
    allow_zero_maximum: bool = False,
) -> dict:
    actual_number = _number(actual)
    maximum_number = _number(maximum, allow_zero=allow_zero_maximum)
    missing = tuple(
        path
        for value, path in (
            (actual_number, actual_path),
            (maximum_number, maximum_path),
        )
        if value is None
    )
    if missing:
        return _clause(
            clause_id,
            UNKNOWN,
            f"{label} cannot be verified because required dimensions are missing.",
            missing=missing,
        )
    passed = actual_number <= maximum_number
    return _clause(
        clause_id,
        PASS if passed else FAIL,
        f"{label} is within the limit." if passed else f"{label} exceeds the limit.",
        evidence={actual_path: actual_number, maximum_path: maximum_number},
    )


def _minimum_clause(
    clause_id: str,
    available: object,
    available_path: str,
    required: object,
    required_path: str,
    label: str,
) -> dict:
    available_number, required_number = _number(available), _number(required)
    missing = tuple(
        path
        for value, path in (
            (available_number, available_path),
            (required_number, required_path),
        )
        if value is None
    )
    if missing:
        return _clause(
            clause_id,
            UNKNOWN,
            f"{label} cannot be verified because required values are missing.",
            missing=missing,
        )
    passed = available_number >= required_number
    return _clause(
        clause_id,
        PASS if passed else FAIL,
        f"{label} meets the requirement."
        if passed
        else f"{label} is below the requirement.",
        evidence={available_path: available_number, required_path: required_number},
    )


def _connector_counts(value: object) -> Counter | None:
    if not isinstance(value, Mapping):
        return None
    result = Counter()
    for connector, count in value.items():
        name = _token(connector)
        amount = _number(count, allow_zero=True)
        if name is None or amount is None or not amount.is_integer():
            return None
        result[name] += int(amount)
    return result


def _connector_clause(gpu: Mapping, motherboard: Mapping, psu: Mapping) -> dict:
    gpu_required = _connector_counts(gpu.get("required_power_connectors"))
    board_required = _connector_counts(motherboard.get("required_power_connectors"))
    available = _connector_counts(psu.get("power_connectors"))
    missing = tuple(
        path
        for value, path in (
            (gpu_required, "GPU.required_power_connectors"),
            (board_required, "Motherboard.required_power_connectors"),
            (available, "PSU.power_connectors"),
        )
        if value is None
    )
    if missing:
        return _clause(
            "psu.connectors",
            UNKNOWN,
            "Power connector compatibility cannot be verified.",
            missing=missing,
        )
    required = gpu_required + board_required
    shortages = {
        connector: count - available[connector]
        for connector, count in required.items()
        if available[connector] < count
    }
    return _clause(
        "psu.connectors",
        FAIL if shortages else PASS,
        "The PSU is missing required connectors."
        if shortages
        else "The PSU provides the required connectors.",
        evidence={
            "required": dict(required),
            "available": dict(available),
            "shortages": shortages,
        },
    )


def _power_clause(
    build: Mapping,
    cpu: Mapping,
    gpu: Mapping,
    psu: Mapping,
    headroom: float,
    other_power_w: float,
) -> tuple[dict, list[str]]:
    available = _number(psu.get("wattage"))
    recommended = _number(gpu.get("recommended_psu_w"))
    estimated = _number(build.get("estimated_system_power_w"))
    warnings = []
    if estimated is not None:
        required = math.ceil(estimated * headroom)
        source = "build.estimated_system_power_w"
    else:
        cpu_power = max(
            (
                value
                for field in (
                    "tdp_w",
                    "package_power_w",
                    "max_turbo_power_w",
                    "power_limit_2_w",
                )
                if (value := _number(cpu.get(field))) is not None
            ),
            default=None,
        )
        gpu_power = _number(gpu.get("board_power_w")) or _number(gpu.get("tdp_w"))
        if cpu_power is not None and gpu_power is not None:
            required = math.ceil((cpu_power + gpu_power + other_power_w) * headroom)
            source = "CPU/GPU power plus allowance and headroom"
            warnings.append(
                f"PSU sizing uses a {other_power_w:g} W other-component allowance "
                f"and {headroom:g}x headroom; verify transient-load guidance."
            )
        elif recommended is not None:
            missing = ["build.estimated_system_power_w"]
            if cpu_power is None:
                missing.append("CPU.tdp_w_or_peak_power_w")
            if gpu_power is None:
                missing.append("GPU.board_power_w_or_tdp_w")
            return (
                _clause(
                    "psu.wattage",
                    UNKNOWN,
                    "GPU recommended PSU wattage is not enough to verify total system power.",
                    missing=tuple(missing),
                    evidence={"GPU.recommended_psu_w": recommended},
                ),
                warnings,
            )
        else:
            missing = ["build.estimated_system_power_w"]
            if available is None:
                missing.append("PSU.wattage")
            if _number(cpu.get("tdp_w")) is None:
                missing.append("CPU.tdp_w")
            if (
                _number(gpu.get("board_power_w")) is None
                and _number(gpu.get("tdp_w")) is None
            ):
                missing.append("GPU.board_power_w")
            missing.append("GPU.recommended_psu_w")
            return (
                _clause(
                    "psu.wattage",
                    UNKNOWN,
                    "Required PSU wattage cannot be calculated.",
                    missing=tuple(missing),
                ),
                warnings,
            )
    if recommended is not None:
        required = max(required, math.ceil(recommended))
    if available is None:
        return (
            _clause(
                "psu.wattage",
                UNKNOWN,
                "PSU wattage is missing.",
                missing=("PSU.wattage",),
                evidence={"required_w": required, "source": source},
            ),
            warnings,
        )
    passed = available >= required
    return (
        _clause(
            "psu.wattage",
            PASS if passed else FAIL,
            "PSU wattage meets the estimated requirement."
            if passed
            else "PSU wattage is below the estimated requirement.",
            evidence={
                "available_w": available,
                "required_w": required,
                "source": source,
            },
        ),
        warnings,
    )


def _rule_socket_match(ctx: RuleContext) -> RuleResult:
    cpu, motherboard = ctx.parts["CPU"], ctx.parts["Motherboard"]
    return RuleResult(
        _equal_clause(
            "socket.cpu_motherboard",
            cpu.get("socket"),
            "CPU.socket",
            motherboard.get("socket"),
            "Motherboard.socket",
            "CPU and motherboard sockets",
        )
    )


def _rule_cpu_support(ctx: RuleContext) -> RuleResult:
    cpu, motherboard = ctx.parts["CPU"], ctx.parts["Motherboard"]
    return RuleResult(_cpu_support_clause(cpu, motherboard))


def _rule_ram_type(ctx: RuleContext) -> RuleResult:
    ram, motherboard = ctx.parts["RAM"], ctx.parts["Motherboard"]
    actual = _token(ram.get("memory_type"))
    allowed = _memory_type_tokens(motherboard.get("memory_types"))
    if actual is None or allowed is None:
        return RuleResult(_clause(
            "memory.ram_type", UNKNOWN,
            "RAM memory type cannot be verified because required specifications are missing.",
            missing=tuple(path for value, path in ((actual, "RAM.memory_type"), (allowed, "Motherboard.memory_types")) if value is None),
        ))
    return RuleResult(_clause(
        "memory.ram_type",
        PASS if actual in allowed else FAIL,
        "RAM memory type is supported." if actual in allowed else "RAM memory type is not supported.",
        evidence={"RAM.memory_type": actual, "Motherboard.memory_types": sorted(allowed)},
    ))


def _rule_ram_capacity(ctx: RuleContext) -> RuleResult:
    ram, motherboard = ctx.parts["RAM"], ctx.parts["Motherboard"]
    if "max_memory_gb" not in motherboard and "capacity_gb" not in ram:
        return RuleResult(None)
    return RuleResult(
        _maximum_clause(
            "memory.capacity",
            ram.get("capacity_gb"),
            "RAM.capacity_gb",
            motherboard.get("max_memory_gb"),
            "Motherboard.max_memory_gb",
            "Installed RAM capacity",
            allow_zero_maximum=True,
        )
    )


def _rule_ram_module_count(ctx: RuleContext) -> RuleResult:
    ram, motherboard = ctx.parts["RAM"], ctx.parts["Motherboard"]
    return RuleResult(
        _maximum_clause(
            "memory.module_count",
            ram.get("module_count"),
            "RAM.module_count",
            motherboard.get("memory_slots"),
            "Motherboard.memory_slots",
            "RAM module count",
            allow_zero_maximum=True,
        )
    )


def _rule_gpu_slot(ctx: RuleContext) -> RuleResult:
    gpu, motherboard = ctx.parts["GPU"], ctx.parts["Motherboard"]
    gpu_interface = _token(gpu.get("interface"))
    pcie_slots = _number(motherboard.get("pcie_x16_slots"), allow_zero=True)
    if gpu_interface is None or pcie_slots is None:
        missing = []
        if gpu_interface is None:
            missing.append("GPU.interface")
        if pcie_slots is None:
            missing.append("Motherboard.pcie_x16_slots")
        return RuleResult(
            _clause(
                "pcie.gpu_slot",
                UNKNOWN,
                "GPU slot compatibility cannot be verified.",
                missing=tuple(missing),
            )
        )
    # A PCIe x1/x4/x8/x16 card can be installed in a physical x16 slot.
    passed = gpu_interface.startswith("pcie") and pcie_slots >= 1
    return RuleResult(
        _clause(
            "pcie.gpu_slot",
            PASS if passed else FAIL,
            "A compatible PCIe x16 slot is available."
            if passed
            else "A compatible PCIe x16 slot is not available.",
            evidence={"GPU.interface": gpu_interface, "Motherboard.pcie_x16_slots": pcie_slots},
        )
    )


def _rule_storage_interface(ctx: RuleContext) -> RuleResult:
    ssd, motherboard = ctx.parts["SSD"], ctx.parts["Motherboard"]
    actual = _storage_interface_tokens(ssd.get("interface"))
    allowed = _storage_interface_tokens(motherboard.get("storage_interfaces"))
    missing = tuple(
        path
        for value, path in (
            (actual, "SSD.interface"),
            (allowed, "Motherboard.storage_interfaces"),
        )
        if value is None
    )
    if missing:
        return RuleResult(_clause(
            "pcie.storage_interface", UNKNOWN,
            "SSD interface cannot be verified because required specifications are missing.",
            missing=missing,
        ))
    # A bare M.2 connector is an unknown protocol, not a positive match with
    # either NVMe or M.2 SATA.  Explicit common protocols are still sufficient
    # when a list also contains an unspecified M.2 slot.
    unresolved = {"m2", "ambiguous_sata", "pcie_unspecified", "nvme_unspecified"}
    passed = bool((actual & allowed) - unresolved)
    # Separate SATA ports plus an M.2 NVMe slot do not establish whether
    # that M.2 slot also accepts SATA drives.
    m2_sata_ambiguous = "m2_sata" in actual and {"m2_nvme", "sata"} <= allowed
    if not passed and (actual & unresolved or allowed & unresolved or m2_sata_ambiguous):
        missing = tuple(path for values, path in (
            (actual, "SSD.interface"), (allowed, "Motherboard.storage_interfaces")
        ) if values & unresolved)
        if m2_sata_ambiguous and "Motherboard.storage_interfaces" not in missing:
            missing += ("Motherboard.storage_interfaces",)
        return RuleResult(_clause(
            "pcie.storage_interface", UNKNOWN,
            "The storage interface does not clearly specify the form factor and protocol.",
            missing=missing,
            evidence={
                "SSD.interface": sorted(actual),
                "Motherboard.storage_interfaces": sorted(allowed),
            },
        ))
    return RuleResult(_clause(
        "pcie.storage_interface",
        PASS if passed else FAIL,
        "SSD interface is supported." if passed else "SSD interface is not supported.",
        evidence={
            "SSD.interface": sorted(actual),
            "Motherboard.storage_interfaces": sorted(allowed),
        },
    ))


def _rule_ram_form_factor(ctx: RuleContext) -> RuleResult:
    ram, motherboard = ctx.parts["RAM"], ctx.parts["Motherboard"]
    if not ram.get("form_factor") and not motherboard.get("memory_form_factors"):
        return RuleResult(None)
    return RuleResult(_member_clause(
        "memory.form_factor",
        ram.get("form_factor"),
        "RAM.form_factor",
        motherboard.get("memory_form_factors"),
        "Motherboard.memory_form_factors",
        "RAM form factor",
    ))


def _rule_ram_speed(ctx: RuleContext) -> RuleResult:
    ram, motherboard = ctx.parts["RAM"], ctx.parts["Motherboard"]
    if ram.get("speed_mt_s") is None and motherboard.get("max_memory_speed_mt_s") is None:
        return RuleResult(None)
    clause = _maximum_clause(
        "memory.speed",
        ram.get("speed_mt_s"),
        "RAM.speed_mt_s",
        motherboard.get("max_memory_speed_mt_s"),
        "Motherboard.max_memory_speed_mt_s",
        "Rated RAM speed",
    )
    if clause["status"] == FAIL:
        # A module's advertised speed is not its actual configured speed.
        # A faster kit may run at a slower supported speed, but we cannot
        # guarantee that its profiles or timings work on this system.
        return RuleResult(
            _clause(
                "memory.speed",
                UNKNOWN,
                "The RAM's rated speed exceeds the motherboard's stated maximum; "
                "a lower operating speed may work but is not verified.",
                missing=("RAM.verified_operating_speed_and_profile",),
                evidence=clause["evidence"],
            ),
            ("RAM may need to run below its rated speed; verify the actual "
             "operating speed and memory profile for the CPU and motherboard.",),
        )
    return RuleResult(clause)


def _rule_storage_form_factor(ctx: RuleContext) -> RuleResult:
    ssd, motherboard = ctx.parts["SSD"], ctx.parts["Motherboard"]
    if not ssd.get("form_factor") and not motherboard.get("storage_form_factors"):
        return RuleResult(None)
    return RuleResult(_member_clause(
        "pcie.storage_form_factor",
        ssd.get("form_factor"),
        "SSD.form_factor",
        motherboard.get("storage_form_factors"),
        "Motherboard.storage_form_factors",
        "SSD form factor",
    ))


def _rule_motherboard_form_factor(ctx: RuleContext) -> RuleResult:
    motherboard, case = ctx.parts["Motherboard"], ctx.parts["Case"]
    return RuleResult(
        _member_clause(
            "case_fit.motherboard",
            motherboard.get("form_factor"),
            "Motherboard.form_factor",
            case.get("motherboard_form_factors"),
            "Case.motherboard_form_factors",
            "Motherboard form factor",
        )
    )


def _rule_gpu_length(ctx: RuleContext) -> RuleResult:
    gpu, case = ctx.parts["GPU"], ctx.parts["Case"]
    return RuleResult(
        _maximum_clause(
            "case_fit.gpu_length",
            gpu.get("length_mm"),
            "GPU.length_mm",
            case.get("max_gpu_length_mm"),
            "Case.max_gpu_length_mm",
            "GPU length",
            allow_zero_maximum=True,
        )
    )


def _rule_gpu_slots(ctx: RuleContext) -> RuleResult:
    gpu, case = ctx.parts["GPU"], ctx.parts["Case"]
    return RuleResult(
        _maximum_clause(
            "case_fit.gpu_slots",
            gpu.get("slots"),
            "GPU.slots",
            case.get("max_gpu_slots"),
            "Case.max_gpu_slots",
            "GPU slot thickness",
            allow_zero_maximum=True,
        )
    )


def _rule_psu_form_factor(ctx: RuleContext) -> RuleResult:
    psu, case = ctx.parts["PSU"], ctx.parts["Case"]
    return RuleResult(
        _member_clause(
            "case_fit.psu_form_factor",
            psu.get("form_factor"),
            "PSU.form_factor",
            case.get("psu_form_factors"),
            "Case.psu_form_factors",
            "PSU form factor",
        )
    )


def _rule_psu_wattage(ctx: RuleContext) -> RuleResult:
    clause, warnings = _power_clause(
        ctx.build,
        ctx.parts["CPU"],
        ctx.parts["GPU"],
        ctx.parts["PSU"],
        ctx.psu_headroom,
        ctx.other_components_power_w,
    )
    return RuleResult(clause, tuple(warnings))


def _rule_psu_connectors(ctx: RuleContext) -> RuleResult:
    return RuleResult(
        _connector_clause(ctx.parts["GPU"], ctx.parts["Motherboard"], ctx.parts["PSU"])
    )


def _rule_cooler_socket(ctx: RuleContext) -> RuleResult:
    return RuleResult(
        _member_clause(
            "cooling.socket",
            ctx.parts["CPU"].get("socket"),
            "CPU.socket",
            ctx.parts["Cooler"].get("supported_sockets"),
            "Cooler.supported_sockets",
            "Cooler socket",
        )
    )


def _rule_cooler_height(ctx: RuleContext) -> RuleResult:
    return RuleResult(
        _maximum_clause(
            "cooling.height",
            ctx.parts["Cooler"].get("height_mm"),
            "Cooler.height_mm",
            ctx.parts["Case"].get("max_cooler_height_mm"),
            "Case.max_cooler_height_mm",
            "Cooler height",
            allow_zero_maximum=True,
        )
    )


def _rule_cooling_capacity(ctx: RuleContext) -> RuleResult:
    cooler_capacity = _number(ctx.parts["Cooler"].get("cooling_capacity_w"))
    cpu_tdp = _number(ctx.parts["CPU"].get("tdp_w"))
    if cooler_capacity is not None and cpu_tdp is not None:
        warning = (
            "Cooler thermal ratings are not standardized; verify sustained "
            "temperatures for this specific CPU and case."
        )
        clause = _minimum_clause(
            "cooling.capacity",
            cooler_capacity,
            "Cooler.cooling_capacity_w",
            cpu_tdp,
            "CPU.tdp_w",
            "Cooler capacity",
        )
        if ctx.compatibility_policy == "exploratory" and clause["status"] == FAIL:
            return RuleResult(
                _clause(
                    "cooling.capacity",
                    UNKNOWN,
                    "The listed cooler rating is below CPU TDP; sustained cooling is unverified.",
                    missing=("Cooler.sustained_thermal_performance",),
                    evidence=clause["evidence"],
                ),
                (warning, "The listed cooler rating is below CPU TDP, but ratings are not standardized; thermal suitability requires manual review."),
            )
        return RuleResult(clause, (warning,))

    missing = []
    if cooler_capacity is None:
        missing.append("Cooler.cooling_capacity_w")
    if cpu_tdp is None:
        missing.append("CPU.tdp_w")
    return RuleResult(
        _clause(
            "cooling.capacity",
            UNKNOWN,
            "Cooler thermal capacity cannot be compared because the required specifications are missing.",
            missing=tuple(missing),
        ),
        (
            "Cooler thermal capacity could not be compared because a standardized "
            "rating was not available; verify sustained temperatures for this CPU.",
        ),
    )


# Adding a rule is intentionally data-driven: register an evaluator here and it
# will be executed and grouped by category by validate_build(). The evaluator
# returns a tri-state clause; UNKNOWN never silently becomes PASS.
COMPATIBILITY_RULES: tuple[CompatibilityRule, ...] = (
    CompatibilityRule("socket.cpu_motherboard", "socket", _rule_socket_match),
    CompatibilityRule("socket.cpu_support", "socket", _rule_cpu_support),
    CompatibilityRule("memory.ram_type", "memory", _rule_ram_type),
    CompatibilityRule("memory.form_factor", "memory", _rule_ram_form_factor),
    CompatibilityRule("memory.speed", "memory", _rule_ram_speed),
    CompatibilityRule("memory.capacity", "memory", _rule_ram_capacity),
    CompatibilityRule("memory.module_count", "memory", _rule_ram_module_count),
    CompatibilityRule("pcie.gpu_slot", "pcie", _rule_gpu_slot),
    CompatibilityRule("pcie.storage_interface", "pcie", _rule_storage_interface),
    CompatibilityRule("pcie.storage_form_factor", "pcie", _rule_storage_form_factor),
    CompatibilityRule("case_fit.motherboard", "case_fit", _rule_motherboard_form_factor),
    CompatibilityRule("case_fit.gpu_length", "case_fit", _rule_gpu_length),
    CompatibilityRule("case_fit.gpu_slots", "case_fit", _rule_gpu_slots),
    CompatibilityRule("case_fit.psu_form_factor", "case_fit", _rule_psu_form_factor),
    CompatibilityRule("psu.wattage", "psu", _rule_psu_wattage),
    CompatibilityRule("psu.connectors", "psu", _rule_psu_connectors),
    CompatibilityRule("cooling.socket", "cooling", _rule_cooler_socket),
    CompatibilityRule("cooling.height", "cooling", _rule_cooler_height),
    CompatibilityRule("cooling.capacity", "cooling", _rule_cooling_capacity),
)



def _category(clauses: list[dict]) -> dict:
    statuses = {clause["status"] for clause in clauses}
    status = FAIL if FAIL in statuses else UNKNOWN if UNKNOWN in statuses else PASS
    return {"status": status, "clauses": clauses}


def _legacy_validate_build(
    build: Mapping[str, Any],
    *,
    psu_headroom: float = 1.2,
    other_components_power_w: float = 100,
    compatibility_policy: str = "strict",
) -> dict:
    """Return deterministic tri-state compatibility evidence for one PC build.

    `build` may contain a `parts` mapping or component keys at the top level.
    Each component may contain specifications directly, under `specs`, or under
    `features`. Unknown data never passes a compatibility check.
    """
    if not isinstance(build, Mapping):
        raise TypeError("build must be a mapping")
    if compatibility_policy not in {"strict", "exploratory"}:
        raise ValueError("compatibility_policy must be 'strict' or 'exploratory'")
    if _number(psu_headroom) is None or psu_headroom < 1:
        raise ValueError("psu_headroom must be a finite number of at least 1")
    if _number(other_components_power_w, allow_zero=True) is None:
        raise ValueError("other_components_power_w must be finite and nonnegative")

    parts = {name: _part(build, name) for name in REQUIRED_PARTS}
    cpu, gpu, motherboard, ram, ssd, psu, case, cooler = (
        parts[name] for name in REQUIRED_PARTS
    )
    warnings = []

    socket_checks = [
        _equal_clause(
            "socket.cpu_motherboard",
            cpu.get("socket"),
            "CPU.socket",
            motherboard.get("socket"),
            "Motherboard.socket",
            "CPU and motherboard sockets",
        ),
        _cpu_support_clause(cpu, motherboard),
    ]
    # A CPU appearing on a support list does not establish the BIOS installed
    # in a particular retail motherboard. Do not compare vendor-specific BIOS
    # labels lexicographically; accept an explicit human/retailer verification.
    bios_confirmed = motherboard.get("bios_cpu_support_confirmed")
    verified_model = _token(motherboard.get("bios_verified_cpu_model"))
    selected_model = _token(cpu.get("model"))
    bios_for_selected_cpu = (
        verified_model is not None and verified_model == selected_model
    )
    if bios_for_selected_cpu and bios_confirmed is False:
        socket_checks.append(
            _clause(
                "socket.bios",
                FAIL,
                "The installed BIOS is not compatible with this CPU.",
            )
        )
    elif not bios_for_selected_cpu or bios_confirmed is not True:
        warnings.append(
            "Installed motherboard BIOS support for the selected CPU is not verified."
        )

    memory_checks = [
        _member_clause(
            "memory.ram_type",
            ram.get("memory_type"),
            "RAM.memory_type",
            motherboard.get("memory_types"),
            "Motherboard.memory_types",
            "RAM memory type",
        )
    ]
    if "max_memory_gb" in motherboard or "capacity_gb" in ram:
        memory_checks.append(
            _maximum_clause(
                "memory.capacity",
                ram.get("capacity_gb"),
                "RAM.capacity_gb",
                motherboard.get("max_memory_gb"),
                "Motherboard.max_memory_gb",
                "Installed RAM capacity",
            )
        )
    memory_checks.append(
        _maximum_clause(
            "memory.module_count",
            ram.get("module_count"),
            "RAM.module_count",
            motherboard.get("memory_slots"),
            "Motherboard.memory_slots",
            "RAM module count",
        )
    )

    gpu_interface = _token(gpu.get("interface"))
    pcie_slots = _number(motherboard.get("pcie_x16_slots"), allow_zero=True)
    if gpu_interface is None or pcie_slots is None:
        missing = []
        if gpu_interface is None:
            missing.append("GPU.interface")
        if pcie_slots is None:
            missing.append("Motherboard.pcie_x16_slots")
        gpu_slot_check = _clause(
            "pcie.gpu_slot",
            UNKNOWN,
            "GPU slot compatibility cannot be verified.",
            missing=tuple(missing),
        )
    else:
        # A PCIe add-in GPU with an x1/x4/x8 edge connector can be installed in a
        # physical x16 slot.  The link may run with fewer lanes, but that is not an
        # electrical compatibility failure.
        gpu_slot_ok = gpu_interface.startswith("pcie") and pcie_slots >= 1
        gpu_slot_check = _clause(
            "pcie.gpu_slot",
            PASS if gpu_slot_ok else FAIL,
            "A compatible PCIe x16 slot is available."
            if gpu_slot_ok
            else "A compatible PCIe x16 slot is not available.",
            evidence={
                "GPU.interface": gpu_interface,
                "Motherboard.pcie_x16_slots": pcie_slots,
            },
        )
    pcie_checks = [
        gpu_slot_check,
        _member_clause(
            "pcie.storage_interface",
            ssd.get("interface"),
            "SSD.interface",
            motherboard.get("storage_interfaces"),
            "Motherboard.storage_interfaces",
            "SSD interface",
        ),
    ]
    gpu_generation = _number(gpu.get("pcie_generation"))
    board_generation = _number(motherboard.get("pcie_generation"))
    if (
        gpu_generation is not None
        and board_generation is not None
        and gpu_generation > board_generation
    ):
        warnings.append(
            "The GPU PCIe generation is newer than the motherboard generation; "
            "it may operate at a lower link speed even when electrically compatible."
        )

    case_checks = [
        _member_clause(
            "case_fit.motherboard",
            motherboard.get("form_factor"),
            "Motherboard.form_factor",
            case.get("motherboard_form_factors"),
            "Case.motherboard_form_factors",
            "Motherboard form factor",
        ),
        _maximum_clause(
            "case_fit.gpu_length",
            gpu.get("length_mm"),
            "GPU.length_mm",
            case.get("max_gpu_length_mm"),
            "Case.max_gpu_length_mm",
            "GPU length",
        ),
        _maximum_clause(
            "case_fit.gpu_slots",
            gpu.get("slots"),
            "GPU.slots",
            case.get("max_gpu_slots"),
            "Case.max_gpu_slots",
            "GPU slot thickness",
        ),
        _member_clause(
            "case_fit.psu_form_factor",
            psu.get("form_factor"),
            "PSU.form_factor",
            case.get("psu_form_factors"),
            "Case.psu_form_factors",
            "PSU form factor",
        ),
    ]
    psu_length = _number(psu.get("length_mm"))
    max_psu_length = _number(case.get("max_psu_length_mm"))
    if psu_length is not None and max_psu_length is not None:
        case_checks.append(
            _maximum_clause(
                "case_fit.psu_length",
                psu_length,
                "PSU.length_mm",
                max_psu_length,
                "Case.max_psu_length_mm",
                "PSU length",
            )
        )
    else:
        warnings.append("PSU length and case clearance could not both be verified.")
    if case.get("psu_length_clearance_conditional") is True:
        warnings.append(
            "PSU and GPU clearance depend on the case installation layout; verify the manufacturer's guidance."
        )
    gpu_height = _number(gpu.get("height_mm"))
    cable_clearance = _number(gpu.get("power_cable_clearance_mm"), allow_zero=True)
    max_gpu_height = _number(case.get("max_gpu_height_mm"))
    if (
        gpu_height is not None
        and cable_clearance is not None
        and max_gpu_height is not None
    ):
        case_checks.append(
            _maximum_clause(
                "case_fit.gpu_cable_clearance",
                gpu_height + cable_clearance,
                "GPU.height_plus_cable_mm",
                max_gpu_height,
                "Case.max_gpu_height_mm",
                "GPU and power cable clearance",
            )
        )
    else:
        warnings.append("GPU power cable bend clearance could not be verified.")

    power_check, power_warnings = _power_clause(
        build,
        cpu,
        gpu,
        psu,
        float(psu_headroom),
        float(other_components_power_w),
    )
    warnings.extend(power_warnings)
    psu_checks = [power_check, _connector_clause(gpu, motherboard, psu)]

    cooling_checks = [
        _member_clause(
            "cooling.socket",
            cpu.get("socket"),
            "CPU.socket",
            cooler.get("supported_sockets"),
            "Cooler.supported_sockets",
            "Cooler socket",
        ),
        _maximum_clause(
            "cooling.height",
            cooler.get("height_mm"),
            "Cooler.height_mm",
            case.get("max_cooler_height_mm"),
            "Case.max_cooler_height_mm",
            "Cooler height",
        ),
    ]
    cooler_capacity = _number(cooler.get("cooling_capacity_w"))
    cpu_tdp = _number(cpu.get("tdp_w"))
    warnings.append(
        "SSD physical dimensions and heatsink clearance are not checked; verify motherboard M.2 fit and clearance."
    )
    if cooler_capacity is not None and cpu_tdp is not None:
        warnings.append(
            "Cooler thermal ratings are not standardized; verify sustained temperatures for this specific CPU and case."
        )
        thermal_check = _minimum_clause(
                "cooling.capacity",
                cooler_capacity,
                "Cooler.cooling_capacity_w",
                cpu_tdp,
                "CPU.tdp_w",
                "Cooler capacity",
            )
        if compatibility_policy == "exploratory" and thermal_check["status"] == FAIL:
            warnings.append(
                "The listed cooler rating is below CPU TDP, but ratings are not standardized; thermal suitability requires manual review."
            )
            thermal_check = _clause(
                "cooling.capacity", UNKNOWN,
                "The listed cooler rating is below CPU TDP; sustained cooling is unverified.",
                missing=("Cooler.sustained_thermal_performance",),
                evidence=thermal_check["evidence"],
            )
        cooling_checks.append(thermal_check)
    else:
        # Cooler TDP ratings are not standardized and many manufacturers do not
        # publish one.  Socket and physical clearance remain hard gates; absent
        # thermal ratings are explicitly reported as a warning instead of making
        # every such build permanently UNVERIFIED.
        missing_capacity = []
        if cooler_capacity is None:
            missing_capacity.append("Cooler.cooling_capacity_w")
        if cpu_tdp is None:
            missing_capacity.append("CPU.tdp_w")
        warnings.append(
            "Cooler thermal capacity could not be compared because a standardized "
            "rating was not available; verify sustained temperatures for this CPU."
        )
        cooling_checks.append(
            _clause(
                "cooling.capacity",
                PASS,
                "Thermal capacity is advisory; socket and clearance were checked.",
                evidence={"advisory_missing_fields": missing_capacity},
            )
        )

    checks = {
        "socket": _category(socket_checks),
        "memory": _category(memory_checks),
        "pcie": _category(pcie_checks),
        "case_fit": _category(case_checks),
        "psu": _category(psu_checks),
        "cooling": _category(cooling_checks),
    }
    compatibility = {
        name: True
        if checks[name]["status"] == PASS
        else False
        if checks[name]["status"] == FAIL
        else None
        for name in CHECK_KEYS
    }
    all_clauses = [clause for check in checks.values() for clause in check["clauses"]]
    failures = [clause["id"] for clause in all_clauses if clause["status"] == FAIL]
    missing_fields = sorted(
        {
            field
            for clause in all_clauses
            for field in clause["missing_fields"]
            if clause["status"] == UNKNOWN
        }
    )
    has_unknown = any(clause["status"] == UNKNOWN for clause in all_clauses)
    status = "INCOMPATIBLE" if failures else "UNVERIFIED" if has_unknown else "COMPATIBLE"
    core_missing = [name for name in REQUIRED_PARTS if not parts[name]]
    for path, value in (
        ("CPU.model", _token(cpu.get("model"))),
        ("CPU.socket", _token(cpu.get("socket"))),
        ("Motherboard.socket", _token(motherboard.get("socket"))),
        ("Motherboard.memory_types", _tokens(motherboard.get("memory_types"))),
        ("RAM.memory_type", _token(ram.get("memory_type"))),
        ("PSU.wattage", _number(psu.get("wattage"))),
        ("Cooler.supported_sockets", _tokens(cooler.get("supported_sockets"))),
        ("Case.motherboard_form_factors", _tokens(case.get("motherboard_form_factors"))),
    ):
        if value is None:
            core_missing.append(path)
    conditional_allowed = (
        compatibility_policy == "exploratory" and status == "UNVERIFIED" and not core_missing
    )
    admissible = status == "COMPATIBLE" or conditional_allowed
    return {
        "status": status,
        "is_compatible": status == "COMPATIBLE",
        "ready_for_ea": admissible,
        "admissible": admissible,
        "conditional_allowed": conditional_allowed,
        "core_missing_fields": core_missing,
        "compatibility_policy": compatibility_policy,
        "compatibility": compatibility,
        "checks": checks,
        "failures": failures,
        "missing_fields": missing_fields,
        "warnings": warnings,
        "policy": {
            "unknown_is_compatible": False,
            "compatibility_policy": compatibility_policy,
            "psu_headroom": float(psu_headroom),
            "other_components_power_w": float(other_components_power_w),
        },
    }


def validate_build(
    build: Mapping[str, Any],
    *,
    psu_headroom: float = 1.2,
    other_components_power_w: float = 100,
    compatibility_policy: str = "strict",
) -> dict:
    """Evaluate a build by executing the registered compatibility rules.

    Each rule returns a tri-state clause. Missing specifications remain
    ``UNKNOWN`` and therefore cannot silently become an EA-ready build.
    ``exploratory`` is retained as an explicit label for callers, but it does
    not convert unknown compatibility into a verified pass.
    """
    if not isinstance(build, Mapping):
        raise TypeError("build must be a mapping")
    if compatibility_policy not in {"strict", "exploratory"}:
        raise ValueError("compatibility_policy must be 'strict' or 'exploratory'")
    if _number(psu_headroom) is None or psu_headroom < 1:
        raise ValueError("psu_headroom must be a finite number of at least 1")
    if _number(other_components_power_w, allow_zero=True) is None:
        raise ValueError("other_components_power_w must be finite and nonnegative")

    parts = {name: _part(build, name) for name in REQUIRED_PARTS}
    context = RuleContext(
        build=build,
        parts=parts,
        compatibility_policy=compatibility_policy,
        psu_headroom=float(psu_headroom),
        other_components_power_w=float(other_components_power_w),
    )
    warnings: list[str] = []
    clauses_by_category: dict[str, list[dict]] = {name: [] for name in CHECK_KEYS}

    # Advisory/context checks are kept separate because they become gating
    # clauses only when both physical measurements are present.
    cpu, gpu, motherboard, psu, case = (
        parts["CPU"], parts["GPU"], parts["Motherboard"], parts["PSU"], parts["Case"]
    )
    bios_confirmed = motherboard.get("bios_cpu_support_confirmed")
    verified_model = _token(motherboard.get("bios_verified_cpu_model"))
    selected_model = _token(cpu.get("model"))
    bios_for_selected_cpu = (
        verified_model is not None and verified_model == selected_model
    )
    if bios_for_selected_cpu and bios_confirmed is False:
        clauses_by_category["socket"].append(
            _clause("socket.bios", FAIL, "The installed BIOS is not compatible with this CPU.")
        )
    elif not bios_for_selected_cpu or bios_confirmed is not True:
        warnings.append("Installed motherboard BIOS support for the selected CPU is not verified.")

    gpu_generation = _number(gpu.get("pcie_generation"))
    board_generation = _number(motherboard.get("pcie_generation"))
    if gpu_generation is not None and board_generation is not None and gpu_generation > board_generation:
        warnings.append(
            "The GPU PCIe generation is newer than the motherboard generation; "
            "it may operate at a lower link speed even when electrically compatible."
        )

    psu_length = _number(psu.get("length_mm"))
    max_psu_length = _number(case.get("max_psu_length_mm"))
    if psu_length is not None and max_psu_length is not None:
        clauses_by_category["case_fit"].append(
            _maximum_clause(
                "case_fit.psu_length", psu_length, "PSU.length_mm", max_psu_length,
                "Case.max_psu_length_mm", "PSU length"
            )
        )
    else:
        warnings.append("PSU length and case clearance could not both be verified.")
    if case.get("psu_length_clearance_conditional") is True:
        warnings.append(
            "PSU and GPU clearance depend on the case installation layout; verify the manufacturer's guidance."
        )

    gpu_height = _number(gpu.get("height_mm"))
    cable_clearance = _number(gpu.get("power_cable_clearance_mm"), allow_zero=True)
    max_gpu_height = _number(case.get("max_gpu_height_mm"))
    if gpu_height is not None and cable_clearance is not None and max_gpu_height is not None:
        clauses_by_category["case_fit"].append(
            _maximum_clause(
                "case_fit.gpu_cable_clearance", gpu_height + cable_clearance,
                "GPU.height_plus_cable_mm", max_gpu_height, "Case.max_gpu_height_mm",
                "GPU and power cable clearance"
            )
        )
    else:
        warnings.append("GPU power cable bend clearance could not be verified.")
    warnings.append(
        "SSD physical dimensions and heatsink clearance are not checked; verify motherboard M.2 fit and clearance."
    )

    for rule in COMPATIBILITY_RULES:
        result = rule.evaluate(context)
        warnings.extend(result.warnings)
        if result.clause is not None:
            clauses_by_category[rule.category].append(result.clause)

    checks = {name: _category(clauses_by_category[name]) for name in CHECK_KEYS}
    compatibility = {
        name: True if checks[name]["status"] == PASS
        else False if checks[name]["status"] == FAIL
        else None
        for name in CHECK_KEYS
    }
    all_clauses = [clause for check in checks.values() for clause in check["clauses"]]
    failures = [clause["id"] for clause in all_clauses if clause["status"] == FAIL]
    candidate_quality: dict[str, dict] = {}
    candidate_failures: list[str] = []
    candidate_pair_quality: dict = {"status": "COMPATIBLE", "failures": [], "clauses": [], "rule_count": len(CANDIDATE_PAIR_RULES)}
    candidate_pair_failures: list[str] = []
    metadata = build.get("candidate_metadata")
    if isinstance(metadata, Mapping):
        for component, candidate in metadata.items():
            if not isinstance(candidate, Mapping):
                continue
            quality = validate_candidate(candidate)
            candidate_quality[str(component)] = quality
            for clause in quality["clauses"]:
                if clause["status"] == FAIL:
                    candidate_failures.append(
                        f"candidate.{component}.{clause['id']}"
                    )
        candidate_pair_quality = validate_candidate_pairs(metadata)
        candidate_pair_failures = [
            f"candidate_pair.{clause['id']}"
            for clause in candidate_pair_quality["clauses"]
            if clause["status"] == FAIL
        ]
        candidate_failures.extend(candidate_pair_failures)
    failures.extend(candidate_failures)
    missing_fields = sorted({
        field
        for clause in all_clauses
        for field in clause["missing_fields"]
        if clause["status"] == UNKNOWN
    })
    status = "INCOMPATIBLE" if failures else "UNVERIFIED" if missing_fields else "COMPATIBLE"
    core_missing = [name for name in REQUIRED_PARTS if not parts[name]]
    conditional_allowed = (
        compatibility_policy == "exploratory" and status == "UNVERIFIED" and not core_missing
    )
    admissible = status == "COMPATIBLE" or conditional_allowed
    return {
        "status": status,
        "is_compatible": status == "COMPATIBLE",
        "ready_for_ea": admissible,
        "admissible": admissible,
        "conditional_allowed": conditional_allowed,
        "core_missing_fields": core_missing,
        "compatibility_policy": compatibility_policy,
        "compatibility": compatibility,
        "checks": checks,
        "failures": failures,
        "candidate_quality": candidate_quality,
        "candidate_pair_quality": candidate_pair_quality,
        "candidate_failures": candidate_failures,
        "candidate_pair_failures": candidate_pair_failures,
        "missing_fields": missing_fields,
        "warnings": warnings,
        "policy": {
            "unknown_is_compatible": False,
            "compatibility_policy": compatibility_policy,
            "psu_headroom": float(psu_headroom),
            "other_components_power_w": float(other_components_power_w),
            "rule_count": len(COMPATIBILITY_RULES),
            "candidate_rule_count": len(CANDIDATE_RULES),
            "candidate_pair_rule_count": len(CANDIDATE_PAIR_RULES),
        },
    }
