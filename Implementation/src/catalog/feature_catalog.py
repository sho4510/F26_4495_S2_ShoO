"""Local specification candidates; titles never become performance features."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

SOURCES = {
    "CPU": ["cpu_cinebench_r23_multiScore", "blender_cpu_samples_per_minute"],
    "GPU": ["gpu_geekbench_2022", "blender_gpu_samples_per_minute"],
    "RAM": ["ram_readUncached"],
    "SSD": ["storage_ssd_diskmark"],
    "HDD": ["storage_hdd_diskmark"],
}


def normalized(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    text = re.sub(r"\b(rtx|gtx|rx|arc)(?=\d)", r"\1 ", text)
    return re.sub(r"\b(\d{3,4})(ti|super|xtx|xt|gre)\b", r"\1 \2", text)


class FeatureCatalog:
    def __init__(self, prepared: Path):
        descriptors = {
            d["name"]: d
            for d in json.loads((prepared / "task_descriptors.json").read_text())
        }
        self.records: dict[str, list[dict]] = {}
        for component, sources in SOURCES.items():
            records, seen = [], set()
            for source in sources:
                desc = descriptors[source]
                frame = pd.read_csv(prepared / f"{source}.csv.gz")
                fields = [
                    *desc["numeric"],
                    *[c for c in desc["categorical"] if c not in ("context", "os")],
                ]
                frame = frame[frame[desc["numeric"]].notna().any(axis=1)]
                # Distinct capacity variants remain distinct, never silently averaged.
                for _, row in frame[["group", *fields]].drop_duplicates().iterrows():
                    name = str(row["group"])
                    if source != sources[0] and name in seen:
                        continue
                    features = {
                        field: (
                            row[field].item()
                            if hasattr(row[field], "item")
                            else row[field]
                        )
                        for field in fields
                        if pd.notna(row[field])
                    }
                    if component == "CPU" and "threads" in features:
                        features.setdefault("benchmark_threads", features["threads"])
                    signature = json.dumps([component, name, features], sort_keys=True)
                    identifier = hashlib.sha256(signature.encode()).hexdigest()[:20]
                    aliases = {
                        normalized(name),
                        re.sub(
                            r"^(?:(?:intel|amd|nvidia|geforce|radeon)\s+)+",
                            "",
                            normalized(name),
                        ),
                    }
                    capacity = features.get(
                        "capacity_reported", features.get("capacity_gb")
                    )
                    label = (
                        f"{name} · {capacity:g} GB"
                        if capacity and component in ("RAM", "SSD", "HDD")
                        else name
                    )
                    records.append(
                        {
                            "id": identifier,
                            "component": component,
                            "name": name,
                            "label": label,
                            "features": features,
                            "source": source,
                            "verification": "LOCAL_REFERENCE_CANDIDATE",
                            "_aliases": sorted(aliases, key=len, reverse=True),
                        }
                    )
                seen.update(frame.group.astype(str))
            self.records[component] = records

    @staticmethod
    def public(record: dict) -> dict:
        return {k: v for k, v in record.items() if not k.startswith("_")}

    def search(self, component: str, query: str, limit: int = 12) -> list[dict]:
        tokens = normalized(query).split()
        matches = [
            r
            for r in self.records.get(component, [])
            if all(token in normalized(r["label"]) for token in tokens)
        ]
        return [self.public(r) for r in matches[:limit]]

    def match(self, component: str, title: str) -> dict:
        text = normalized(title)
        if component in ("CPU", "GPU", "RAM", "SSD", "HDD") and re.search(
            r"\b(?:gaming (?:pc|desktop|computer)|prebuilt|notebook|laptop computer|bundle)\b",
            text,
        ):
            return {"status": "SYSTEM_OR_BUNDLE", "candidate": None}
        matches = []
        for record in self.records.get(component, []):
            for alias in record["_aliases"]:
                match = re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text)
                if not match:
                    continue
                tail = text[match.end() :].strip()
                if component == "GPU":
                    if re.match(r"(?:ti|super|xtx|xt|gre|laptop|mobile)\b", tail):
                        continue
                    explicit_vram = re.findall(r"\b(\d+)\s*(?:gb|g)\b", text)
                    if explicit_vram and record["features"].get("vram_gb") not in {
                        float(v) for v in explicit_vram
                    }:
                        continue
                matches.append((len(alias), record))
                break
        if not matches:
            return {"status": "FEATURES_REQUIRED", "candidate": None}
        longest = max(length for length, _ in matches)
        best = {record["id"]: record for length, record in matches if length == longest}
        if len(best) != 1:
            return {"status": "AMBIGUOUS_VARIANT", "candidate": None}
        return {
            "status": "REVIEW_REFERENCE",
            "candidate": self.public(next(iter(best.values()))),
        }
