from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

NUMERIC = [
    "host_cpu_cores",
    "host_cpu_threads",
    "selected_cpu_cores",
    "selected_cpu_threads",
    "gpu_count",
    "cpu_selected",
    "gpu_fp32_tflops",
    "gpu_bandwidth_gb_s",
    "gpu_vram_min_gb",
    "gpu_power_w",
    "gpu_cuda_cores",
    "gpu_rt_cores",
]
FIELDS = [
    "submission_id",
    "measurement_id",
    "selected_hardware",
    "device_kind",
    "backend",
    "os",
    "blender_version",
    "scene_name",
    "suite_id",
    "context_verified",
    "metric",
    "target",
    "created_at",
    "gpu_specs_known",
    *NUMERIC,
]


def canonical(name: str) -> str:
    s = str(name).casefold().replace("™", "").replace("®", "")
    s = re.sub(r"\((tm|r)\)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.removeprefix("nvidia ")


def positive(x, zero_ok=False):
    try:
        if x is None or isinstance(x, bool):
            return None
        value = float(x)
        return (
            value
            if math.isfinite(value) and (value >= 0 if zero_ok else value > 0)
            else None
        )
    except (TypeError, ValueError):
        return None


def short_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


@contextmanager
def open_records(path: Path):
    """Yield JSONL lines without unpacking the ~GB-size JSONL member to disk."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.endswith(".jsonl")]
            if len(members) != 1:
                raise ValueError(f"Expected one JSONL archive member, found {members}")
            with archive.open(members[0]) as stream:
                yield stream
    elif path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rb") as stream:
            yield stream
    elif path.suffix == ".jsonl":
        with path.open("rb") as stream:
            yield stream
    else:
        raise ValueError("Supported input formats: .zip, .jsonl, .jsonl.gz")


def scene_records(record):
    data = record.get("data")
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("scenes"), list):
            result = []
            for item in data["scenes"]:
                if not isinstance(item, dict):
                    continue
                s = {k: v for k, v in data.items() if k != "scenes"}
                s["scene"] = {
                    "label": item.get("name"),
                    "checksum": item.get("checksum"),
                }
                s["stats"] = item.get("stats", {})
                result.append(s)
            return result
        return [data] if isinstance(data.get("stats"), dict) else []
    return []


def read_gpu_specs(filename: Path | None):
    """Optional exact-reference GPU catalog, e.g. v3's gpu_specs_expanded.csv."""
    if filename is None:
        return {}
    result = {}
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = canonical(row.get("device_name", ""))
            if not key or key in result:
                raise ValueError(f"Empty or duplicate GPU identity: {key!r}")
            result[key] = row
    return result


def selected_devices(block):
    info = block.get("device_info") or {}
    backend = str(info.get("device_type") or "UNKNOWN").upper()
    entries = info.get("compute_devices") or []
    if not isinstance(entries, list):
        return [], backend
    devices, seen_cpu = [], set()
    for item in entries:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        name = canonical(item["name"])
        kind = str(item.get("type") or backend).upper()
        if kind == "CPU":
            if name in seen_cpu:
                continue
            seen_cpu.add(name)
        devices.append({"name": name, "kind": kind})
    return devices, backend


def numeric_features(block, devices, specs):
    sysinfo = block.get("system_info") or {}
    info = block.get("device_info") or {}
    gpu = [d for d in devices if d["kind"] != "CPU"]
    cpu = [d for d in devices if d["kind"] == "CPU"]
    values = {name: None for name in NUMERIC}
    values.update(
        host_cpu_cores=positive(sysinfo.get("num_cpu_cores")),
        host_cpu_threads=positive(sysinfo.get("num_cpu_threads")),
        selected_cpu_cores=positive(sysinfo.get("num_cpu_cores")) if cpu else None,
        selected_cpu_threads=positive(info.get("num_cpu_threads")) if cpu else None,
        gpu_count=len(gpu),
        cpu_selected=int(bool(cpu)),
    )
    specs_found = bool(gpu) and all(d["name"] in specs for d in gpu)
    if specs_found:
        sr = [specs[d["name"]] for d in gpu]
        mapping = {
            "gpu_fp32_tflops": "nominal_fp32_tflops",
            "gpu_bandwidth_gb_s": "memory_bandwidth_gb_s",
            "gpu_power_w": "reference_graphics_power_w",
            "gpu_cuda_cores": "cuda_cores",
            "gpu_rt_cores": "rt_cores",
        }
        for dest, source in mapping.items():
            vals = [positive(r.get(source), zero_ok=(source == "rt_cores")) for r in sr]
            if all(v is not None for v in vals):
                values[dest] = sum(vals)
        vrams = [positive(r.get("vram_gb")) for r in sr]
        if all(v is not None for v in vrams):
            values["gpu_vram_min_gb"] = min(vrams)
    return values, specs_found


def one_scene(record, block, gpu_specs):
    stats = block.get("stats") or {}
    if not isinstance(stats, dict):
        return None, "bad_stats"
    if str(stats.get("result", "OK")).upper() not in {"OK", "SUCCESS", "COMPLETED"}:
        return None, "failed_scene"
    if "samples_per_minute" in stats:
        metric = "samples_per_minute"
        target = positive(stats.get("samples_per_minute"))
    else:
        metric = "render_time_seconds"
        target = positive(stats.get("render_time_no_sync"))
    if target is None:
        return None, "missing_or_invalid_target"
    devices, backend = selected_devices(block)
    if not devices:
        return None, "no_selected_device"
    scene = block.get("scene") or {}
    ver = block.get("blender_version") or {}
    script = block.get("benchmark_script") or {}
    scene_name = str(scene.get("label") or scene.get("name") or "").strip()
    blender_version = str(ver.get("version") or ver.get("label") or "").strip()
    if not scene_name or not blender_version:
        return None, "no_scene_or_version"
    scene_hash = str(scene.get("checksum") or "")
    script_hash = str(script.get("checksum") or "")
    suite_id = (
        short_hash([scene_name, scene_hash, script_hash])
        if scene_hash and script_hash
        else "UNVERIFIED"
    )
    cpu_count = sum(d["kind"] == "CPU" for d in devices)
    gpu_count = len(devices) - cpu_count
    kind = "MIXED" if cpu_count and gpu_count else "CPU" if cpu_count else "GPU"
    numerics, known_specs = numeric_features(block, devices, gpu_specs)
    identity = sorted(f"{d['kind']}:{d['name']}" for d in devices)
    row = dict(
        submission_id=str(record.get("id") or ""),
        measurement_id=short_hash(block),
        selected_hardware=json.dumps(identity, ensure_ascii=False),
        device_kind=kind,
        backend=backend,
        os=str((block.get("system_info") or {}).get("system") or "UNKNOWN"),
        blender_version=blender_version,
        scene_name=scene_name,
        suite_id=suite_id,
        context_verified=int(suite_id != "UNVERIFIED"),
        metric=metric,
        target=target,
        created_at=str(record.get("created_at") or block.get("timestamp") or ""),
        gpu_specs_known=int(known_specs),
        **numerics,
    )
    return row, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gpu-specs", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-records", type=int, default=0, help="Only for quick smoke tests"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "scenes.csv.gz"
    if output.exists():
        raise FileExistsError(output)
    specs = read_gpu_specs(args.gpu_specs)
    counts = Counter()
    seen = set()
    unsorted = args.out / "scenes_unsorted.csv.gz"
    with gzip.open(unsorted, "wt", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS)
        writer.writeheader()
        with open_records(args.input) as input_stream:
            for index, line in enumerate(input_stream, start=1):
                if args.max_records and index > args.max_records:
                    break
                if not line.strip():
                    continue
                record = json.loads(line)
                counts["submissions"] += 1
                blocks = scene_records(record)
                counts["scene_entries"] += len(blocks)
                for block in blocks:
                    row, reason = one_scene(record, block, specs)
                    if row is None:
                        counts[reason] += 1
                        continue
                    if row["measurement_id"] in seen:
                        counts["duplicate_scene"] += 1
                        continue
                    seen.add(row["measurement_id"])
                    writer.writerow(row)
                    counts["retained"] += 1
                    counts[f"metric:{row['metric']}"] += 1
                    counts[f"kind:{row['device_kind']}"] += 1
                if index % 100000 == 0:
                    print(
                        f"Processed {index:,} submissions; "
                        f"kept {counts['retained']:,} scenes",
                        flush=True,
                    )
    data = pd.read_csv(unsorted, dtype=str, keep_default_na=False)
    data = data.sort_values(
        [
            "metric",
            "blender_version",
            "device_kind",
            "backend",
            "scene_name",
            "created_at",
        ],
        kind="stable",
    )
    data.to_csv(output, index=False, compression="gzip")
    del data
    unsorted.unlink()
    (args.out / "audit.json").write_text(
        json.dumps(counts, indent=2, ensure_ascii=False)
    )
    print("Saved:", output)
    print("Audit:", args.out / "audit.json")


if __name__ == "__main__":
    main()
