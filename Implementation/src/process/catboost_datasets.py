"""Build component-specific prediction tasks from local benchmark files.

Names identify holdout groups and join specification facts, but are never model
inputs. Other benchmark scores, rankings, prices and performance ratios are not
features. Specification matches require an unambiguous normalized model name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REFRESH = DATA / "raw/component_refresh/20261027T052243769228Z/kaggle"
ADDITIONAL = DATA / "raw/kaggle_additional/20261026T223403"
PREPARED = DATA / "processed/components_20261027"
OPENBENCHMARKING = DATA / "raw/openbenchmarking_zenodo_5535465/merge.csv"
STREAM_OFFICIAL = DATA / "raw/stream_official/stream.csv"


def canonical(value: object) -> str:
    text = re.sub(r"\((?:tm|r)\)", "", str(value).lower())
    text = text.replace("™", "").replace("®", "")
    text = re.sub(r"\s*@\s*[\d.]+\s*ghz.*$", "", text)
    text = re.sub(r"\s+\d+[- ]cores?(?: processor)?$", "", text)
    text = re.sub(r"\s+(?:cpu|processor)$", "", text)
    return re.sub(r"[\s_-]+", " ", text).strip().removeprefix("nvidia ")


def number(value: object) -> float:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def vendor(name: str) -> str:
    text = name.lower()
    for token in ("nvidia", "amd", "intel", "apple", "qualcomm", "via"):
        if token in text:
            return token
    if any(token in text for token in ("geforce", "quadro", "titan", "tesla")):
        return "nvidia"
    if "radeon" in text:
        return "amd"
    return "unknown"


def quantity(value: object, target: str) -> float:
    """Convert explicit unit-bearing GPU specs only."""
    value = str(value).strip()
    num = number(value)
    if not np.isfinite(num):
        return np.nan
    factors = {
        "gb": {"kb": 1e-6, "mb": 1e-3, "gb": 1, "tb": 1000},
        "gb_s": {"mb/s": 0.001, "gb/s": 1, "tb/s": 1000},
        "tflops": {"gflops": 0.001, "tflops": 1},
    }
    for suffix, multiplier in factors[target].items():
        if re.search(r"(?<![a-z])" + re.escape(suffix) + r"\s*$", value.lower()):
            return num * multiplier
    return np.nan


@dataclass
class Task:
    name: str
    component: str
    benchmark: str
    unit: str
    higher_is_better: bool | None
    frame: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    notes: list[str] = field(default_factory=list)

    def clean(self) -> Task:
        f = self.frame.copy()
        f["target"] = pd.to_numeric(f["target"], errors="coerce")
        f = f[np.isfinite(f.target) & f.target.gt(0) & f.group.ne("")].copy()
        for col in self.numeric:
            f[col] = pd.to_numeric(f[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
        for col in self.categorical:
            f[col] = f[col].fillna("unknown").astype(str)
        self.frame = f.reset_index(drop=True)
        return self


CPU_NUM = [
    "cores",
    "threads",
    "base_mhz",
    "boost_mhz",
    "cache_l2_kb",
    "cache_l3_kb",
    "cache_unspecified_kb",
    "tdp_w",
    "process_nm",
]
GPU_NUM = [
    "fp32_tflops",
    "bandwidth_gbs",
    "vram_gb",
    "shaders",
    "rt_cores",
    "tensor_cores",
    "gpu_clock_mhz",
    "tdp_w",
]


def cpu_specs() -> dict[str, dict]:
    base = ADDITIONAL / "fiftin__intel-and-amd-processors/extracted"
    facts: dict[str, list[dict]] = {}
    for filename in (
        "intel_ark_processors.csv",
        "intel_processors.csv",
        "amd_processors.csv",
    ):
        for row in pd.read_csv(base / filename).fillna("").to_dict("records"):
            item = {
                "cores": number(row.get("cores")),
                "threads": number(row.get("threads")),
                "base_mhz": number(row.get("base_frequency")),
                "boost_mhz": number(row.get("turbo_frequency")),
                "cache_l2_kb": number(row.get("cache_l2")),
                "cache_l3_kb": number(row.get("cache_l3")),
                "cache_unspecified_kb": number(row.get("cache_size")),
                "tdp_w": number(row.get("tdp")),
                "process_nm": number(row.get("lithography")),
            }
            for identity in (row["name"], row.get("fullname", "")):
                if identity:
                    facts.setdefault(canonical(identity), []).append(item)
    resolved = {}
    for name, rows in facts.items():
        merged = {}
        for col in CPU_NUM:
            values = {r[col] for r in rows if np.isfinite(r[col])}
            merged[col] = next(iter(values)) if len(values) == 1 else np.nan
        resolved[name] = merged
    return resolved


def gpu_specs() -> dict[str, dict]:
    path = (
        ADDITIONAL
        / "ellimaaac__gpus-specs-from-1986-to-2026/extracted/gpu_1986-2026.csv"
    )
    facts: dict[str, list[dict]] = {}
    for r in pd.read_csv(path).fillna("").to_dict("records"):
        item = {
            "fp32_tflops": quantity(
                r["Theoretical Performance__FP32 (float)"], "tflops"
            ),
            "bandwidth_gbs": quantity(r["Memory__Bandwidth"], "gb_s"),
            "vram_gb": quantity(r["Memory__Memory Size"], "gb"),
            "shaders": number(r["Render Config__Shading Units"]),
            "rt_cores": number(r["Render Config__RT Cores"]),
            "tensor_cores": number(r["Render Config__Tensor Cores"]),
            "gpu_clock_mhz": number(
                r["Clock Speeds__Boost Clock"] or r["Clock Speeds__GPU Clock"]
            ),
            "tdp_w": number(r["Board Design__TDP"]),
            "architecture_group": str(r["Graphics Processor__Architecture"]),
            "spec_source": "kaggle_reference_unverified",
        }
        facts.setdefault(canonical(r["Name"]), []).append(item)
    resolved = {}
    for name, rows in facts.items():
        if len(rows) == 1:
            resolved[name] = rows[0]
    seed = pd.read_csv(DATA / "raw/gpu_reference_specs_v3.csv").fillna("")
    for r in seed.to_dict("records"):
        name = canonical(r["device_name"])
        item = dict(resolved.get(name, {}))
        for dst, src in {
            "fp32_tflops": "nominal_fp32_tflops",
            "bandwidth_gbs": "memory_bandwidth_gb_s",
            "vram_gb": "vram_gb",
            "shaders": "cuda_cores",
            "rt_cores": "rt_cores",
            "tdp_w": "reference_graphics_power_w",
        }.items():
            value = number(r.get(src))
            if np.isfinite(value):
                item[dst] = value
        item["architecture_group"] = r.get("architecture") or item.get(
            "architecture_group", "unknown"
        )
        item["spec_source"] = "existing_seed_catalog"
        resolved[name] = item
    return resolved


def enrich(names: pd.Series, specs: dict[str, dict], cols: list[str]) -> pd.DataFrame:
    rows = [
        {**dict.fromkeys(cols, np.nan), **specs.get(canonical(name), {})}
        for name in names
    ]
    return pd.DataFrame(rows, index=names.index)


def kaggle_tasks(cpus: dict, gpus: dict) -> list[Task]:
    tasks = []
    root = REFRESH / "alanjo__cpu-benchmarks/extracted"
    f = pd.read_csv(root / "CPU_benchmark_v4.csv")
    f["group"] = f.cpuName.map(canonical)
    x = enrich(f.cpuName, cpus, CPU_NUM)
    x["cores"] = pd.to_numeric(f.cores, errors="coerce").combine_first(x.cores)
    x["tdp_w"] = pd.to_numeric(f.TDP, errors="coerce").combine_first(x.tdp_w)
    x["group"] = f.group
    x["vendor"] = f.cpuName.map(vendor)
    x["segment"] = f.category
    x["context"] = "PassMark snapshot 2022; version unspecified"
    for target in ("cpuMark", "threadMark"):
        df = x.copy()
        df["target"] = f[target]
        tasks.append(
            Task(
                f"cpu_passmark_{target}",
                "CPU",
                "PassMark",
                "points",
                True,
                df,
                CPU_NUM,
                ["vendor", "segment", "context"],
                ["2022 aggregate; benchmark version unavailable."],
            )
        )
    f = pd.read_csv(root / "CPU_r23_v2.csv")
    names = f.manufacturer + " " + f.cpuName
    x = enrich(names, cpus, CPU_NUM)
    for dst, src, multiplier in (
        ("cores", "cores", 1),
        ("threads", "threads", 1),
        ("base_mhz", "baseClock", 1000),
        ("boost_mhz", "turboClock", 1000),
    ):
        x[dst] = pd.to_numeric(f[src], errors="coerce") * multiplier
    x["group"] = names.map(canonical)
    x["vendor"] = names.map(vendor)
    x["segment"] = f.type
    x["context"] = "Cinebench R23"
    valid = x.threads.le(x.cores * 2) & x.threads.ge(x.cores)
    for target in ("singleScore", "multiScore"):
        df = x.copy()
        df["target"] = f[target]
        tasks.append(
            Task(
                f"cpu_cinebench_r23_{target}",
                "CPU",
                "Cinebench R23",
                "points",
                True,
                df[valid],
                CPU_NUM,
                ["vendor", "segment", "context"],
                [
                    f"Excluded {int((~valid).sum())} rows with inconsistent cores/threads."
                ],
            )
        )
    f = pd.read_csv(REFRESH / "alanjo__gpu-benchmarks/extracted/GPU_benchmarks_v7.csv")
    x = enrich(f.gpuName, gpus, GPU_NUM)
    x["tdp_w"] = pd.to_numeric(f.TDP, errors="coerce").combine_first(x.tdp_w)
    x["group"] = f.gpuName.map(canonical)
    x["vendor"] = f.gpuName.map(vendor)
    x["context"] = "PassMark GPU 2022; version unspecified"
    for target in ("G3Dmark", "G2Dmark"):
        df = x.copy()
        df["target"] = f[target]
        tasks.append(
            Task(
                f"gpu_passmark_{target}",
                "GPU",
                "PassMark GPU",
                "points",
                True,
                df,
                GPU_NUM,
                ["vendor", "context"],
                [
                    "2022 aggregate; benchmark version unavailable. Missing specifications stay missing."
                ],
            )
        )
    for filename, suffix in (
        ("GPU_scores_graphicsAPIs.csv", "2022"),
        ("GPU_scores_graphics_API_v2_noCUDA.csv", "2024_unverified_version"),
    ):
        f = pd.read_csv(
            REFRESH
            / "alanjo__gpu-scores-with-cuda-metal-opencl-vulkan/extracted"
            / filename
        )
        names = f.Device
        x = enrich(names, gpus, GPU_NUM)
        x["group"] = names.map(canonical)
        x["vendor"] = names.map(vendor)
        frames = []
        for backend in ("CUDA", "Metal", "OpenCL", "Vulkan"):
            if backend in f:
                part = x.copy()
                part["target"] = f[backend]
                part["context"] = backend
                frames.append(part)
        tasks.append(
            Task(
                f"gpu_geekbench_{suffix}",
                "GPU",
                "Geekbench GPU snapshot " + suffix,
                "points",
                True,
                pd.concat(frames, ignore_index=True),
                GPU_NUM,
                ["vendor", "context"],
                [
                    "API scores modeled conditionally; snapshots kept separate. 2024 benchmark major version remains unverified."
                ],
            )
        )
    return [task.clean() for task in tasks]


def ram_tasks() -> list[Task]:
    f = pd.read_csv(
        REFRESH
        / "alanjo__ddr2ddr3ddr4ddr5-ram-benchmarks/extracted/RAM_Benchmarks_megalist.csv"
    )
    x = pd.DataFrame(index=f.index)
    x["group"] = f.memoryName.map(canonical)
    x["generation"] = f.gen
    x["capacity_gb"] = f.memoryName.str.extract(
        r"(\d+(?:\.\d+)?)\s*GB\b", expand=False
    ).astype(float)
    mb = pd.to_numeric(
        f.memoryName.str.extract(r"(\d+(?:\.\d+)?)\s*MB\b", expand=False),
        errors="coerce",
    )
    x["capacity_gb"] = x.capacity_gb.fillna(mb / 1024)
    # Only explicit rate patterns in names are used; opaque model IDs are not inputs.
    rate = f.memoryName.str.extract(
        r"(?:DDR[2345][- ]|F[345]-|UD[345]-)([2-9]\d{3})(?=\D|$)", expand=False
    )
    x["explicit_rate_mt_s"] = pd.to_numeric(rate, errors="coerce")
    x["vendor"] = f.memoryName.str.split().str[0].str.lower()
    x["context"] = "2022 aggregate; host platform unavailable"
    tasks = []
    for metric in ("latency", "readUncached", "write"):
        part = x.copy()
        part["target"] = f[metric]
        tasks.append(
            Task(
                f"ram_{metric}",
                "RAM",
                "PassMark memory snapshot",
                "source_native_unverified",
                metric != "latency",
                part,
                ["capacity_gb", "explicit_rate_mt_s"],
                ["generation", "vendor", "context"],
                [
                    "Native target units unverified; do not label predictions ns/MB/s. CPU/channel/timings are missing. No other performance target is an input."
                ],
            ).clean()
        )
    return tasks


def storage_tasks() -> list[Task]:
    f = pd.read_csv(
        REFRESH / "alanjo__ssd-and-hdd-benchmarks/extracted/SSD_HDD_benchmarks_v9.csv"
    )
    x = pd.DataFrame(index=f.index)
    # The same model (including spelling variants with/without NVMe) stays in one group.
    x["group"] = f.driveName.map(
        lambda n: canonical(re.sub(r"\bnvme\b", "", str(n), flags=re.IGNORECASE))
    )
    x["capacity_reported"] = f.diskCapacity
    x["interface_hint"] = np.where(
        f.driveName.str.contains(r"\bnvme\b", case=False),
        "NVMe",
        np.where(f.driveName.str.contains(r"\bsata\b", case=False), "SATA", "unknown"),
    )
    x["explicit_pcie_generation"] = pd.to_numeric(
        f.driveName.str.extract(r"Gen\s*([345])\b", flags=re.IGNORECASE, expand=False),
        errors="coerce",
    )
    x["vendor"] = (
        f.driveName.str.replace(r"^\s*NVMe\s+", "", regex=True, flags=re.IGNORECASE)
        .str.split()
        .str[0]
        .str.lower()
    )
    # Do not let unique opaque first-token model names become identity categories.
    manufacturers = {
        "samsung",
        "sandisk",
        "kingston",
        "toshiba",
        "seagate",
        "wdc",
        "wd",
        "intel",
        "crucial",
        "micron",
        "adata",
        "transcend",
        "patriot",
        "plextor",
        "ocz",
        "team",
        "teamgroup",
        "sk",
        "hitachi",
        "hgst",
        "hp",
        "ibm",
        "corsair",
        "fujitsu",
        "liteon",
        "phison",
        "lexar",
    }
    x["vendor"] = x.vendor.where(x.vendor.isin(manufacturers), "unknown")
    x["context"] = "Disk Mark 2022 snapshot; benchmark version unspecified"
    x["target"] = f.diskMark
    # Aggregate repeated same-model/capacity records without using sample count as a feature.
    x = (
        x.assign(drive_type=f.type)
        .groupby(
            ["group", "capacity_reported", "drive_type"], dropna=False, as_index=False
        )
        .agg(
            {
                "target": "median",
                "interface_hint": "first",
                "explicit_pcie_generation": "first",
                "vendor": "first",
                "context": "first",
            }
        )
    )
    return [
        Task(
            f"storage_{kind.lower()}_diskmark",
            kind,
            "PassMark Disk Mark",
            "points",
            True,
            x[x.drive_type.eq(kind)].copy(),
            ["capacity_reported", "explicit_pcie_generation"],
            ["interface_hint", "vendor", "context"],
            [
                "No rank, price, value, samples, or test date inputs. Capacity alone cannot describe controller/NAND/firmware."
            ],
        ).clean()
        for kind in ("SSD", "HDD")
    ]


def blender_tasks(cpus: dict, gpus: dict) -> list[Task]:
    tasks = []
    for component, specs, cols in (("cpu", cpus, CPU_NUM), ("gpu", gpus, GPU_NUM)):
        for metric in ("samples_per_minute", "render_time_seconds"):
            filename = PREPARED / f"blender_{component}_{metric}.csv.gz"
            use = [
                "measurement_id",
                "selected_devices_json",
                "target_value",
                "backend",
                "blender_version",
                "scene_name",
                "scene_checksum",
                "script_checksum",
                "os",
                "host_cpu_cores",
                "host_cpu_threads",
                "benchmark_cpu_threads",
            ]
            frame = pd.read_csv(filename, usecols=use)
            names = frame.selected_devices_json.map(
                lambda value: json.loads(value)[0]["name"]
            )
            x = enrich(names, specs, cols)
            if component == "cpu":
                x["cores"] = pd.to_numeric(
                    frame.host_cpu_cores, errors="coerce"
                ).combine_first(x.cores)
                x["threads"] = pd.to_numeric(
                    frame.host_cpu_threads, errors="coerce"
                ).combine_first(x.threads)
                x["benchmark_threads"] = pd.to_numeric(
                    frame.benchmark_cpu_threads, errors="coerce"
                )
            x["group"] = names.map(canonical)
            x["vendor"] = names.map(vendor)
            x["os"] = frame.os
            x["context"] = (
                frame[
                    [
                        "backend",
                        "blender_version",
                        "scene_name",
                        "scene_checksum",
                        "script_checksum",
                    ]
                ]
                .fillna("")
                .astype(str)
                .agg("|".join, axis=1)
            )
            x["target"] = frame.target_value
            # Equal weight per hardware/context/OS rather than per community submission.
            group_cols = ["group", "context", "os"]
            numerical = cols + (["benchmark_threads"] if component == "cpu" else [])
            for col in numerical:
                if col not in x:
                    x[col] = np.nan
            # Preserve an architecture label for optional out-of-architecture checks, never as an input.
            if "architecture_group" not in x:
                x["architecture_group"] = "unknown"
            agg = {c: "first" for c in [*numerical, "vendor", "architecture_group"]}
            agg["target"] = "median"
            x = x.groupby(group_cols, as_index=False, dropna=False).agg(agg)
            tasks.append(
                Task(
                    f"blender_{component}_{metric}",
                    component.upper(),
                    "Blender scene " + metric,
                    "samples/min" if metric == "samples_per_minute" else "seconds",
                    metric == "samples_per_minute",
                    x,
                    numerical,
                    ["vendor", "context", "os"],
                    [
                        "Median per model/context/OS; all scenes and versions of each model stay in one split. Added specification catalogs are reference candidates, not fully manufacturer-verified."
                    ],
                ).clean()
            )
    return tasks


def supplementary_tasks(cpus: dict) -> list[Task]:
    tasks = []
    f = pd.read_csv(
        ADDITIONAL / "fiftin__intel-and-amd-processors/extracted/cpu_benchmarks.csv"
    )
    # Join benchmark rows through manufacturer/SKU, retaining one hardware identity.
    frames = []
    for manufacturer, filename in (
        ("amd", "amd_processors.csv"),
        ("intel", "intel_ark_processors.csv"),
    ):
        s = pd.read_csv(
            ADDITIONAL / "fiftin__intel-and-amd-processors/extracted" / filename,
            dtype={"sku": str},
        )
        s = s.drop_duplicates("sku", keep=False)
        part = f[f.manufacturer.eq(manufacturer)].copy()
        part["sku"] = part.sku.astype(str)
        frames.append(part.merge(s[["sku", "name"]], on="sku", how="inner"))
    f = pd.concat(frames, ignore_index=True)
    x = enrich(f.name, cpus, CPU_NUM)
    x["group"] = f.name.map(canonical)
    x["vendor"] = f.name.map(vendor)
    x["context"] = "2021 rating; unspecified PassMark version"
    x["target"] = f.rating
    tasks.append(
        Task(
            "cpu_fiftin_rating",
            "CPU",
            "Historical PassMark rating",
            "points",
            True,
            x,
            CPU_NUM,
            ["vendor", "context"],
            [
                "Historical aggregate. Do not compare raw scores with another PassMark release."
            ],
        ).clean()
    )
    f = pd.read_csv(OPENBENCHMARKING)
    x = enrich(f.descproc, cpus, CPU_NUM)
    x["group"] = f.descproc.map(canonical)
    x["vendor"] = f.descproc.map(vendor)
    x["context"] = f.suite
    x["target"] = f.perf.astype(str).str.extract(
        r"^\s*([-+]?\d+(?:\.\d+)?)", expand=False
    )
    # Without any physical facts, a product name is not a predictive feature.
    informative = x[CPU_NUM].notna().any(axis=1)
    tasks.append(
        Task(
            "cpu_openbenchmarking_2021",
            "CPU",
            "OpenBenchmarking 2021 suites",
            "source_native_unverified",
            None,
            x[informative].copy(),
            CPU_NUM,
            ["vendor", "context"],
            [
                f"Only {int(informative.sum())}/{len(x)} rows matched physical CPU facts. Suite/version/settings/units are incompletely recorded; exploratory conditional regression, not a universal score."
            ],
        ).clean()
    )
    return tasks


def openbenchmarking_memory_tasks() -> list[Task]:
    """Build separate RAM-configuration targets from OpenBenchmarking.

    These are intentionally not merged with the PassMark RAM targets: the
    benchmark units, host platforms and workload definitions differ.  The
    records describe memory configurations rather than retail DIMM models, so
    they remain exploratory and are not selected for the production scorer.
    """

    source = pd.read_csv(OPENBENCHMARKING, low_memory=False)
    source = source[source.suite.isin(["pts-ramspeed", "pts-stream-dynamic"])].copy()
    description = source.descproc.fillna("").astype(str)
    modules = pd.to_numeric(
        description.str.extract(r"^\s*(\d+)\s*x", expand=False), errors="coerce"
    )
    module_size = pd.to_numeric(
        description.str.extract(
            r"^\s*\d+\s*x\s*(\d+(?:\.\d+)?)\s*(?:GB|MB)\b",
            flags=re.IGNORECASE,
            expand=False,
        ),
        errors="coerce",
    )
    size_unit = description.str.extract(
        r"^\s*\d+\s*x\s*\d+(?:\.\d+)?\s*(GB|MB)\b",
        flags=re.IGNORECASE,
        expand=False,
    ).str.upper()
    module_gb = module_size.where(size_unit.eq("GB"), module_size / 1024)
    generation = description.str.extract(
        r"\b(DDR[2345])\b", flags=re.IGNORECASE, expand=False
    ).str.upper()
    rate = pd.to_numeric(
        description.str.extract(
            r"(?:DDR[2345][- ]?)?(\d{3,5})(?=\s*(?:MT|MHz)\b)",
            flags=re.IGNORECASE,
            expand=False,
        ),
        errors="coerce",
    )
    target = pd.to_numeric(
        source.perf.astype(str).str.extract(
            r"^\s*([-+]?\d+(?:\.\d+)?)", expand=False
        ),
        errors="coerce",
    )
    frame = pd.DataFrame(
        {
            "module_count": modules,
            "module_capacity_gb": module_gb,
            "total_capacity_gb": modules * module_gb,
            "rate_mt_s": rate,
            "generation": generation.fillna("unknown"),
            "context": source.suite,
            "target": target,
        }
    )
    # Keep equivalent configurations in the same holdout even when the source
    # description also contains a DIMM vendor or model string.
    frame["group"] = frame[
        ["generation", "module_count", "module_capacity_gb", "rate_mt_s"]
    ].apply(lambda row: "|".join(map(str, row.tolist())), axis=1)
    valid = (
        frame.module_count.notna()
        & frame.module_capacity_gb.notna()
        & frame.rate_mt_s.notna()
        & frame.generation.ne("unknown")
    )
    frame = frame[valid].copy()
    tasks = []
    for suite, name, benchmark in (
        ("pts-ramspeed", "ram_openbenchmarking_ramspeed_2021", "RAMspeed"),
        (
            "pts-stream-dynamic",
            "ram_openbenchmarking_stream_2021",
            "STREAM Dynamic",
        ),
    ):
        part = frame[frame.context.eq(suite)].copy()
        tasks.append(
            Task(
                name,
                "RAM",
                f"OpenBenchmarking {benchmark} 2021 snapshot",
                "source_native_unverified",
                True,
                part,
                [
                    "module_count",
                    "module_capacity_gb",
                    "total_capacity_gb",
                    "rate_mt_s",
                ],
                ["generation", "context"],
                [
                    "Exploratory configuration-level target. CPU, motherboard, channels, timings and exact test-profile version are unavailable.",
                    "Kept separate from PassMark RAM targets; raw scores are never averaged across benchmarks.",
                ],
            ).clean()
        )
    return tasks


def audit_sources() -> list[dict]:
    records = []
    seen = set()
    for parent in (REFRESH.parent, ADDITIONAL):
        for p in sorted(parent.rglob("*.csv")):
            if "extracted" not in p.parts:
                continue
            f = pd.read_csv(p, low_memory=False)
            digest = pd.util.hash_pandas_object(f.astype(str), index=False).sum().item()
            duplicate = digest in seen
            seen.add(digest)
            name = p.name
            status = "feature_catalog_only"
            reason = "Specifications/compatibility, not a performance target."
            if (
                name.startswith(
                    (
                        "CPU_benchmark",
                        "CPU_r23",
                        "GPU_benchmarks",
                        "GPU_scores",
                        "RAM_Benchmarks",
                        "SSD_HDD",
                    )
                )
                or name == "cpu_benchmarks.csv"
            ):
                status = "eligible_exploratory"
                reason = "Evaluated with hardware holdout; target/version restrictions recorded per task."
            if "basselashraf" in str(p):
                status = "quarantined"
                reason = "Untraceable historical benchmark values on unsupported hardware; not ground truth."
            if name == "geekbench_data.csv":
                status = "quarantined"
                reason = f"{int(f.single_core_score.eq(f.multi_core_score).sum())}/{len(f)} rows have identical single/multi scores."
            if duplicate:
                status = "duplicate"
                reason = "Identical table already inventoried; not counted twice."
            records.append(
                {
                    "path": str(p),
                    "rows": len(f),
                    "columns": len(f.columns),
                    "status": status,
                    "reason": reason,
                }
            )
    for rel, status, reason in (
        (
            "raw/specworkstation4/specworkstation4_summary.csv",
            "external_validation_only",
            "22 complete systems; too few independent CPU/GPU groups for a reliable general predictor. Multi-GPU strings not resolved.",
        ),
        (
            "raw/spec_cpu2017_sample/cpu2017-20261005-51949.csv",
            "insufficient_independent_hardware",
            "One measured system cannot support unseen-hardware validation.",
        ),
        (
            "raw/mlperf_inference_v6_1/summary.csv",
            "different_workload_and_system_scope",
            "Multi-node/multi-accelerator inference; not an individual CPU/GPU target. Requires workload/precision/accelerator-specific features.",
        ),
        (
            "raw/openbenchmarking_zenodo_5535465/merge.csv",
            "eligible_exploratory",
            "Conditional suite model, only CPUs with physical specs. Unknown version/settings/units restrict interpretation.",
        ),
        (
            "raw/stream_official/stream.csv",
            "external_validation_only",
            "Official STREAM system-level results. CPU count and clock are available, but retail RAM identity, timings and host details are insufficient for a DIMM predictor.",
        ),
    ):
        records.append(
            {
                "path": str(DATA / rel),
                "rows": None,
                "columns": None,
                "status": status,
                "reason": reason,
            }
        )
    return records


def load_tasks() -> tuple[list[Task], list[dict]]:
    cpus = cpu_specs()
    gpus = gpu_specs()
    tasks = [
        *kaggle_tasks(cpus, gpus),
        *ram_tasks(),
        *storage_tasks(),
        *blender_tasks(cpus, gpus),
        *supplementary_tasks(cpus),
        *openbenchmarking_memory_tasks(),
    ]
    return tasks, audit_sources()
