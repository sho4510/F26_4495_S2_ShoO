"""Investigate Blender device coverage without inventing hardware specifications.

Commands:
  report      - inventory of measured devices missing verified physical specs
  contexts    - list available measured contexts for one exact GPU
  lookup      - median for one exact device + context + OS + backend
  merge-specs - append user-verified hardware specs, rejecting ambiguous duplicates

This helper does NOT turn unknown product names into technical specifications.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_dataset import canonical

BACKENDS = {"CUDA", "OPTIX", "HIP", "METAL", "ONEAPI", "OPENCL"}


def missing_specs(data_dir: Path, out_path: Path, limit: int) -> None:
    df = pd.read_csv(data_dir / 'device_inventory.csv')
    mask = df['reported_type'].isin(BACKENDS) & ~df['specification_in_seed_catalog'].astype(str).str.lower().eq('true')
    subset = df.loc[mask].sort_values('scene_rows', ascending=False).copy()
    print('Unknown-spec GPU name/backend records:', len(subset))
    print('Scene measurements associated with those records:', int(subset.scene_rows.sum()))
    if limit:
        subset = subset.head(limit)
    base_path = Path(__file__).parent / 'sources' / 'gpu_reference_specs_v3.csv'
    columns = pd.read_csv(base_path, nrows=0).columns.tolist()
    records = []
    seen = set()
    for row in subset.itertuples():
        key = canonical(row.device_name)
        if key in seen:
            continue
        seen.add(key)
        spec = dict.fromkeys(columns, '')
        spec['device_name'] = row.device_name
        # All capability fields remain blank until the identity and specs are verified.
        records.append(spec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=columns).to_csv(out_path, index=False)
    print(f'Wrote {len(records)} empty-specification templates to: {out_path}')
    print('Do not assume two similar product titles identify the same memory or chip variant.')


def _single_gpu_ids(data_dir: Path, device_name: str):
    target = canonical(device_name)
    configs = pd.read_csv(data_dir / 'configurations.csv.gz', dtype={'configuration_id': str})
    ids = set()
    for r in configs[['configuration_id', 'device_kind', 'selected_devices_json']].itertuples(index=False):
        if r.device_kind != 'GPU':
            continue
        try:
            devices = json.loads(r.selected_devices_json)
        except (TypeError, json.JSONDecodeError):
            continue
        # A hardware identity can be used for a measured-reference lookup only
        # when the scene was computed on exactly one selected GPU.
        if len(devices) != 1:
            continue
        d = devices[0]
        if str(d.get('type', '')).upper() not in BACKENDS:
            continue
        if canonical(d.get('name', '')) == target:
            ids.add(str(r.configuration_id))
    return ids


def _measurements(data_dir: Path, device_name: str, metric: str):
    ids = _single_gpu_ids(data_dir, device_name)
    if not ids:
        return pd.DataFrame()
    path = data_dir / f'{metric}.csv.gz'
    chunks = []
    for chunk in pd.read_csv(path, chunksize=100_000, dtype={'configuration_id': str, 'blender_version': str, 'context_key': str}):
        part = chunk[chunk['configuration_id'].isin(ids)].copy()
        if not part.empty:
            part['target_value'] = pd.to_numeric(part['target_value'], errors='coerce')
            part = part[np.isfinite(part.target_value) & (part.target_value > 0)]
            if not part.empty:
                if 'context_verified' in part.columns:
                    verified = part['context_verified'].astype(str).str.lower().isin(['true', '1'])
                    part = part[verified]
                if not part.empty:
                    chunks.append(part)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def measured_contexts(data_dir: Path, device_name: str, metric: str, out: Path | None):
    f = _measurements(data_dir, device_name, metric)
    if f.empty:
        print('No exact single-GPU measurement found for this device in the selected metric.')
        return
    keys = ['context_key', 'backend', 'os', 'blender_version', 'scene_name']
    grouped = f.groupby(keys, dropna=False).agg(
        n=('target_value', 'size'),
        median=('target_value', 'median'),
        p25=('target_value', lambda x: x.quantile(.25)),
        p75=('target_value', lambda x: x.quantile(.75)),
    ).reset_index().sort_values('n', ascending=False)
    print(grouped.head(20).to_string(index=False))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        grouped.to_csv(out, index=False)
        print('Saved all contexts:', out)


def measured_lookup(data_dir: Path, device_name: str, metric: str, context_key: str, os_name: str, backend: str, min_samples: int):
    f = _measurements(data_dir, device_name, metric)
    if f.empty:
        return {'status':'NO_EXACT_SINGLE_GPU_MEASUREMENT', 'n':0}
    sub = f[f.context_key.astype(str).eq(context_key) & f.os.eq(os_name) & f.backend.eq(backend)]
    if len(sub) < min_samples:
        return {'status':'INSUFFICIENT_MATCHED_MEASUREMENTS', 'n':int(len(sub)), 'minimum_required':min_samples}
    return {'status':'EXACT_MEASURED_CONTEXT_REFERENCE',
            'device':device_name, 'metric':metric, 'os':os_name, 'backend':backend,
            'context_key':context_key, 'n':int(len(sub)),
            'median':float(sub.target_value.median()),
            'p25':float(sub.target_value.quantile(.25)),
            'p75':float(sub.target_value.quantile(.75)),
            'source':'public benchmark submissions, not this hypothetical complete PC',
            'warning':'Use training-only reference data when evaluating unseen-hardware accuracy; do not leak held-out targets.'}


def merge_specs(base: Path, extra: Path, out: Path):
    parent = pd.read_csv(base, keep_default_na=False)
    additions = pd.read_csv(extra, keep_default_na=False)
    columns = list(parent.columns)
    if 'device_name' not in additions.columns:
        raise ValueError('Additional specifications must include device_name')
    verified = additions[additions.device_name.astype(str).str.strip().ne('')].copy()
    if verified.empty:
        raise ValueError('No additional records with a device name')
    required = ['nominal_fp32_tflops','memory_bandwidth_gb_s','vram_gb','source_url','specification_basis']
    missing = [c for c in required if c not in verified.columns]
    if missing:
        raise ValueError(f'Missing columns for verification: {missing}')
    for c in required[:3]:
        number = pd.to_numeric(verified[c], errors='coerce')
        if (~np.isfinite(number) | (number <= 0)).any():
            raise ValueError(f'{c} contains missing/nonpositive/unverified values. Keep incomplete rows in the template only.')
    for c in required[3:]:
        if verified[c].astype(str).str.strip().eq('').any():
            raise ValueError(f'{c} is required for provenance')
    if not verified['source_url'].astype(str).str.match(r'^https?://').all():
        raise ValueError('source_url must provide verifiable HTTP(S) source URLs')
    for c in columns:
        if c not in verified.columns:
            verified[c] = ''
    overlap = set(parent.device_name.map(canonical)) & set(verified.device_name.map(canonical))
    if overlap:
        raise ValueError('Existing GPU identities cannot be overwritten automatically: ' + ', '.join(sorted(overlap)[:8]))
    if verified.device_name.map(canonical).duplicated().any():
        raise ValueError('Duplicate new GPU identities')
    combined = pd.concat([parent, verified[columns]], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    print(f'Wrote {len(combined)} verified-or-base specification records to {out}')
    print('Re-run prepare_dataset.py using --specs on the new table.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='command', required=True)
    r = s.add_parser('report')
    r.add_argument('--data', type=Path, default=Path('data/all_scenes'))
    r.add_argument('--out', type=Path, default=Path('reports/unknown_gpu_specs_template.csv'))
    r.add_argument('--limit', type=int, default=200, help='0 means all missing GPU names')
    c = s.add_parser('contexts')
    c.add_argument('--data', type=Path, default=Path('data/all_scenes'))
    c.add_argument('--device', required=True)
    c.add_argument('--metric', choices=['samples_per_minute','render_time_seconds'], default='samples_per_minute')
    c.add_argument('--out', type=Path)
    l = s.add_parser('lookup')
    l.add_argument('--data', type=Path, default=Path('data/all_scenes'))
    l.add_argument('--device', required=True)
    l.add_argument('--metric', choices=['samples_per_minute','render_time_seconds'], default='samples_per_minute')
    l.add_argument('--context-key', required=True)
    l.add_argument('--os', required=True)
    l.add_argument('--backend', required=True)
    l.add_argument('--min-samples', type=int, default=3)
    m = s.add_parser('merge-specs')
    m.add_argument('--base', type=Path, default=Path('sources/gpu_reference_specs_v3.csv'))
    m.add_argument('--extra', type=Path, required=True)
    m.add_argument('--out', type=Path, default=Path('sources/gpu_specs_extended.csv'))
    a = p.parse_args()
    if a.command == 'report': missing_specs(a.data, a.out, a.limit)
    elif a.command == 'contexts': measured_contexts(a.data, a.device, a.metric, a.out)
    elif a.command == 'lookup': print(json.dumps(measured_lookup(a.data, a.device, a.metric, a.context_key, a.os, a.backend, a.min_samples), indent=2))
    elif a.command == 'merge-specs': merge_specs(a.base, a.extra, a.out)

if __name__ == '__main__':
    main()
