"""Convert public/local Blender results to one measured scene per row.
No hard-coded version, vendor, backend, or three-scene requirement.
Modern samples/minute and legacy fixed-workload seconds are separate tables.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, re, zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

METRICS = ('samples_per_minute', 'render_time_seconds')
GPU_NUMERIC = [
    'gpu_fp32_tflops_sum','gpu_bandwidth_gb_s_sum','gpu_vram_gb_min','gpu_vram_gb_max',
    'gpu_reference_power_w_sum','gpu_cuda_cores_sum','gpu_rt_cores_sum','gpu_rt_capable_count',
]
NUMERIC = [
    'host_cpu_cores','host_cpu_threads','host_cpu_sockets','benchmark_cpu_threads',
    'selected_gpu_count','selected_cpu_present','selected_cpu_cores','selected_cpu_threads',
    *GPU_NUMERIC,'cpu_reference_clock_mhz','cpu_cache_mb',
    'system_ram_gb','ram_speed_mt_s','ram_channels',
]
GPU_CATEGORICAL = ['gpu_vendor','gpu_architecture','gpu_generation']
CONFIG_FIELDS = ['configuration_id','device_kind','selected_devices_json',
    'host_cpu_names_json','hardware_groups_json','specification_status',
    'spec_sources_json','physical_system_id', *GPU_CATEGORICAL, *NUMERIC]
MEAS_FIELDS = ['measurement_id','submission_id','configuration_id','source','created_at',
    'schema_version','blender_version','blender_build_hash','backend','os',
    'scene_name','scene_checksum','script_label','script_checksum','context_key',
    'context_verified','metric','unit','higher_is_better','target_value',
    'scenes_in_submission']
CONTEXT_FIELDS = ['blender_version','blender_build_hash','backend','scene_name',
                  'scene_checksum','script_label','script_checksum','metric']

def canonical(name):
    s=re.sub(r'\((?:tm|r)\)','',str(name).casefold()).replace('®','').replace('™','')
    s=re.sub(r'\s+',' ',s).strip()
    return s.removeprefix('nvidia ')

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()[:24]

def number(x,zero=False):
    if isinstance(x,bool):return None
    try: y=float(x)
    except (ValueError,TypeError):return None
    return y if math.isfinite(y) and (y>=0 if zero else y>0) else None

def load_specs(path):
    if path is None:return {}
    result={}
    with open(path,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=canonical(r.get('device_name',''))
            if not key or key in result:raise ValueError('Empty/duplicate spec identity: '+key)
            result[key]=r
    return result

def gpu_generation(name, spec):
    """Broad product generation used only as an abstraction, never as identity."""
    explicit=str(spec.get('gpu_generation') or spec.get('generation') or '').strip()
    if explicit:return explicit
    n=canonical(name)
    patterns=[
        (r'geforce rtx 50\d\d', 'GeForce RTX 50'),
        (r'geforce rtx 40\d\d', 'GeForce RTX 40'),
        (r'geforce rtx 30\d\d', 'GeForce RTX 30'),
        (r'geforce rtx 20\d\d', 'GeForce RTX 20'),
        (r'geforce gtx 16\d\d', 'GeForce GTX 16'),
        (r'geforce gtx 10\d\d', 'GeForce GTX 10'),
        (r'rtx \d+.*ada generation', 'RTX Ada Workstation'),
        (r'rtx a\d+', 'RTX A Workstation'),
        (r'quadro rtx', 'Quadro RTX'),
        (r'titan rtx', 'TITAN RTX'),
    ]
    for pattern,label in patterns:
        if re.search(pattern,n):return label
    return str(spec.get('architecture') or 'UNKNOWN').strip() or 'UNKNOWN'

def gpu_categories(devices, specs):
    """Return broad verified classes; unknown devices remain explicit UNKNOWN values."""
    if not devices:return {k:'NOT_APPLICABLE' for k in GPU_CATEGORICAL}
    rows=[specs.get(canonical(d.get('name',''))) for d in devices]
    if not rows or any(r is None for r in rows):return {k:'UNKNOWN' for k in GPU_CATEGORICAL}
    values={
        'gpu_vendor':[str(r.get('manufacturer') or 'UNKNOWN').strip() or 'UNKNOWN' for r in rows],
        'gpu_architecture':[str(r.get('architecture') or 'UNKNOWN').strip() or 'UNKNOWN' for r in rows],
        'gpu_generation':[gpu_generation(d.get('name',''),r) for d,r in zip(devices,rows)],
    }
    return {k:'+'.join(sorted(set(v))) for k,v in values.items()}

def gpu_numeric_features(devices, specs):
    """Verified additive/capacity abstractions; zeros are meaningful for RT features."""
    result={k:None for k in GPU_NUMERIC}
    rows=[specs.get(canonical(d.get('name',''))) for d in devices]
    if not rows or any(r is None for r in rows):return result
    mappings={
        'gpu_fp32_tflops_sum':('nominal_fp32_tflops',False),
        'gpu_bandwidth_gb_s_sum':('memory_bandwidth_gb_s',False),
        'gpu_reference_power_w_sum':('reference_graphics_power_w',False),
        'gpu_cuda_cores_sum':('cuda_cores',False),
        'gpu_rt_cores_sum':('rt_cores',True),
        'gpu_rt_capable_count':('has_rt_hardware',True),
    }
    for target,(field,zero_ok) in mappings.items():
        values=[number(r.get(field),zero=zero_ok) for r in rows]
        if all(v is not None for v in values):result[target]=sum(values)
    values=[number(r.get('vram_gb')) for r in rows]
    if all(v is not None for v in values):
        result['gpu_vram_gb_min']=min(values);result['gpu_vram_gb_max']=max(values)
    return result

def selected_devices(b):
    info=b.get('device_info') or {}; backend=str(info.get('device_type') or 'UNKNOWN').upper()
    raw=info.get('compute_devices') or []
    if not isinstance(raw,list):return [],backend
    devices=[]
    for d in raw:
        if isinstance(d,str):d={'name':d,'type':backend}
        if isinstance(d,dict) and d.get('name'):
            devices.append({'name':str(d['name']), 'type':str(d.get('type') or backend).upper()})
    # Repeated CPU entries can be backend enumeration, not physical CPU count.
    seen_cpu=set();clean=[]
    for d in devices:
        if d['type']=='CPU':
            k=canonical(d['name'])
            if k in seen_cpu:continue
            seen_cpu.add(k)
        clean.append(d)
    return clean,backend

def make_config(b, specs, overrides=None, physical_system_id=''):
    devices,backend=selected_devices(b);sys=b.get('system_info') or {}
    gpu=[d for d in devices if d['type']!='CPU'];cpu=[d for d in devices if d['type']=='CPU']
    kind='MIXED' if cpu and gpu else 'CPU' if cpu else 'GPU' if gpu else 'UNKNOWN'
    host=sorted({canonical(d.get('name','')) for d in sys.get('devices',[]) if isinstance(d,dict)
                 and str(d.get('type','')).upper()=='CPU' and d.get('name')})
    if not host and sys.get('cpu_brand'):host=[canonical(sys['cpu_brand'])]
    r={name:None for name in NUMERIC}
    r.update(host_cpu_cores=number(sys.get('num_cpu_cores')),
             host_cpu_threads=number(sys.get('num_cpu_threads')),
             host_cpu_sockets=number(sys.get('num_cpu_sockets')),
             benchmark_cpu_threads=number((b.get('device_info') or {}).get('num_cpu_threads')),
             selected_gpu_count=float(len(gpu)),selected_cpu_present=float(bool(cpu)))
    if cpu:
        r['selected_cpu_cores']=r['host_cpu_cores'];r['selected_cpu_threads']=r['host_cpu_threads']
    r.update(gpu_numeric_features(gpu,specs))
    cpus=[specs.get(canonical(d['name'])) for d in cpu]
    if len(cpus)==1 and cpus[0]:
        for target,field in [('cpu_reference_clock_mhz','cpu_reference_clock_mhz'),('cpu_cache_mb','cpu_cache_mb')]:
            r[target]=number(cpus[0].get(field))
    r.update(gpu_categories(gpu,specs))
    for k,v in (overrides or {}).items():
        if k in GPU_CATEGORICAL:
            value=str(v or '').strip()
            if value:r[k]=value
            continue
        if k not in NUMERIC:raise ValueError(f'Unknown configuration_specs field {k}; not a free-form label channel.')
        if v is None or v=='':continue
        n=number(v,zero=k in ('selected_cpu_present','selected_gpu_count'))
        if n is None:raise ValueError(f'Invalid supplied configuration specification: {k}')
        if k in ('selected_cpu_present','selected_gpu_count') and n!=r[k]:
            raise ValueError(f'{k} contradicts actual selected_devices')
        r[k]=n
    has_cpu=bool(cpu) and all(r[k] is not None for k in ('selected_cpu_cores','selected_cpu_threads'))
    has_gpu=bool(gpu) and all(r[k] is not None for k in ('gpu_fp32_tflops_sum','gpu_bandwidth_gb_s_sum','gpu_vram_gb_min'))
    informative=(kind=='CPU' and has_cpu) or (kind=='GPU' and has_gpu) or (kind=='MIXED' and has_cpu and has_gpu)
    groups=[];sources=[]
    for d in devices:
        s=specs.get(canonical(d['name'])) or {}
        g=s.get('family_group') or canonical(d['name'])
        groups.append(('CPU:' if d['type']=='CPU' else 'GPU:')+g)
        if s.get('source_url'):sources.append(s['source_url'])
    status='CPU_COARSE_TOPOLOGY' if informative and kind=='CPU' else 'GPU_REFERENCE_SPECS' if informative and kind=='GPU' else 'MIXED_REFERENCE_SPECS' if informative else 'LOW_HARDWARE_EVIDENCE'
    r.update(device_kind=kind,selected_devices_json=json.dumps(devices,sort_keys=True),
             host_cpu_names_json=json.dumps(host),hardware_groups_json=json.dumps(sorted(set(groups))),
             specification_status=status,spec_sources_json=json.dumps(sorted(set(sources))),
             physical_system_id=str(physical_system_id))
    r['configuration_id']=digest(r)
    return r,backend

def observations(record):
    """Both historical dict/scenes and modern list/scene results."""
    data=record.get('data')
    if isinstance(data,list):return [b for b in data if isinstance(b,dict)]
    if isinstance(data,dict):
        if isinstance(data.get('scenes'),list):
            out=[]
            for scene in data['scenes']:
                if not isinstance(scene,dict):continue
                b={k:v for k,v in data.items() if k!='scenes'}
                b['scene']={'label':scene.get('name'),'checksum':scene.get('checksum')}
                b['stats']=scene.get('stats',{});out.append(b)
            return out
        if 'stats' in data:return [data]
    return []

def flatten_scene(record,b,source,specs,scene_count):
    stats=b.get('stats') or {}
    if not isinstance(stats,dict):return None,None,'no_stats'
    status=str(stats.get('result','OK')).upper()
    if status not in ('OK','SUCCESS','COMPLETED'):return None,None,'failed_scene'
    if 'samples_per_minute' in stats:
        value=number(stats['samples_per_minute']);metric='samples_per_minute';unit='samples/min';higher=True
    else:
        value=number(stats.get('render_time_no_sync'));metric='render_time_seconds';unit='s';higher=False
    if value is None:return None,None,'invalid_or_missing_measurement'
    scene=b.get('scene') or {};version=b.get('blender_version') or {};script=b.get('benchmark_script') or {}
    name=str(scene.get('label') or scene.get('name') or '')
    ver=str(version.get('version') or version.get('label') or '')
    if not name or not ver:return None,None,'missing_scene_or_version'
    config,backend=make_config(b,specs,record.get('configuration_specs'),record.get('physical_system_id',''))
    if not json.loads(config['selected_devices_json']):return None,None,'missing_selected_device'
    r=dict(submission_id=str(record.get('id') or digest(record)),configuration_id=config['configuration_id'],
           source=source,created_at=str(record.get('created_at') or b.get('timestamp') or ''),
           schema_version=str(record.get('schema_version') or 'local'),blender_version=ver,
           blender_build_hash=str(version.get('build_hash') or ''),backend=backend,
           os=str((b.get('system_info') or {}).get('system') or 'UNKNOWN'),
           scene_name=name,scene_checksum=str(scene.get('checksum') or ''),
           script_label=str(script.get('label') or ''),script_checksum=str(script.get('checksum') or ''),
           metric=metric,unit=unit,higher_is_better=higher,target_value=value,scenes_in_submission=scene_count)
    r['context_verified']=bool(r['scene_checksum'] and r['script_checksum'])
    r['context_key']=digest({k:r[k] for k in CONTEXT_FIELDS})
    r['measurement_id']=digest({'result':b})  # exact native observation; source/extra metadata excluded
    return r,config,None

def wrap_json(value):
    if isinstance(value,dict) and 'data' in value:yield value
    elif isinstance(value,dict) and 'stats' in value:yield {'data':[value]}
    elif isinstance(value,list):
        if all(isinstance(x,dict) and 'stats' in x for x in value):yield {'data':value}
        else:
            for x in value:yield from wrap_json(x)
    else:raise ValueError('Unrecognized local JSON; use original scene-result objects or submission wrappers.')

def iter_records(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('.jsonl')]
            if len(names)!=1:raise ValueError('ZIP must contain exactly one .jsonl')
            with z.open(names[0]) as f:
                for line in f:
                    if line.strip():yield json.loads(line)
    elif path.suffix=='.json':yield from wrap_json(json.loads(path.read_text(encoding='utf-8')))
    else:
        op=gzip.open if path.name.endswith('.gz') else open
        with op(path,'rt',encoding='utf-8') as f:
            for line in f:
                if line.strip():yield json.loads(line)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,action='append',default=[])
    p.add_argument('--local-json',type=Path,action='append',default=[])
    p.add_argument('--specs',type=Path,default=Path('sources/gpu_reference_specs_v3.csv'))
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.input and not a.local_json:p.error('At least one --input or --local-json required')
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('Use a new output folder')
    a.out.mkdir(parents=True,exist_ok=True);specs=load_specs(a.specs)
    counters=Counter();counts={k:Counter() for k in ['metric','backend','kind','version','scene','coverage','schema','source']}
    config_ids=set();seen=set();devices=Counter();inputs=[];subcounts=Counter();context_counts=Counter()
    with ExitStack() as stack:
        writers={}
        for metric in METRICS:
            f=stack.enter_context(gzip.open(a.out/f'{metric}.csv.gz','wt',encoding='utf-8',newline='',compresslevel=6))
            writers[metric]=csv.DictWriter(f,fieldnames=MEAS_FIELDS);writers[metric].writeheader()
        f=stack.enter_context(gzip.open(a.out/'configurations.csv.gz','wt',encoding='utf-8',newline='',compresslevel=6))
        cw=csv.DictWriter(f,fieldnames=CONFIG_FIELDS);cw.writeheader()
        reject=stack.enter_context(gzip.open(a.out/'rejected_rows.csv.gz','wt',encoding='utf-8',newline=''))
        rw=csv.DictWriter(reject,fieldnames=['submission_id','scene_index','reason']);rw.writeheader()
        for source,path in [('public',p) for p in a.input]+[('local',p) for p in a.local_json]:
            inputs.append({'file':path.name,'source':source,'sha256':sha256(path)})
            for record in iter_records(path):
                counters['raw_submissions']+=1;counts['schema'][str(record.get('schema_version','local'))]+=1
                scenes=observations(record);counters['raw_scene_results']+=len(scenes);retained=0
                if not scenes:counters['empty_or_unsupported_records']+=1
                for index,b in enumerate(scenes):
                    row,config,reason=flatten_scene(record,b,source,specs,len(scenes))
                    if reason:
                        counters[reason]+=1;rw.writerow({'submission_id':record.get('id',''),'scene_index':index,'reason':reason});continue
                    mid=row['measurement_id']
                    if mid in seen:
                        counters['duplicate_scene_observations']+=1
                        # Existing observation is retained once. Enrichment should update
                        # the fact catalog, not create another training label.
                        continue
                    seen.add(mid);retained+=1;counters['retained_scene_rows']+=1
                    writers[row['metric']].writerow(row)
                    cid=config['configuration_id']
                    if cid not in config_ids:config_ids.add(cid);cw.writerow(config)
                    for key,val in [('metric',row['metric']),('backend',row['backend']),('kind',config['device_kind']),
                        ('version',row['blender_version']),('scene',row['scene_name']),('coverage',config['specification_status']),('source',source)]:counts[key][val]+=1
                    context_counts[row['context_key']]+=1
                    for dev in json.loads(config['selected_devices_json']):devices[(dev['type'],dev['name'])]+=1
                    if not row['context_verified']:counters['retained_missing_checksum_context']+=1
                if retained:
                    counters['submissions_with_retained_scenes']+=1;subcounts[str(len(scenes))]+=1
                    if len(scenes)!=3:counters['retained_submissions_not_three_results']+=1
                if counters['raw_submissions']%50000==0:print(dict(counters),flush=True)
    with open(a.out/'device_inventory.csv','w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['reported_type','device_name','scene_rows','specification_in_seed_catalog'])
        for (kind,name),n in devices.most_common():w.writerow([kind,name,n,canonical(name) in specs])
    audit={'inputs':inputs,'counters':dict(counters),'counts':{k:dict(v) for k,v in counts.items()},
       'configuration_profiles':len(config_ids),'selected_device_name_variants':len(devices),
       'distinct_scene_contexts':len(context_counts),'submission_scene_count_distribution':dict(subcounts),
       'unit':'One row is ONE observed scene, not a whole PC or independent new device.',
       'specification_catalog':'Previous v3 reference facts reused; no new manufacturer verification performed.',
       'no_new_measurements':True,'no_synthetic_build_labels':True,
       'legacy_policy':'render_time_no_sync retained as seconds; NEVER pooled with samples/min.',
       'coverage_policy':'All valid device types/backends retained, even without GPU specs. Missing numeric inputs stay empty.',
       'local_policy':'Actual exported results only. Identical result fingerprints deduplicated.'}
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
