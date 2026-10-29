"""Tabular inputs, missing-value masks, and group-safe scene-level evaluation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from prepare_dataset import (NUMERIC, CONTEXT_FIELDS, GPU_CATEGORICAL, GPU_NUMERIC,
                             digest, gpu_categories, gpu_numeric_features, load_specs)

CONTEXT_CATEGORICAL=['device_kind','backend','os','blender_version','workload_key']
CATEGORICAL=[*CONTEXT_CATEGORICAL,*GPU_CATEGORICAL]
DERIVED=['gpu_compute_per_bandwidth','gpu_compute_per_power','cpu_threads_per_core']


def raw_features(frame):
    # Never feed a hardware name, ID, source label or outcome to a predictor.
    out=pd.DataFrame(index=frame.index)
    for c in NUMERIC:
        v=pd.to_numeric(frame[c],errors='coerce') if c in frame else pd.Series(np.nan,index=frame.index)
        zero_ok={'selected_gpu_count','selected_cpu_present','gpu_rt_cores_sum','gpu_rt_capable_count'}
        allowed = v >= 0 if c in zero_ok else v > 0
        out[c]=v.where(np.isfinite(v)&allowed)
    def ratio(a,b):return out[a]/out[b].where(out[b]>0)
    out['gpu_compute_per_bandwidth']=1000*ratio('gpu_fp32_tflops_sum','gpu_bandwidth_gb_s_sum')
    out['gpu_compute_per_power']=1000*ratio('gpu_fp32_tflops_sum','gpu_reference_power_w_sum')
    out['cpu_threads_per_core']=ratio('selected_cpu_threads','selected_cpu_cores')
    return out


def workload_key(frame):
    cols=['scene_name','scene_checksum','script_label','script_checksum']
    for c in cols:
        if c not in frame:raise ValueError('Missing workload context column '+c)
    # Vector-friendly, explicit composite key, not a product identity.
    return frame[cols].fillna('').astype(str).agg('|'.join,axis=1)


def _enrich_gpu_categories(configs):
    """Backfill verified GPU abstractions for older tables without changing identities."""
    specs=load_specs(Path(__file__).parent/'sources'/'gpu_reference_specs_v3.csv')
    derived=[]
    for encoded in configs.selected_devices_json:
        try:devices=json.loads(encoded)
        except (TypeError,json.JSONDecodeError):devices=[]
        gpu=[d for d in devices if str(d.get('type','')).upper()!='CPU']
        derived.append({**gpu_categories(gpu,specs),**gpu_numeric_features(gpu,specs)})
    values=pd.DataFrame(derived,index=configs.index)
    for col in GPU_CATEGORICAL:
        if col not in configs:configs[col]=values[col]
        else:
            missing=configs[col].fillna('').astype(str).str.strip().eq('')
            configs.loc[missing,col]=values.loc[missing,col]
    for col in GPU_NUMERIC:
        if col not in configs:configs[col]=values[col]
        else:
            configs[col]=pd.to_numeric(configs[col],errors='coerce')
            missing=configs[col].isna()
            configs.loc[missing,col]=values.loc[missing,col]
    return configs

def load_dataset(directories,metric):
    measurements=[];configs=[]
    for directory in directories:
        path=Path(directory)
        m=pd.read_csv(path/f'{metric}.csv.gz',keep_default_na=False,
            dtype={'blender_version':str,'blender_build_hash':str,'script_label':str})
        configs.append(pd.read_csv(path/'configurations.csv.gz',keep_default_na=False))
        measurements.append(m)
    c=pd.concat(configs,ignore_index=True).drop_duplicates('configuration_id')
    c=_enrich_gpu_categories(c)
    m=pd.concat(measurements,ignore_index=True).drop_duplicates('measurement_id')
    result=m.merge(c,on='configuration_id',validate='many_to_one',how='left')
    if result.device_kind.isna().any():raise ValueError('Missing configuration record')
    if set(result.metric)!={metric}:raise ValueError('Different target metrics must be trained separately')
    result['target_value']=pd.to_numeric(result.target_value,errors='coerce')
    good=np.isfinite(result.target_value)&(result.target_value>0)
    if not good.all():raise ValueError('Invalid stored target')
    result['context_verified']=result.context_verified.astype(str).str.lower().isin(['true','1'])
    result['workload_key']=workload_key(result)
    for col in NUMERIC:result[col]=pd.to_numeric(result[col],errors='coerce')
    return result


class UnionFind:
    def __init__(self):self.parent={}
    def find(self,x):
        self.parent.setdefault(x,x)
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def assign_groups(frame,mode):
    configs=frame.drop_duplicates('configuration_id');uf=UnionFind();mapping={}
    if mode=='hardware':
        # Connected components ensure a constituent in a multi-device run cannot
        # appear in training and testing under different combinations.
        for r in configs.itertuples():
            keys=json.loads(r.hardware_groups_json)
            if not keys:keys=['unknown:'+r.configuration_id]
            for k in keys:uf.union(keys[0],k)
            mapping[r.configuration_id]=keys[0]
    elif mode=='configuration':
        for r in configs.itertuples():
            key='config:'+r.configuration_id
            uf.find(key)
            if str(r.physical_system_id).strip():uf.union(key,'machine:'+str(r.physical_system_id))
            mapping[r.configuration_id]=key
    else:raise ValueError(mode)
    frame=frame.copy();frame['split_group']=frame.configuration_id.map({k:uf.find(v) for k,v in mapping.items()})
    return frame


def split_data(frame,seed):
    groups=frame[['split_group']].drop_duplicates().reset_index(drop=True)
    if len(groups)<8:raise ValueError('Need at least 8 independent groups for this 3-way experiment')
    remain,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(groups,groups=groups.split_group))
    g=groups.iloc[remain]
    train,val=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+1).split(g,groups=g.split_group))
    selection={'train':set(g.iloc[train].split_group),'validation':set(g.iloc[val].split_group),'test':set(groups.iloc[test].split_group)}
    out={s:frame[frame.split_group.isin(v)].copy() for s,v in selection.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        if set(out[a].split_group)&set(out[b].split_group):raise AssertionError('Group leakage')
        if set(out[a].submission_id)&set(out[b].submission_id):
            # A malformed submission using different hardware per scene must not leak.
            overlap=set(out[a].submission_id)&set(out[b].submission_id)
            for s in out:out[s]=out[s][~out[s].submission_id.isin(overlap)]
    if any(x.empty for x in out.values()):raise ValueError('Empty split')
    return out


def median_cells(frame):
    keys=['configuration_id','context_key','os']
    # Pre-known configuration/context is identical within a cell; only the target is aggregated.
    out=frame.groupby(keys,dropna=False,sort=False).first().reset_index()
    med=frame.groupby(keys,dropna=False,sort=False).target_value.agg(['median','size']).reset_index()
    out=out.drop(columns='target_value').merge(med,on=keys,validate='one_to_one')
    return out.rename(columns={'median':'target_value','size':'repeat_count'})


class Encoder:
    def __init__(self,categorical=None):
        self.numeric=[];self.stats={};self.vocab={};self.contexts=[]
        self.categorical=list(categorical or CATEGORICAL)
    def fit(self,train):
        r=raw_features(train)
        # An entirely missing field is not learned. Do not suddenly use it in deployment.
        self.numeric=[c for c in r if r[c].notna().any()]
        for c in self.numeric:
            v=np.log1p(r[c].dropna().to_numpy(float));median=float(np.median(v))
            self.stats[c]={'median':median,'mean':float(v.mean()),'std':max(float(v.std()),1e-6),
                           'minimum':float(r[c].min()),'maximum':float(r[c].max())}
        for c in self.categorical:
            values=self._category(train,c)
            self.vocab[c]={v:i+1 for i,v in enumerate(sorted(values.unique()))}
        self.contexts=sorted(train.context_key.unique().tolist())
        return self
    def transform(self,frame):
        r=raw_features(frame);columns=[]
        for c in self.numeric:
            s=self.stats[c];v=np.log1p(r[c].to_numpy(float));missing=~np.isfinite(v)
            columns.extend([(np.where(missing,s['median'],v)-s['mean'])/s['std'],missing.astype(float)])
        numeric=np.stack(columns,axis=1).astype('float32')
        cats=np.column_stack([self._category(frame,c).map(self.vocab[c]).fillna(0).to_numpy('int64') for c in self.categorical])
        return numeric,cats
    def supported(self,frame):
        ok=frame.context_key.isin(self.contexts).to_numpy(copy=True)
        # Unknown hardware abstractions use embedding 0; unknown execution context is unsafe.
        for c in CONTEXT_CATEGORICAL:ok &= self._category(frame,c).isin(self.vocab[c]).to_numpy()
        return ok
    @staticmethod
    def _category(frame,column):
        if column in frame:return frame[column].fillna('UNKNOWN').astype(str).replace('','UNKNOWN')
        if column in GPU_CATEGORICAL and 'device_kind' in frame:
            return pd.Series(np.where(frame.device_kind.eq('CPU'),'NOT_APPLICABLE','UNKNOWN'),index=frame.index)
        return pd.Series('UNKNOWN',index=frame.index)
    def save(self,path):Path(path).write_text(json.dumps(self.__dict__,indent=2))
    @classmethod
    def load(cls,path):
        obj=cls();obj.__dict__.update(json.loads(Path(path).read_text()))
        if 'categorical' not in obj.__dict__:obj.categorical=list(CATEGORICAL)
        return obj


def metrics(frame,pred):
    y=frame.target_value.to_numpy(float);pred=np.asarray(pred,float)
    if len(y)==0:return {'rows':0}
    ape=np.abs(pred-y)/y
    details=pd.DataFrame({'group':frame.split_group.to_numpy(),'ape':ape})
    return {'rows':len(y),'groups':int(frame.split_group.nunique()),
            'MAE':float(np.mean(np.abs(pred-y))),'MAPE_percent':float(100*ape.mean()),
            'macro_group_MAPE_percent':float(100*details.groupby('group').ape.mean().mean()),
            'median_APE_percent':float(100*np.median(ape)),
            'p95_APE_percent':float(100*np.quantile(ape,.95))}
