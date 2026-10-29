"""Train your Transformer on measured per-scene data; public + local supported.
Training does not inspect test targets for model selection. No pretrained weights.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,platform,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from data_pipeline import (load_dataset,assign_groups,split_data,median_cells,Encoder,
                           CATEGORICAL,CONTEXT_CATEGORICAL,metrics,raw_features,workload_key)
from prepare_dataset import METRICS,NUMERIC,CONTEXT_FIELDS,GPU_CATEGORICAL,digest
from performance_model import ModelConfig,PerformanceModel

def write_json(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def read_table(p):return pd.read_csv(p,keep_default_na=False,dtype={'blender_version':str,'blender_build_hash':str,'script_label':str})
def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def serializable(value):
    if isinstance(value,Path):return str(value)
    if isinstance(value,list):return [serializable(x) for x in value]
    if isinstance(value,dict):return {k:serializable(v) for k,v in value.items()}
    return value
def run_manifest(a):
    files=[]
    for directory in a.datasets:
        for name in [f'{a.metric}.csv.gz','configurations.csv.gz','audit.json']:
            path=Path(directory)/name
            if path.exists():files.append({'path':str(path),'sha256':file_sha256(path)})
    source=Path(__file__).parent
    for name in ['train_model.py','data_pipeline.py','prepare_dataset.py','performance_model.py',
                 'sources/gpu_reference_specs_v3.csv']:
        path=source/name
        if path.exists():files.append({'path':str(path),'sha256':file_sha256(path)})
    return {'arguments':serializable(vars(a)),'seed':a.seed,
        'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
            'pandas':pd.__version__,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),
            'cuda_device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        'files':files,'deterministic_cuda_guaranteed':False}
def device_of(name):
    if name=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu')
    return name

def predict_arrays(model,encoder,frame,mu,scale,device,batch=1024):
    x,c=encoder.transform(frame);out=[];model.eval()
    with torch.no_grad():
        for i in range(0,len(x),batch):
            z=model(torch.tensor(x[i:i+batch],device=device),torch.tensor(c[i:i+batch],device=device))
            out.append((z.cpu().numpy()*scale+mu))
    return np.exp(np.clip(np.concatenate(out),-20,35)) if out else np.array([])

def selected_data(a):
    d=load_dataset(a.datasets,a.metric);report={'stored_scene_rows':len(d)}
    if not a.allow_unverified_context:
        report['missing_checksum_rows_not_used_for_this_training']=int((~d.context_verified).sum());d=d[d.context_verified].copy()
    if a.coverage=='informative':
        low=d.specification_status.eq('LOW_HARDWARE_EVIDENCE')
        report['low_hardware_evidence_rows_not_used_for_this_training']=int(low.sum());d=d[~low].copy()
    if a.device_kind:d=d[d.device_kind.isin(a.device_kind)].copy()
    if a.backend:d=d[d.backend.isin(a.backend)].copy()
    if a.versions:d=d[d.blender_version.isin(a.versions)].copy()
    # Diagnostic caps are explicit, deterministic and do not inspect scores.
    if a.max_configurations:
        cfg=d[['configuration_id','device_kind']].drop_duplicates()
        rng=np.random.default_rng(a.seed);per=max(1,a.max_configurations//max(cfg.device_kind.nunique(),1));chosen=[]
        for _,g in cfg.groupby('device_kind'):
            chosen.extend(rng.choice(g.configuration_id.to_numpy(),size=min(per,len(g)),replace=False))
        d=d[d.configuration_id.isin(chosen)].copy();report['diagnostic_max_configurations']=a.max_configurations
    d=assign_groups(d,a.split);parts=split_data(d,a.seed)
    report.update(selected_scene_rows=len(d),cross_partition_submission_rows_removed=len(d)-sum(len(x) for x in parts.values()),split_mode=a.split,metric=a.metric,
        device_kind_filter=a.device_kind,
        counts_by_backend=d.backend.value_counts().to_dict(),
        partitions={k:{'scene_rows':len(f),'configurations':int(f.configuration_id.nunique()),'groups':int(f.split_group.nunique())} for k,f in parts.items()})
    return parts,report

def train(a):
    if not 0 <= a.hardware_category_dropout < 1:
        raise ValueError('--hardware-category-dropout must be in [0, 1)')
    torch.set_num_threads(a.threads);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    parts,report=selected_data(a)
    print(json.dumps(report,indent=2),flush=True)
    if a.inspect_only:return
    if a.out is None:raise ValueError('--out required')
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('Use a new run folder')
    a.out.mkdir(parents=True,exist_ok=True)
    write_json(a.out/'run_manifest.json',run_manifest(a))
    trainrows=parts['train'];tr=median_cells(trainrows) if a.aggregation=='median' else trainrows.copy()
    hardware_categories={'none':[],'architecture':['gpu_architecture'],'all':GPU_CATEGORICAL}[a.hardware_categories]
    encoder=Encoder([*CONTEXT_CATEGORICAL,*hardware_categories]).fit(tr);va=parts['validation'];mask=encoder.supported(va)
    report['validation_unknown_context_rows']=int((~mask).sum());va=va.loc[mask].copy()
    if va.empty:raise ValueError('No supported validation context; collect comparable measurements or revise predeclared experiment')
    x,c=encoder.transform(tr)
    count=tr.groupby('split_group').split_group.transform('size').to_numpy(float);weights=1/count;weights/=weights.mean()
    target=np.log(tr.target_value.to_numpy(float));mu=float(np.average(target,weights=weights));scale=max(float(np.sqrt(np.average((target-mu)**2,weights=weights))),1e-6)
    z=((target-mu)/scale).astype('float32')
    config=ModelConfig(x.shape[1],[len(encoder.vocab[k]) for k in encoder.categorical],a.d_model,a.heads,a.layers,a.dropout)
    dev=device_of(a.device);model=PerformanceModel(config).to(dev)
    loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(c),torch.tensor(z),torch.tensor(weights.astype('float32'))),batch_size=a.batch_size,shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    best=float('inf');best_epoch=0;history=[];start=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        model.train();total=0.;n=0
        for xn,xc,y,w in loader:
            xn,xc,y,w=[t.to(dev) for t in (xn,xc,y,w)]
            if a.hardware_category_dropout and hardware_categories:
                xc=xc.clone();drop_mask=torch.rand(len(xc),device=dev)<a.hardware_category_dropout
                for name in hardware_categories:xc[drop_mask,encoder.categorical.index(name)]=0
            opt.zero_grad(set_to_none=True);p=model(xn,xc)
            loss=(torch.nn.functional.smooth_l1_loss(p,y,reduction='none')*w).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            total+=float(loss.detach())*len(y);n+=len(y)
        vp=predict_arrays(model,encoder,va,mu,scale,dev)
        errors=pd.DataFrame({'group':va.split_group.to_numpy(),'e':np.abs(np.log(vp)-np.log(va.target_value.to_numpy(float)))})
        score=float(errors.groupby('group').e.mean().mean())
        history.append({'epoch':epoch,'training_loss':total/n,'validation_macro_log_mae':score})
        print(f'epoch={epoch} loss={total/n:.5f} validation_log_mae={score:.5f}',flush=True)
        if score<best-1e-6:
            best=score;best_epoch=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=a.patience:break
    model.load_state_dict(state)
    encoder.save(a.out/'encoder.json');torch.save(state,a.out/'weights.pt')
    info={'model_config':model.configuration(),'target_mean':mu,'target_scale':scale,'metric':a.metric,
        'unit':'samples/min' if a.metric=='samples_per_minute' else 'seconds','higher_is_better':a.metric=='samples_per_minute',
        'split':a.split,'coverage':a.coverage,'aggregation':a.aggregation,'best_epoch':best_epoch,
        'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.perf_counter()-start,
        'categorical_features':encoder.categorical,
        'hardware_categories':a.hardware_categories,
        'hardware_category_dropout':a.hardware_category_dropout,
        'trained_device_kinds':sorted(tr.device_kind.unique().tolist()),
        'trained_backend_kind_pairs':tr[['backend','device_kind']].drop_duplicates().values.tolist(),
        'scope':'Predicted measured scene outcome, not arbitrary-PC simulation; missing hardware may yield no useful prediction.',
        'no_product_names_as_predictors':True,'test_not_used_for_selection':True}
    write_json(a.out/'model_info.json',info);write_json(a.out/'split_report.json',report)
    pd.DataFrame(history).to_csv(a.out/'history.csv',index=False)
    # Data and split identities are explicit for reproducibility; targets never used to pick best checkpoint.
    for label,f in parts.items():f.to_csv(a.out/f'{label}_rows.csv.gz',index=False)
    tr.to_csv(a.out/'training_cells.csv.gz',index=False)
    vp=predict_arrays(model,encoder,va,mu,scale,dev);save_evaluation(a.out,'validation',va,vp,report['validation_unknown_context_rows'])
    example=va.head(12).drop(columns=['target_value','measurement_id','submission_id','source','created_at'],errors='ignore')
    example.to_csv(a.out/'prediction_inputs.csv',index=False)
    print('Saved:',a.out,'Test metrics are NOT computed during train.')

def save_evaluation(out,label,frame,pred,unsupported=0):
    r=metrics(frame,pred);r['unsupported_context_rows']=unsupported;r['by_backend']={};r['by_coverage']={}
    values=frame.copy();values['prediction']=pred
    for col,target in [('backend','by_backend'),('specification_status','by_coverage')]:
        for name,g in values.groupby(col):r[target][str(name)]=metrics(g,g.prediction)
    write_json(out/f'{label}_metrics.json',r);values.to_csv(out/f'{label}_predictions.csv.gz',index=False)

def load_bundle(run,device='cpu'):
    run=Path(run);info=json.loads((run/'model_info.json').read_text());encoder=Encoder.load(run/'encoder.json')
    model=PerformanceModel(ModelConfig(**info['model_config']))
    model.load_state_dict(torch.load(run/'weights.pt',map_location='cpu',weights_only=True));model.to(device).eval()
    return model,encoder,info,device

def evaluate(a):
    model,enc,info,dev=load_bundle(a.run,device_of(a.device));f=read_table(a.run/f'{a.split}_rows.csv.gz')
    mask=enc.supported(f);n=int((~mask).sum());f=f[mask].copy()
    if f.empty:raise ValueError('No supported test context')
    pred=predict_arrays(model,enc,f,info['target_mean'],info['target_scale'],dev)
    save_evaluation(a.run,a.split,f,pred,n);print((a.run/f'{a.split}_metrics.json').read_text())

def predict_dataframe(bundle,frame,allow_low_evidence=False):
    model,enc,info,dev=bundle;d=frame.copy().reset_index(drop=True)
    for c in CONTEXT_FIELDS+['os','device_kind']:
        if c not in d:raise ValueError('Prediction requires explicit context field '+c)
    if not d.metric.eq(info['metric']).all():raise ValueError('Metric does not match this model')
    d['workload_key']=workload_key(d)
    # Never trust a stale supplied context key if actual conditions were edited.
    d['context_key']=[digest({k:str(r[k]) for k in CONTEXT_FIELDS}) for _,r in d.iterrows()]
    raw=raw_features(d);ok=enc.supported(d)
    d['predicted_value']=np.nan;d['status']=np.where(ok,'CAUTION_ESTIMATE','UNSUPPORTED_CONTEXT');d['notes']=''
    for i,row in d.iterrows():
        vals=raw.iloc[i];cpu=row.device_kind in ('CPU','MIXED');gpu=row.device_kind in ('GPU','MIXED')
        trained=set(info.get('trained_device_kinds',[]))
        if trained and row.device_kind not in trained:
            ok[i]=False;d.loc[i,'status']='UNSUPPORTED_DEVICE_KIND'
            d.loc[i,'notes']='This run was not trained for device_kind='+str(row.device_kind)+'.'
        insufficient=(cpu and vals[['selected_cpu_cores','selected_cpu_threads']].isna().any()) or (gpu and vals[['gpu_fp32_tflops_sum','gpu_bandwidth_gb_s_sum','gpu_vram_gb_min']].isna().any())
        if insufficient:
            d.loc[i,'notes']='Insufficient selected-device specifications; host CPU alone does not identify GPU capability.'
            if not allow_low_evidence:ok[i]=False;d.loc[i,'status']='INSUFFICIENT_HARDWARE'
            else:d.loc[i,'status']='LOW_EVIDENCE_EXPERIMENT_ONLY'
        elif cpu:d.loc[i,'notes']+=' CPU topology alone may not distinguish architectures, caches or clock behavior.'
        if gpu:
            missing_rt=[c for c in ['gpu_rt_cores_sum','gpu_rt_capable_count'] if c in enc.numeric and pd.isna(vals[c])]
            if missing_rt:d.loc[i,'notes']+=' Missing RT evidence: '+','.join(missing_rt)+'.'
            unseen=[c for c in GPU_CATEGORICAL if c in enc.categorical and str(row.get(c) or 'UNKNOWN') not in enc.vocab[c]]
            if unseen:d.loc[i,'notes']+=' Unseen hardware categories use numeric fallback: '+','.join(unseen)+'.'
        for c,s in enc.stats.items():
            value=vals[c]
            if pd.notna(value) and (value<s['minimum'] or value>s['maximum']):
                d.loc[i,'notes']+=' Outside training range: '+c+'.'
                if ok[i]:d.loc[i,'status']='OUT_OF_RANGE_CAUTION'
        extra=[c for c in NUMERIC if c not in enc.numeric and c in d and pd.notna(pd.to_numeric(pd.Series([row.get(c)]),errors='coerce').iloc[0])]
        if extra:d.loc[i,'notes']+=' No training coverage for: '+','.join(extra)+'.'
    if ok.any():d.loc[ok,'predicted_value']=predict_arrays(model,enc,d.loc[ok],info['target_mean'],info['target_scale'],dev)
    d['unit']=info['unit'];d['higher_is_better']=info['higher_is_better']
    return d

def plot(a):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=a.run/'figures';out.mkdir(exist_ok=True)
    h=pd.read_csv(a.run/'history.csv')
    for column in ['training_loss','validation_macro_log_mae']:
        fig,ax=plt.subplots();ax.plot(h.epoch,h[column]);ax.set(xlabel='Epoch',ylabel=column);fig.tight_layout();fig.savefig(out/f'{column}.png',dpi=140);plt.close(fig)
    path=a.run/f'{a.split}_predictions.csv.gz'
    if path.exists():
        f=read_table(path)
        if len(f)>10000:f=f.sample(10000,random_state=0)
        fig,ax=plt.subplots();ax.scatter(f.target_value,f.prediction,s=5,alpha=.3)
        low=min(f.target_value.min(),f.prediction.min());high=max(f.target_value.max(),f.prediction.max());ax.plot([low,high],[low,high],linestyle='--')
        ax.set(xlabel='Measured scene value',ylabel='Predicted scene value',xscale='log',yscale='log');fig.tight_layout();fig.savefig(out/f'{a.split}_scatter.png',dpi=140);plt.close(fig)
    print('Figures:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    t=s.add_parser('train');t.add_argument('--datasets',type=Path,nargs='+',required=True)
    t.add_argument('--metric',choices=METRICS,default='samples_per_minute');t.add_argument('--out',type=Path)
    t.add_argument('--split',choices=['hardware','configuration'],default='hardware')
    t.add_argument('--coverage',choices=['all','informative'],default='informative')
    t.add_argument('--device-kind',choices=['CPU','GPU','MIXED'],nargs='+')
    t.add_argument('--hardware-categories',choices=['none','architecture','all'],default='all')
    t.add_argument('--hardware-category-dropout',type=float,default=0.0)
    t.add_argument('--allow-unverified-context',action='store_true')
    t.add_argument('--backend',nargs='+');t.add_argument('--versions',nargs='+');t.add_argument('--max-configurations',type=int)
    t.add_argument('--inspect-only',action='store_true');t.add_argument('--aggregation',choices=['median','rows'],default='median')
    t.add_argument('--seed',type=int,default=42);t.add_argument('--epochs',type=int,default=100);t.add_argument('--patience',type=int,default=15)
    t.add_argument('--batch-size',type=int,default=128);t.add_argument('--d-model',type=int,default=32);t.add_argument('--heads',type=int,default=4)
    t.add_argument('--layers',type=int,default=2);t.add_argument('--dropout',type=float,default=.1);t.add_argument('--lr',type=float,default=.0003)
    t.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');t.add_argument('--threads',type=int,default=2)
    e=s.add_parser('evaluate');e.add_argument('--run',type=Path,required=True);e.add_argument('--split',choices=['validation','test'],default='test');e.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    g=s.add_parser('plot');g.add_argument('--run',type=Path,required=True);g.add_argument('--split',choices=['validation','test'],default='validation')
    z=s.add_parser('predict');z.add_argument('--run',type=Path,required=True);z.add_argument('--inputs',type=Path,required=True);z.add_argument('--output',type=Path,required=True);z.add_argument('--allow-low-evidence',action='store_true')
    a=p.parse_args()
    if a.command=='train':train(a)
    elif a.command=='evaluate':evaluate(a)
    elif a.command=='plot':plot(a)
    else:
        f=read_table(a.inputs);out=predict_dataframe(load_bundle(a.run),f,a.allow_low_evidence);out.to_csv(a.output,index=False);print(out[['predicted_value','unit','status','notes']].to_string(index=False))
if __name__=='__main__':main()
