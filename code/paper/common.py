
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64';os.environ['VSI_CACHE']='FALSE';os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import json,hashlib,csv,re,unicodedata
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;C=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'));O=Path(C['output']);S=Path(C['sensitivity']);I=Path(C['radius_input']);A=Path(C['archive']);BASE=Path(C['base']);B=262144
os.environ['MPLCONFIGDIR']=str(O/'logs/mpl_cache')
class Blocked(Exception):pass
def js(p,a):
 def clean(x):
  if isinstance(x,np.ndarray):return clean(x.tolist())
  if isinstance(x,np.generic):return clean(x.item())
  if isinstance(x,float) and not np.isfinite(x):return None
  if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
  if isinstance(x,(list,tuple)):return [clean(v) for v in x]
  return x
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(clean(a),ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8');t.replace(p)
def csvout(p,a,columns=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');f=a if isinstance(a,pd.DataFrame) else pd.DataFrame(a,columns=columns);f.to_csv(t,index=False,encoding='utf-8-sig');t.replace(p)
def read(p):return pd.read_csv(p,encoding='utf-8-sig')
def load(p):return np.load(p,mmap_mode='r')
def mem(p,shape,dtype='float64'):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);return np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
def blocks(n):
 for start in range(0,n,B):yield slice(start,min(n,start+B))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while chunk:=f.read(8*1024*1024):h.update(chunk)
 return h.hexdigest()
def norm(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())
def info():return json.loads((S/'audit/input_audit.json').read_text())
def country(c):return next(x for x in info()['countries'] if x['country_id']==c)
def par():return json.loads((S/'parameters/fit_5km.json').read_text())
def reference(name):
 matches=[p for p in (A/'reference_data').rglob(name) if p.is_file()]
 if not matches:raise Blocked('Missing archived reference: '+name)
 preferred=[p for p in matches if '/数据/数据来源/' in str(p)]
 if preferred:matches=preferred
 hashes={sha(p) for p in matches}
 if len(hashes)!=1:raise Blocked('Conflicting versions for '+name+': '+str(matches))
 return matches[0]
def selected_raw():return [load(S/f'arrays/raw_{k}.npy') for k in 'HML']
def national():return read(O/'02_accessibility/national_accessibility_wide_R05km.csv')
def long_name(k):return dict(H='High_Intensity_Sports_accessibility',M='Medium_Intensity_Sports_accessibility',L='Low_Intensity_Sports_accessibility',C='Composite_Accessibility')[k]
def input_sources(task):
 paths=[S/'integrity_summary.json',S/'audit/input_audit.json',S/'parameters/fit_5km.json',S/'parameters/quantiles_baseline_5km.json']
 if (O/'00_manifest/base_data_references.csv').exists():paths.extend(Path(p) for p in read(O/'00_manifest/base_data_references.csv').absolute_path)
 if task=='base':paths.extend(Path(z['path']) for z in info()['sources'])
 if task=='northsouth':paths.append(reference('ns_country_groups_used.csv'))
 dag=O/'00_manifest/task_dependencies.json'
 if dag.exists():paths.extend(O/'logs/receipts'/(k+'.json') for k in json.loads(dag.read_text()).get(task,[]))
 if task.startswith(('prepare_','model_')):
  kind=task.split('_')[1];cfg=O/'01_reference_data/model_inputs'/kind/'original_model_configuration.json'
  if cfg.exists():
   for k,v in json.loads(cfg.read_text()).items():
    if k.startswith('PATH_') and isinstance(v,str) and Path(v).is_file():paths.append(Path(v))
 if task.startswith('urban_'):
  country=task.split('_')[1];p=O/'01_reference_data/settlement'/country/'unit_source_manifest.csv';paths.append(BASE/'data/LongNTL_2022.tif')
  if p.exists():
   for q in read(p).itertuples(index=False):
    paths.extend([Path(q.template),Path(q.template).parent,Path(q.template).parent.parent]);paths.extend(Path(s['path']) for s in json.loads(q.sources_json))
 if task.startswith('sdi_map_'):paths.extend(S/'cache'/n for n in ['mapping_input_indices.npy','mapping_rows.npy','mapping_cols.npy','mapping_tile_offsets.npy']);paths.append(S/'audit/global_display_mapping.json')
 result=[]
 for p in sorted(set(paths)):
  if p.is_file() or p.is_dir():result.append(dict(path=str(p),type='directory' if p.is_dir() else 'file',bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p) if p.is_file() and p.stat().st_size<=20*1024**2 else None))
 return result
def ns():return read(O/'01_reference_data/global_north_south_R05km.csv').set_index('country_id')['NS'].to_dict()
def aggregate_records(metric_values,pop,zones=None,metrics=None,scales=None,units=None,intervals=None):
 """Country-contiguous, blockwise population statistics. Unknown settlement never silently becomes rural."""
 m=info();groups=ns();sums={};hist={} if intervals is not None else None
 for c in m['countries']:
  for sl0 in blocks(c['n_common']):
   sl=slice(c['offset']+sl0.start,c['offset']+sl0.stop);w=np.asarray(pop[sl]);settle=np.asarray(zones[sl]) if zones is not None else None;vals=metric_values(sl)
   selectors=[('All',np.ones(len(w),bool))] if settle is None else [('All',np.ones(len(w),bool))]+[(label,settle==i) for i,label in [(0,'Unclassified'),(1,'Rural'),(2,'Suburban'),(3,'Urban')]]
   for level,region in [('country',c['country_id']),('continent',c['continent']),('global','Global'),('north_south',groups[c['country_id']])]:
    for settlement,sm in selectors:
     if not sm.any():continue
     for j,v in enumerate(vals):
      ok=sm&np.isfinite(v);ww=w[ok];vv=v[ok];key=(level,region,settlement,metrics[j],scales[j],units[j]);d=sums.setdefault(key,np.zeros(4));d+=np.array([ww.sum(),np.dot(vv,ww),len(vv),w[sm].sum()])
      if intervals is not None:
       bins=np.digitize(vv,intervals,right=False)
       if len(intervals)==3 and np.array_equal(intervals,[.5,1.,1.2]):bins=np.where(vv==1.2,2,bins)
       hh=np.bincount(bins,weights=ww,minlength=len(intervals)+1);hist.setdefault(key,np.zeros(len(intervals)+1));hist[key]+=hh
 out=[]
 for key,v in sums.items():
  level,region,settlement,metric,scale,unit=key;d=dict(level=level,region=region,settlement=settlement,metric=metric,transformation=scale,mean=float(v[1]/v[0]) if v[0]>0 else np.nan,effective_population=v[0],weighted_sum=v[1],valid_cells=int(v[2]),population_in_scope=v[3],statistical_denominator='original population count',unit=unit,radius_m=5000,version='updated_5km_v2')
  if hist is not None:
   for i,count in enumerate(hist[key]):d['bin'+str(i)+'_population']=count;d['bin'+str(i)+'_share']=count/v[0] if v[0]>0 else np.nan
  out.append(d)
 return pd.DataFrame(out)
