#!/usr/bin/env python3
"""Versioned, opt-in downstream refresh. Does NOT repair or fill any labels.

Default is a plan. --execute requires an already reviewed repair manifest and
complete per-country labels/membership/coverage placed under a NEW data root.
"""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,argparse,hashlib,time,traceback,subprocess,threading
from pathlib import Path
import numpy as np,psutil
HERE=Path(__file__).resolve().parent
PIPE=Path(repository_path('code/paper'))
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
def save(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.partial');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def main():
 a=argparse.ArgumentParser();a.add_argument('--old-root',required=True);a.add_argument('--new-root',required=True);a.add_argument('--repair-manifest',required=True);a.add_argument('--execute',action='store_true');a.add_argument('--table-version',default='stage_after_label_repair');a.add_argument('--maps',action='store_true');args=a.parse_args()
 old=Path(args.old_root).resolve();new=Path(args.new_root).resolve();assert old!=new and old not in new.parents,'Use a separate sibling data version, never overwrite the current root or its children'
 manifest=json.loads(Path(args.repair_manifest).read_text());changed=manifest['changed_countries'];assert changed and len(changed)==len(set(changed));assert manifest.get('reviewed') is True,'Reviewed repair manifest required; this utility never approves classifications'
 plan=dict(changed_countries=changed,recompute=['settlement_global','settlement_statistics']+['sdi_country_'+c for c in changed]+['sdi_global','sdi_pca','csdi','sdi_statistics']+(['sdi_map_'+k for k in 'HMLC'] if args.maps else []),numeric_tables=['Table_1','Table_2'],metadata_refresh_tables=['Extended_Data_Table_2','Supplementary_Table_2','Supplementary_Table_3','Supplementary_Table_4'],forbidden_recompute=['2SFCA','CSEOA','national_Gini','country_configuration','health_GAM','development_GAM'],maps_if_not_rebuilt='marked stale, never presented as updated',mode='EXECUTE' if args.execute else 'PLAN_ONLY')
 new.mkdir(parents=True,exist_ok=True);save(new/'audit/label_refresh/plan.json',plan)
 if not args.execute:print(json.dumps(plan,ensure_ascii=False));return
 # New labels alone are insufficient: SDI retains city-unit multiplicity.
 for cid in changed:
  base=old/'01_reference_data/settlement'/cid;dest=new/'01_reference_data/settlement'/cid
  for name in ['settlement_index_R05km.npy','city_unit_membership_R05km.npz','coverage.json','unit_source_manifest.csv']:assert (dest/name).is_file(),f'Missing corrected dependency: {dest/name}'
  assert digest(base/'settlement_index_R05km.npy')!=digest(dest/'settlement_index_R05km.npy'),f'No actual label change: {cid}'
  z=np.load(dest/'settlement_index_R05km.npy',mmap_mode='r');oz=np.load(base/'settlement_index_R05km.npy',mmap_mode='r');assert z.shape==oz.shape and np.isin(z,[0,1,2,3]).all()
  units=np.load(dest/'city_unit_membership_R05km.npz');ix=units['local_index'];order=np.lexsort((units['unit_id'],ix));ordered=ix[order];first=np.r_[True,ordered[1:]!=ordered[:-1]];fi=order[first];assert np.array_equal(z[ix[fi]],units['zone'][fi]),'Corrected global labels must agree with first-city membership; overlapping secondary city labels retain original multiplicity'
  cov=json.loads((dest/'coverage.json').read_text());assert int(cov['missing_cells'])==int((z==0).sum()) and int(cov['n_cells'])==len(z)
 # Link only unchanged sources. Recomputed 03_SDI root products are NEVER linked:
 # original np.save writes directly, so a symlink would otherwise overwrite history.
 for sub in ['02_accessibility','04_Gini','05_population_quartiles','06_country_configuration','07_development_associations','08_health_associations']:
  (new/sub).mkdir(exist_ok=True)
  for f in (old/sub).iterdir():
   if f.name in ['settlement_accessibility_all_levels_R05km.csv','settlement_population_quantile_groups_R05km.csv']:continue
   target=new/sub/f.name
   if not target.exists():target.symlink_to(f,target_is_directory=f.is_dir())
 ref=new/'01_reference_data';ref.mkdir(exist_ok=True)
 for name in ['global_north_south_R05km.csv','CSEOA_parameters_R05km.json']:
  if not (ref/name).exists():(ref/name).symlink_to(old/'01_reference_data'/name)
 (new/'03_SDI/countries').mkdir(parents=True,exist_ok=True)
 for f in (old/'01_reference_data/settlement').iterdir():
  if f.name not in changed:
   dest=ref/'settlement'/f.name;dest.parent.mkdir(exist_ok=True)
   if not dest.exists():dest.symlink_to(f,target_is_directory=True)
 for f in (old/'03_SDI/countries').iterdir():
  dest=new/'03_SDI/countries'/f.name
  if f.name in changed:dest.mkdir(exist_ok=True)
  elif not dest.exists():dest.symlink_to(f,target_is_directory=True)
 sys.path.insert(0,str(PIPE));import common
 common.O=new;common.C=dict(common.C,output=str(new));import settlement_sdi as ss,derived_tasks as dt,base_tasks as bt
 statefile=new/'audit/label_refresh/state.json';old_status=json.loads(statefile.read_text()) if statefile.exists() else {};status={};dag={'settlement_global':([],ss.settlement_global),'settlement_statistics':(['settlement_global'],ss.settlement_statistics)}
 base_signature=hashlib.sha256(json.dumps([digest(args.repair_manifest)]+[digest(new/'01_reference_data/settlement'/cid/name) for cid in changed for name in ['settlement_index_R05km.npy','city_unit_membership_R05km.npz','coverage.json','unit_source_manifest.csv']]+[digest(PIPE/name) for name in ['common.py','settlement_sdi.py','derived_tasks.py','base_tasks.py']],sort_keys=True).encode()).hexdigest()
 for cid in changed:dag['sdi_country_'+cid]=([],lambda cid=cid:ss.sdi_country(cid))
 dag['sdi_global']=(['sdi_country_'+c for c in changed],dt.sdi_global);dag['sdi_pca']=(['sdi_global'],dt.sdi_pca);dag['csdi']=(['sdi_pca'],dt.csdi);dag['sdi_statistics']=(['csdi','settlement_global'],dt.sdi_statistics)
 if args.maps:
  for k in 'HMLC':dag['sdi_map_'+k]=(['csdi'],lambda k=k:dt.sdi_map(k))
 else:save(new/'audit/label_refresh/maps_not_updated.json',dict(status='STALE_OR_ABSENT',reason='--maps not selected; old maps are not linked into new data version'))
 stop=threading.Event()
 def guard():
  while not stop.wait(2):
   if psutil.Process().memory_info().rss>12*2**30 or psutil.virtual_memory().available<128*2**30:
    save(new/'audit/label_refresh/resource_stop.json',dict(reason='12GiB process or 128GiB system reserve'));os._exit(75)
 threading.Thread(target=guard,daemon=True).start()
 for key,(deps,func) in dag.items():
  fingerprint=hashlib.sha256(json.dumps([key,base_signature]+[status.get(d,{}).get('fingerprint') for d in deps]).encode()).hexdigest();oldrec=old_status.get(key,{})
  cached=oldrec.get('status')=='SUCCESS' and oldrec.get('fingerprint')==fingerprint and all(Path(f['path']).is_file() and Path(f['path']).stat().st_size==f['bytes'] and Path(f['path']).stat().st_mtime_ns==f['mtime_ns'] for f in oldrec.get('outputs',[])) and bool(oldrec.get('outputs'))
  if any(status[d]['status']!='SUCCESS' for d in deps):status[key]=dict(status='BLOCKED',dependencies=deps)
  elif cached:status[key]=oldrec
  else:
   try:
    outputs=func();status[key]=dict(status='SUCCESS',fingerprint=fingerprint,outputs=[dict(path=str(f),bytes=Path(f).stat().st_size,mtime_ns=Path(f).stat().st_mtime_ns) for f in outputs])
   except Exception:status[key]=dict(status='FAILED',reason=traceback.format_exc())
  save(new/'audit/label_refresh/state.json',status)
 if status['settlement_global']['status']=='SUCCESS':
  import pandas as pd
  cov=pd.read_csv(new/'01_reference_data/settlement_coverage_R05km.csv');missing=float(cov.missing_population.sum());pop=float(cov.population.sum());save(new/'audit/settlement_missing_population_summary.json',dict(population_missing=missing,population_total=pop,missing_fraction=missing/pop,countries_with_missing=cov.loc[cov.missing_cells>0,['country_id','missing_cells','missing_population']].to_dict('records')))
 # Rebuild numerical tables only when their metrics succeeded; unrelated table numbers
 # remain identical, but coverage/version footnotes must also reflect the new version.
 table_deps={'Table_1':['sdi_statistics','settlement_statistics'],'Table_2':['settlement_statistics']}
 for key in ['Table_1','Table_2','Extended_Data_Table_2','Supplementary_Table_2','Supplementary_Table_3','Supplementary_Table_4']:
  deps=table_deps.get(key,['settlement_global'])
  if any(status[d]['status']!='SUCCESS' for d in deps):status[key]=dict(status='BLOCKED',dependencies=deps)
  else:
   cp=subprocess.run([sys.executable,str(HERE/'table_pipeline.py'),'--source-root',str(new),'--version',args.table_version,'--previous',str(old/'11_paper_tables/stage_20261125_v1'),'--table',key,'--refresh']);status[key]=dict(status='SUCCESS' if cp.returncode==0 else 'FAILED',note='numeric refresh' if key in table_deps else 'same model/configuration results; only version and coverage metadata refreshed')
  save(new/'audit/label_refresh/state.json',status)
 stop.set()
if __name__=='__main__':main()
