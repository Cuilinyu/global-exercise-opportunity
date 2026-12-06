"""Independent, restartable figure tasks. Run under the existing resource slice."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import argparse,json,hashlib,fcntl,os,sys,subprocess,time,traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS']:os.environ[k]='1'
import psutil
C=Path(__file__).parent;O=Path(repository_path('outputs/SEOA_paper_updated_5km_v2'));R=O/'12_paper_figures';S=O.parent/'CSEOA_radius_sensitivity_v1/integration_v2'
TASKS={**{k:['statistical_figures.py','--task',k] for k in ['Fig4','Fig5','Supp3','Supp4','Supp5','ED2','Supp_radius_sensitivity']},'maps':['map_pipeline.py'],'components':['figure_components.py'],'Fig2e':['national_configuration.py']}
# Adjacent-radius revision: preserve the historical renderer and its outputs.
RADIUS_REVISION=R/'revisions/20261126_adjacent_radius_v1'
TASKS['Supp_radius_sensitivity']=['radius_sensitivity_adjacent.py','--input-root',str(S),'--output-dir',str(RADIUS_REVISION),'--font-dir',str(C/'fonts')]
def sources(task):
 p=[C/TASKS[task][0],C/'figure_style_inventory.json']
 if task in ['Fig4','Fig5','Supp3','Supp4','Supp5']:p+=list((O/('07_development_associations' if task=='Fig4' else '08_health_associations')).rglob('*.csv'))+list((O/('07_development_associations' if task=='Fig4' else '08_health_associations')).rglob('*parameters.json'))
 elif task=='maps':p+=list((C/'original_maps').glob('*.py'))+list((O/'03_SDI').glob('Global_*.tif'))+[S/f'spatial/Global_{k}SEOA_five_radii.tif' for k in 'HML']+[S/'spatial/Global_CSEOA_baseline_5km.tif']
 elif task=='Fig2e':p+=[C/'configuration_palette.json',O/'06_country_configuration/national_accessibility_configuration_R05km.csv',Path(repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg'))]
 elif task=='ED2':p+=list((O/'04_Gini').glob('*.csv'))+[O/'02_accessibility/settlement_accessibility_all_levels_R05km.csv']
 elif task=='Supp_radius_sensitivity':p+=list((S/'plot_data').glob('*.csv'))+list((S/'statistics').glob('*.csv'))
 else:p+=list((C/'original_stats').glob('*.py'))+[O/'03_SDI/global_CSDI_R05km.npy',S/'cache/population.npy',O/'01_reference_data/settlement_index_R05km.npy',S/'audit/input_audit.json',O/'03_SDI/SDI_all_levels_R05km.csv',O/'01_reference_data/model_inputs/cphi/prepared_country_data.csv']
 return sorted(set(p))
def signature(task):
 data=[]
 for p in sources(task):
  st=p.stat();data.append({'file':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if st.st_size<20*1024**2 else None})
 return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),data
def status(task):
 if task=='Supp_radius_sensitivity':
  receipt=RADIUS_REVISION/'render_receipt.json'
  if not receipt.exists():return False
  d=json.loads(receipt.read_text())
  return d.get('status')=='SUCCESS_RENDERED' and d.get('script_sha256')==hashlib.sha256((C/'radius_sensitivity_adjacent.py').read_bytes()).hexdigest()
 file='map_state.json' if task=='maps' else 'component_state.json' if task=='components' else 'configuration_state.json' if task=='Fig2e' else 'statistical_state.json'
 d=json.loads((R/'logs'/file).read_text())
 if task=='components':return all(v['status'].startswith('SUCCESS') for v in d.values())
 if task in ['maps','Fig2e']:return d['status'].startswith('SUCCESS')
 return d.get(task,{}).get('status','').startswith('SUCCESS')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['run','status']);ap.add_argument('--task',action='append',choices=list(TASKS));ap.add_argument('--retry-failed',action='store_true');ap.add_argument('--force',action='store_true');args=ap.parse_args();statefile=R/'logs/figure_runner_state.json';state=json.loads(statefile.read_text()) if statefile.exists() else {}
 if args.action=='status':print(json.dumps(state,indent=2));return
 lock=(R/'logs/figure_runner.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Existing figure runner active; no duplicate launch')
 for key in args.task or TASKS:
  try:
   sig,inputs=signature(key);old=state.get(key,{})
   if not args.force and old.get('fingerprint')==sig and old.get('status')=='SUCCESS_RENDERED_QA_PENDING':continue
   if not args.retry_failed and old.get('fingerprint')==sig and old.get('status')=='FAILED':continue
   if psutil.virtual_memory().available<128*1024**3:state[key]={'status':'RESOURCE_WAIT','reason':'system available below128GiB'};continue
   state[key]={'status':'RUNNING','fingerprint':sig,'inputs':inputs,'started':time.time()};statefile.write_text(json.dumps(state,indent=2));t=time.perf_counter()
   with (R/'logs'/f'{key}_render.log').open('a') as log:result=subprocess.run([sys.executable]+[str(C/TASKS[key][0])]+TASKS[key][1:],cwd=C,stdout=log,stderr=log)
   okay=result.returncode==0 and status(key);state[key].update(status='SUCCESS_RENDERED_QA_PENDING' if okay else 'FAILED',elapsed_seconds=time.perf_counter()-t,returncode=result.returncode)
  except Exception as e:state[key]={'status':'FAILED','error':str(e),'traceback':traceback.format_exc()}
  finally:statefile.write_text(json.dumps(state,indent=2))
if __name__=='__main__':main()
