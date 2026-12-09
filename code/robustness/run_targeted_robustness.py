
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys,json,time,traceback,hashlib,resource,threading
import psutil
ROOT=Path(repository_path('code/paper'))
OUT=Path(repository_path('outputs/SEOA_paper_updated_5km_v2/audit/robustness_revision_20261126'))
OUT.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'mpl_cache')
sys.path.insert(0,str(ROOT))
import model_adapter as a
import numpy as np,pandas as pd
from common import O,S,I,csvout,js,sha,read
assert not (OUT/'complete.json').exists(),'Completed outputs already exist; do not rerun'
resource.setrlimit(resource.RLIMIT_AS,(15*1024**3,15*1024**3))
start=time.time();metrics={'peak_rss_gib':0.,'peak_project_rss_gib':0.,'minimum_available_gib':9999.};stop=threading.Event();errors={};status={}
def guard():
 available=psutil.virtual_memory().available/1024**3;rss=psutil.Process().memory_info().rss/1024**3
 project=rss
 for p in psutil.process_iter(['pid','cmdline','memory_info']):
  try:
   if p.pid!=os.getpid() and any(str(_repo_root) in x and any(k in x.replace('\\','/') for k in ['code/paper','SEOA_paper_updated','code/accessibility','code/cseoa']) for x in p.info['cmdline'] or []):project+=p.info['memory_info'].rss/1024**3
  except (psutil.NoSuchProcess,psutil.AccessDenied):pass
 metrics['peak_rss_gib']=max(metrics['peak_rss_gib'],rss);metrics['peak_project_rss_gib']=max(metrics['peak_project_rss_gib'],project);metrics['minimum_available_gib']=min(metrics['minimum_available_gib'],available)
 if available<128 or rss>12 or project>24:raise RuntimeError(f'Resource safeguard: available={available}, RSS={rss}, project={project}')
def monitor():
 while not stop.wait(.5):
  try:guard()
  except Exception as exc:errors['resource']=str(exc)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
def stage(name,fn):
 guard();then=time.time();print(name,'START',flush=True)
 try:fn();status[name]={'status':'SUCCESS','seconds':time.time()-then}
 except Exception as exc:status[name]={'status':'FAILED','seconds':time.time()-then,'error':str(exc),'traceback':traceback.format_exc()};print(traceback.format_exc(),flush=True)
 js(OUT/'task_status.json',status);print(name,status[name]['status'],flush=True)
sources={}
def source(p):sources[str(p)]=sha(p)
for which in ['life','obesity']:
 source(O/'01_reference_data/model_inputs'/which/'prepared_country_data.csv');source(ROOT/'original_models'/a.NAMES[which])
source(ROOT/'model_adapter.py');source(Path(__file__))
def compare_design(which,m,df):
 if which=='life':data,X,y,*_=m.build_model_arrays(df,'Composite_Accessibility',use_adjusted_access=False)
 else:data,X,y,*_=m.build_model_arrays(df,'Composite_Accessibility')
 saved=read(O/'08_health_associations'/which/'model_0_R05km/complete_design_matrix_R05km.csv')
 assert data.Standard_Country.tolist()==saved.Standard_Country.tolist()
 np.testing.assert_allclose(X,saved[[f'X_{j}' for j in range(X.shape[1])]],rtol=1e-12,atol=1e-12)
 np.testing.assert_allclose(y,saved.Y_model,rtol=1e-12,atol=1e-12)
 js(OUT/f'{which}_design_validation.json',{'matches_existing_new_5km_design':True,'n':len(y),'maximum_absolute_difference':float(np.max(np.abs(X-saved[[f'X_{j}' for j in range(X.shape[1])]].to_numpy())))})
 return data,X,y
def uhc():
 m=a.module('life',OUT/'life_module');df=read(O/'01_reference_data/model_inputs/life/prepared_country_data.csv');compare_design('life',m,df)
 allrows=[]
 for access in ['Composite_Accessibility','High_Intensity_Sports_accessibility','Medium_Intensity_Sports_accessibility','Low_Intensity_Sports_accessibility']:
  guard();rows=m.uhc_sensitivity_rows(df,access,'All_Countries');assert rows and all(x.get('Status')=='OK' for x in rows),rows
  allrows.extend(rows)
 csvout(OUT/'UHC_sensitivity_R05km.csv',allrows)
 required=['LifeExpectancy','Composite_Accessibility','Development_PC1','UHC_Index','Continent'];complete=df.dropna(subset=required).copy();csvout(OUT/'UHC_complete_country_input_R05km.csv',complete)
 js(OUT/'UHC_configuration.json',{'formula':'s(accessibility)+s(Development_PC1)+s(UHC); supplementary +continent fixed effects','cv_folds':m.CV_FOLDS,'cv_seed':m.CV_RANDOM_STATE,'original_function':'uhc_sensitivity_rows','UHC_year_counts':complete.UHC_Data_Year.value_counts(dropna=False).to_dict(),'N':len(complete),'original_reference_PC1_retained':True})
def obesity():
 m=a.module('obesity',OUT/'obesity_module');df=read(O/'01_reference_data/model_inputs/obesity/prepared_country_data.csv');data,X,y=compare_design('obesity',m,df)
 replicas=[];original_curve=m.sorted_partial_curve;original_fit=m.fit_gam_matrix
 def fit(xx,yy):
  guard()
  if errors:raise RuntimeError(str(errors))
  return original_fit(xx,yy)
 def curve(gam,term,yy):
  out=original_curve(gam,term,yy);cx,cy,*_=out;shape,*_=m.curve_shape_from_derivative(cx,cy);idx=np.nanargmin(cy) if shape=='U-shaped' else np.nanargmax(cy)
  replicas.append({'replicate_valid_index':len(replicas)+1,'shape':shape,'turning_point_x':float(cx[int(idx)]),'grid_min':float(cx.min()),'grid_max':float(cx.max()),'endpoint_extremum':int(idx) in [0,len(cx)-1]});return out
 m.fit_gam_matrix=fit;m.sorted_partial_curve=curve
 rows=m.bootstrap_turning_point_rows(df,'Composite_Accessibility','All_Countries');assert len(rows)==1 and rows[0]['Bootstrap_N_Valid']>0
 csvout(OUT/'obesity_turning_point_bootstrap_R05km.csv',rows);csvout(OUT/'obesity_bootstrap_replicates_R05km.csv',replicas)
 js(OUT/'obesity_bootstrap_configuration.json',{'requested':m.BOOTSTRAP_TURNING_POINT_N,'seed':m.BOOTSTRAP_RANDOM_STATE,'original_function':'bootstrap_turning_point_rows','formula':'log(obesity) ~ s(CSEOA)+s(Development_PC1)','sample_n':len(y),'x_min':float(X[:,0].min()),'x_max':float(X[:,0].max()),'quantiles_include_all_successful_curve_shapes':True,'non_inverted_U_extrema_not_interpreted_as_turning_points':True,'replicate_count':len(replicas)})
def gini():
 p=I/'summary/global_national_seoa_gini.csv';source(p);g=read(p);g=g[(g.radius_m==5000)&(g.intensity=='H')].copy();assert len(g)==186
 csvout(OUT/'Gini_existing_scope_by_country_R05km.csv',g[['country_id','country','population','gini_population','overlap_cells','buffer_only_cells']])
 path=Path(repository_path('code/accessibility/run.py'));source(path);lines=path.read_text().splitlines();(OUT/'Gini_implementation_excerpt.txt').write_text('\n'.join(f'{i+1}: {lines[i]}' for i in range(140,162)),encoding='utf8')
 audit=json.loads((S/'audit/input_audit.json').read_text());countries=audit['countries']
 js(OUT/'Gini_scope_evidence.json',{'scope':'original city/administrative processing unit interiors; NOT urban settlement class only','weight_formula':'q_i = WorldPop population_i * number of original city polygons strictly containing its centre','zero_seoa_retained':True,'buffer_only_weight':0,'overlap_multiplicity_explicit_legacy_convention':True,'new_bug_not_inferred_from_multiplicity_alone':True,'n_countries':len(g),'overlap_cells_sum_country_counts':int(g.overlap_cells.sum()),'buffer_only_cells_sum_country_counts':int(g.buffer_only_cells.sum()),'population_sum_original_country_arrays':float(g.population.sum()),'gini_population_sum_with_multiplicity':float(g.gini_population.sum()),'existing_spatial_audit_validation':'integration_v2 pipeline verifies geometry multiplicity and gini_population from saved results; no new full spatial audit','original_audit_countries':len(countries)})
stage('UHC_sensitivity',uhc)
stage('obesity_turning_point_bootstrap',obesity)
stage('Gini_scope_evidence',gini)
stop.set();thread.join(timeout=2);guard();metrics['elapsed_seconds']=time.time()-start;metrics['single_process']=True;metrics['threads_per_library']=1;metrics['GPU']=False;metrics['guard_errors']=errors
js(OUT/'resources.json',metrics);js(OUT/'source_manifest.json',sources)
if all(v['status']=='SUCCESS' for v in status.values()) and not errors:js(OUT/'complete.json',{'success':True,'new_2sfca_runs':0,'existing_results_overwritten':False})
print(json.dumps(status,ensure_ascii=False),flush=True)

