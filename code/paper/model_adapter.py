"""Load original mathematical functions without main(), mkdir loops or plotting calls."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import ast,types,sys
NAMES={'development':'development_conditions_to_SEO_unified_SVG_v2.py','cphi':'SEO_to_CPHI_distance_unified_SVG.py','life':'SEO_to_life_expectancy_unified_SVG_v2.py','obesity':'SEO_to_obesity_unified_SVG_v2.py','inactivity':'SEO_to_physical_inactivity_unified_SVG_v2.py','exporter':'export_gam_trend_diagnostics.py'}
def country_mapper():
 from difflib import SequenceMatcher
 p=ROOT/'original_models'/NAMES['cphi'];tree=ast.parse(p.read_text(encoding='utf-8-sig'));nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='COUNTRY_MAPPING' for t in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name in ['clean_country','standard_country'])];env=dict(np=np,pd=pd,re=re,SequenceMatcher=SequenceMatcher);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),env);return env['standard_country']
def module(which,work):
 path=ROOT/'original_models'/NAMES[which];tree=ast.parse(path.read_text(encoding='utf-8-sig'));nodes=[x for x in tree.body if isinstance(x,(ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign,ast.FunctionDef,ast.ClassDef))];name='archived_'+which;mod=types.ModuleType(name);mod.__file__=str(path);sys.modules[name]=mod;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),mod.__dict__)
 work=Path(work);work.mkdir(parents=True,exist_ok=True)
 for k,v in list(vars(mod).items()):
  if k.startswith('PATH_') and isinstance(v,str):
   basename=v.replace('\\','/').split('/')[-1]
   if basename=='global_national_accessibility_combined(no grass).csv':setattr(mod,k,str(O/'02_accessibility/model_exposure_long_R05km.csv'))
   elif basename=='national_accessibility_with_CSEOA.xlsx':setattr(mod,k,'FORBIDDEN_LEGACY_EXPOSURE')
   else:setattr(mod,k,str(reference(basename)))
  elif k in ['OUTPUT_DIR','TABLE_DIR','FIG_DIR','HEATMAP_DIR']:setattr(mod,k,str(work))
 if which!='exporter':
  if hasattr(mod,'ACCESS_WEIGHTS'):mod.ACCESS_WEIGHTS={long_name(k):v for k,v in zip('HML',par()['weights'])}
  standard=getattr(mod,'standard_country',getattr(mod,'map_to_standard_country',None))
  def read_composite(countries):
   d=national();names=d['country'].map(standard);assert not names.duplicated().any();return countries.map(pd.Series(d['CSEOA'].to_numpy(),index=names))
  mod.load_cseoa_from_table=read_composite
 return mod
def standard_country(x):
 # Official historical mapper; only explicit aliases already established by the registry are added.
 m=module('cphi',O/'logs/alias_mapper');return m.standard_country(x)
def prepare(which):
 work=O/'01_reference_data/model_inputs'/which;m=module(which,work)
 captured=[]
 if hasattr(m,'create_development_pc1'):
  original=m.create_development_pc1
  def capture(df):
   csvout(work/'development_PC1_reference_sample.csv',df);out=original(df);vars_=m.DEVELOPMENT_PC1_VARIABLES;z=out[0] if isinstance(out,tuple) else out;complete=z[vars_].dropna();x=complete.to_numpy(float);mu=x.mean(axis=0);sd=x.std(axis=0);cov=np.cov(((x-mu)/sd).T,ddof=1);ev,evec=np.linalg.eigh(cov);pc=evec[:,-1];pc=pc if pc[vars_.index('Log_GDP')]>=0 else -pc
   js(work/'development_PC1_parameters.json',dict(inputs=vars_,n_reference=len(x),mean=mu.tolist(),std_population=sd.tolist(),loadings=pc.tolist(),explained_variance=float(ev[-1]/ev.sum()),reference_before_outcome_filter_and_CV=True,imputation=False));return out
  m.create_development_pc1=capture
 result=m.load_and_merge() if which=='development' else m.load_and_prepare();df=result[0] if isinstance(result,tuple) else result
 if which=='life':df,_=m.create_all_adjusted_accessibilities(df)
 csvout(work/'prepared_country_data.csv',df)
 if isinstance(result,tuple):
  for i,part in enumerate(result[1:]):
   if isinstance(part,pd.DataFrame):csvout(work/f'original_preparation_metadata_{i}.csv',part)
   elif isinstance(part,list) and part and isinstance(part[0],dict):csvout(work/f'original_preparation_metadata_{i}.csv',part)
 constants={k:v for k,v in vars(m).items() if k.isupper() and isinstance(v,(str,int,float,list,dict,tuple)) and not k.endswith('CMAP')};js(work/'original_model_configuration.json',constants)
 return list(work.rglob('*'))
def fit(which,index):
 work=O/('07_development_associations' if which=='development' else '08_health_associations')/which/f'model_{index}_R05km';work.mkdir(parents=True,exist_ok=True);m=module(which,work);e=module('exporter',work);df=read(O/'01_reference_data/model_inputs'/which/'prepared_country_data.csv');outputs=[];matrices=[]
 if which=='development':
  target=m.ACCESSIBILITY_TARGETS[index];cols=list(m.PREDICTOR_COLUMNS);data=df.dropna(subset=[target['column']]+cols).copy();X=data[cols].to_numpy(float);y=data[target['column']].to_numpy(float);factory=m.fit_gam
  specs=[(ex,tx,j) for j,(ex,tx) in enumerate(e.DEVELOPMENT_EXPOSURES)];outcome=target['short'];group='Development';yt='identity';center='center'
 else:
  access=e.HEALTH_ACCESS_TYPES[index];specs=[(access,'identity' if access=='Composite_Accessibility' else 'expm1',0)];group='Health';center='center';yt='identity'
  if which=='cphi':
   data=df.dropna(subset=['CPHI_Distance',access,'Development_PC1']).copy();X=np.column_stack([m.raw_access_vector(data,access),data['Development_PC1'].to_numpy(float)]);y=data['CPHI_Distance'].to_numpy(float);factory=m.fit_gam;outcome='CPHI';center='no_center'
  elif which=='life':data,X,y,*_=m.build_model_arrays(df,access,use_adjusted_access=False);factory=m.fit_full_gam;outcome='Life_Expectancy'
  elif which=='obesity':data,X,y,*_=m.build_model_arrays(df,access);factory=m.fit_gam_matrix;outcome='Obesity_Rate';yt='exp'
  else:data,X,y,*_=m.prepare_model_data(df,access,include_continent_fe=True);factory=lambda xx,yy:m.fit_gam_matrix_mixed(xx,yy,n_smooth=2);outcome='Physical_Inactivity_Continent_FE'
 for exposure,xt,j in specs:
  result=e.analyze_one_model(group,outcome,exposure,data,X,y,factory,x_transform=xt,y_transform=yt,center_style=center,cv_folds=m.CV_FOLDS,cv_random_state=m.CV_RANDOM_STATE,term_idx=j);outputs.append(result)
 summary,curve,interval,turn,dist,hist,country=[],[],[],[],[],[],[]
 for result in outputs:e._append_result(result,summary,curve,interval,turn,dist,hist,country)
 e.save_outputs(work,'updated_R05km',(summary,curve,interval,turn,dist,hist,country));matrix=pd.DataFrame(X,columns=['X_'+str(j) for j in range(X.shape[1])]);matrix['Y_model']=y;matrix['Standard_Country']=data['Standard_Country'].to_numpy();csvout(work/'complete_design_matrix_R05km.csv',matrix)
 gam=factory(X,y);pred=gam.predict(X);cv=e.cv_predictions(X,y,factory,folds=m.CV_FOLDS,random_state=m.CV_RANDOM_STATE);csvout(work/'scatter_fitted_OOF_R05km.csv',pd.DataFrame(dict(country=data['Standard_Country'].to_numpy(),y_model=y,in_sample_prediction=pred,out_of_fold_prediction=cv)))
 # Save a reproducible model state as data, never a figure or Excel table.
 js(work/'fitted_GAM_parameters.json',dict(coefficients=gam.coef_.tolist(),lam=gam.lam,terms=[t.info for t in gam.terms],statistics=gam.statistics_,bootstrap_n=e.BOOTSTRAP_N,bootstrap_seed=e.BOOTSTRAP_RANDOM_STATE,cv_folds=m.CV_FOLDS,cv_seed=m.CV_RANDOM_STATE,spline_order=3,original_script=NAMES[which],original_sha256=sha(ROOT/'original_models'/NAMES[which])))
 assert all(r['Bootstrap_Successful']>0 and r['N']>=30 for r in summary)
 return list(work.rglob('*'))
