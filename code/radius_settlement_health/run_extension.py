"""Resumable radius extension. Reuses native selection, frozen covariates and audited methods."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys,json,time,traceback,types,shutil,resource,argparse
from repo_paths import repository_path
ROOT=Path(repository_path('code/paper'))
BASE=Path(repository_path('outputs/SEOA_paper_updated_5km_v2'))
OUT=BASE.parent/'SEOA_radius_settlement_health_v1'
OUT.mkdir(exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'logs/mpl_cache')
sys.path.insert(0,str(ROOT));import common as c
import numpy as np,pandas as pd,psutil
from scipy.stats import spearmanr
resource.setrlimit(resource.RLIMIT_AS,(20*1024**3,20*1024**3))
parser=argparse.ArgumentParser();parser.add_argument('--status',action='store_true');parser.add_argument('--only');args=parser.parse_args()
STATE=OUT/'logs/state.json'
state=json.loads(STATE.read_text()) if STATE.exists() else {}
if args.status:
 print(json.dumps(state,indent=2));sys.exit()
S=c.S;META=c.info();RAW=c.selected_raw();POP=c.load(S/'cache/population.npy');ZONE=c.load(BASE/'01_reference_data/settlement_index_R05km.npy')
def task(name,fn):
 if args.only and name!=args.only:return
 if state.get(name,{}).get('status')=='SUCCESS':return
 if psutil.virtual_memory().available<128*1024**3:raise RuntimeError('Insufficient available system memory')
 state[name]={'status':'RUNNING','started':time.time()};c.js(STATE,state);start=time.time()
 try:
  files=fn();assert files and all(Path(p).is_file() and Path(p).stat().st_size for p in files)
  state[name]={'status':'SUCCESS','seconds':time.time()-start,'outputs':[str(p) for p in files],'finished':time.time()}
 except Exception:
  state[name]={'status':'FAILED','error':traceback.format_exc(),'seconds':time.time()-start};print(state[name]['error'],flush=True)
 c.js(STATE,state);print(name,state[name]['status'],flush=True)
def need(*names):
 if not all(state.get(n,{}).get('status')=='SUCCESS' for n in names):raise RuntimeError('Dependencies not successful: '+str(names))
def module(name,radius,work):
 tag=f'R{radius:02d}km';m=types.ModuleType('extension_'+name);m.__file__=str(ROOT/(name+'.py'))
 text=(Path(__file__).parent/'frozen_source'/(name+'.py')).read_text(encoding='utf-8-sig').replace('R05km',tag)
 if name=='settlement_sdi':text=text.replace('a=arrays[j][2,sl]',f'a=arrays[j][{[1,3,5,7,10].index(radius)},sl]')
 exec(compile(text,m.__file__,'exec'),m.__dict__);m.O=work;m.par=lambda:params(radius,'independent');return m
def params(r,scheme):return json.loads((S/f'parameters/fit_{5 if scheme=="shared" else r}km.json').read_text())
def setup(r,scheme):
 w=OUT/f'{scheme}_{r}km';w.mkdir(exist_ok=True)
 # Immutable baseline metadata are referenced, never reclassified or copied as new results.
 for rel in ['01_reference_data/settlement','01_reference_data/settlement_index_R05km.npy','01_reference_data/global_north_south_R05km.csv']:
  src=BASE/rel;dest=w/rel.replace('R05km',f'R{r:02d}km');dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():dest.symlink_to(src,target_is_directory=src.is_dir())
 return w
def aggregate(r,w,fn,metrics,scales,units,intervals=None):
 c.O=w
 # ns() in frozen common refers to the canonical 5km metadata; use original rather than alias.
 old=c.ns;c.ns=lambda:pd.read_csv(BASE/'01_reference_data/global_north_south_R05km.csv').set_index('country_id')['NS'].to_dict()
 try:d=c.aggregate_records(fn,POP,ZONE,metrics,scales,units,intervals)
 finally:c.ns=old
 d['radius_m']=r*1000;d['version']='radius_settlement_health_v1';return d
def accessibility(r,scheme):
 w=setup(r,scheme);ix=[1,3,5,7,10].index(r);p=params(r,scheme);co=c.load(S/f'arrays/{scheme}_{r}km.npy')
 def vals(sl):
  x=np.column_stack([a[ix,sl] for a in RAW]);l=np.clip(np.log1p(x),p['clip_lower'],p['clip_upper']);z=(l-p['weighted_mean'])/p['weighted_std'];return [x[:,j] for j in range(3)]+[l[:,j] for j in range(3)]+[z[:,j] for j in range(3)]+[co[sl]]
 d=aggregate(r,w,vals,list('HML')*3+['CSEOA'],['raw']*3+['log1p_winsorized']*3+['global_population_z']*3+['composite_index'],['m2/person']*3+['log1p(m2/person)']*3+['z_score']*3+['composite_index'])
 pth=w/f'02_accessibility/settlement_accessibility_all_levels_R{r:02d}km.csv';c.csvout(pth,d)
 nat=d[(d.level=='country')&(d.settlement=='All')&d.transformation.isin(['raw','composite_index'])].pivot(index='region',columns='metric',values='mean').reset_index().rename(columns={'region':'country_id'})
 names={x['country_id']:x['country'] for x in META['countries']};nat['country']=nat.country_id.map(names)
 assert len(nat)==len(META['countries']);np.testing.assert_allclose(nat.set_index('country_id').loc[[x['country_id'] for x in META['countries']],'CSEOA'],[np.average(co[x['offset']:x['offset']+x['n_common']],weights=POP[x['offset']:x['offset']+x['n_common']]) for x in META['countries']],rtol=1e-10,atol=1e-10)
 q=w/f'02_accessibility/national_accessibility_wide_R{r:02d}km.csv';c.csvout(q,nat);return [pth,q]
def sdihml(r):
 w=setup(r,'independent');tag=f'R{r:02d}km';m=module('settlement_sdi',r,w)
 # Per-country classified indices and overlap multiplicity remain those of the frozen 5km population selection.
 original_load=m.load
 def alias(p):
  pp=Path(p)
  if '/01_reference_data/settlement/' in str(pp):pp=Path(str(pp).replace(tag,'R05km'))
  return original_load(pp)
 m.load=alias
 original_np_load=np.load
 # Only city membership uses np.load directly and has a frozen R05km filename.
 text=(Path(__file__).parent/'frozen_source/settlement_sdi.py').read_text(encoding='utf-8-sig')
 # The membership alias is explicit to avoid patching numpy globally.
 for x in META['countries']:
  dest=w/'01_reference_data/settlement_alias'/x['country_id'];dest.mkdir(parents=True,exist_ok=True)
  for name in ['settlement_index','city_unit_membership']:
   suffix='.npy' if name=='settlement_index' else '.npz';src=BASE/'01_reference_data/settlement'/x['country_id']/(name+'_R05km'+suffix)
   target=dest/(name+'_'+tag+suffix)
   if not target.exists():target.symlink_to(src)
 # Route just the function's work-reference path to aliases, leaving outputs local.
 code=text[text.index('def sdi_country('):text.index('def settlement_global(')].replace('R05km',tag).replace("O/'01_reference_data/settlement'","O/'01_reference_data/settlement_alias'").replace('a=arrays[j][2,sl]',f'a=arrays[j][{[1,3,5,7,10].index(r)},sl]')
 m.load=original_load;exec(compile(code,'frozen_sdi_country_adapter','exec'),m.__dict__)
 for x in META['countries']:m.sdi_country(x['country_id'])
 dt=module('derived_tasks',r,w);dt.sdi_global();dt.sdi_pca()
 return [w/f'03_SDI/global_HML_SDI_{tag}.npy',w/f'03_SDI/CSDI_parameters_{tag}.json']
def sdistats(r,scheme):
 need(f'sdi_HML_{r}');w=setup(r,scheme);tag=f'R{r:02d}km';src=OUT/f'independent_{r}km/03_SDI';a=c.load(src/f'global_HML_SDI_{tag}.npy')
 pp=BASE/'03_SDI/CSDI_parameters_R05km.json' if scheme=='shared' else src/f'CSDI_parameters_{tag}.json';p=json.loads(pp.read_text());outpath=w/f'03_SDI/global_CSDI_{tag}.npy';out=c.mem(outpath.with_suffix('.partial.npy'),(META['n_common'],))
 for sl in c.blocks(META['n_common']):
  x=np.asarray(a[:,sl]).T;ok=np.all(np.isfinite(x)&(x>=0),axis=1);v=np.full(len(x),np.nan);v[ok]=np.exp((np.log(np.maximum(x[ok],1e-4))/p['weighted_std'])@np.asarray(p['weights']));out[sl]=v
 out.flush();del out;outpath.with_suffix('.partial.npy').replace(outpath);co=c.load(outpath)
 d=aggregate(r,w,lambda sl:[a[j,sl] for j in range(3)]+[co[sl]],['HSDI','MSDI','LSDI','CSDI'],['relative_to_positive_settlement_reference']*4,['ratio']*4,[.5,1.,1.2])
 q=w/f'03_SDI/SDI_all_levels_{tag}.csv';c.csvout(q,d);c.js(w/'03_SDI/synthesis_configuration.json',{'scheme':scheme,'source_parameters':str(pp),'radius_m':r*1000,'HML_reference':'radius-specific positive capped country-settlement reference; unchanged city multiplicity','shared':'CSDI weights and SD from 5km','independent':'radius-specific CSDI weights and SD'})
 return [q,outpath]
def health(r,scheme,kind,i):
 need(f'access_{scheme}_{r}');w=setup(r,scheme);tag=f'R{r:02d}km';ma=module('model_adapter',r,w)
 d=pd.read_csv(BASE/'01_reference_data/model_inputs'/kind/'prepared_country_data.csv');nat=pd.read_csv(w/f'02_accessibility/national_accessibility_wide_{tag}.csv');mapper=ma.country_mapper();nat['Standard_Country']=nat.country.map(mapper);assert not nat.Standard_Country.duplicated().any();lookup=nat.set_index('Standard_Country')
 for k in 'HMLC':
  col=c.long_name(k);d[col]=d.Standard_Country.map(lookup['CSEOA' if k=='C' else k])
  if k!='C':d['log_'+col]=np.log1p(d[col])
 ref=pd.read_csv(BASE/f'08_health_associations/{kind}/model_{i}_R05km/complete_design_matrix_R05km.csv');d=d[d.Standard_Country.isin(ref.Standard_Country)].copy();assert len(d)==len(ref)
 # National health outcomes, development scores, continent covariates and exact primary model samples are frozen.
 q=w/'01_reference_data/model_inputs'/kind/'prepared_country_data.csv';c.csvout(q,d)
 files=ma.fit(kind,i);design=pd.read_csv(w/f'08_health_associations/{kind}/model_{i}_{tag}/complete_design_matrix_{tag}.csv');assert set(design.Standard_Country)==set(ref.Standard_Country)
 return [p for p in files if p.is_file()]
def compare():
 rows=[]
 for r in [1,3,7,10]:
  for scheme in ['shared','independent']:
   for typ,rel,metrics in [('SEOA','02_accessibility/settlement_accessibility_all_levels',list('HML')+['CSEOA']),('SDI','03_SDI/SDI_all_levels',['HSDI','MSDI','LSDI','CSDI'])]:
    p=OUT/f'{scheme}_{r}km'/f'{rel}_R{r:02d}km.csv'
    if not p.exists():continue
    d=pd.read_csv(p);b=pd.read_csv(BASE/f'{rel}_R05km.csv')
    for z in ['Urban','Suburban','Rural']:
     for metric in metrics:
      aa=d[(d.level=='country')&(d.settlement==z)&(d.metric==metric)];bb=b[(b.level=='country')&(b.settlement==z)&(b.metric==metric)]
      for transform in aa.transformation.unique():
       pair=aa[aa.transformation==transform].merge(bb[bb.transformation==transform],on='region',suffixes=('_r','_5'));pair=pair[np.isfinite(pair.mean_r)&np.isfinite(pair.mean_5)]
       row=dict(analysis=typ,scheme=scheme,radius_km=r,settlement=z,metric=metric,transformation=transform,N=len(pair),country_spearman=spearmanr(pair.mean_r,pair.mean_5).statistic if len(pair)>2 else np.nan,mean_country_difference=(pair.mean_r-pair.mean_5).mean())
       if typ=='SDI':row['mean_country_deficit_share_difference']=(pair.bin0_share_r-pair.bin0_share_5).mean()
       rows.append(row)
 c.csvout(OUT/'table_ready/settlement_radius_comparison.csv',rows)
 sums=[]
 for p in OUT.glob('*_*km/08_health_associations/*/model_*/*model_summary.csv'):
  d=pd.read_csv(p);d['scheme']=p.parts[-5].split('_')[0];d['radius_km']=int(p.parts[-5].split('_')[1][:-2]);sums.append(d)
 if sums:
  h=pd.concat(sums,ignore_index=True)
  def bh(v):
   v=np.asarray(v);order=np.argsort(v);q=np.empty(len(v));q[order]=np.minimum.accumulate((v[order]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1];return np.minimum(q,1)
  h['FDR_P']=h.groupby(['scheme','radius_km'])['P_Exposure'].transform(bh);b=pd.read_csv(BASE/'08_health_associations/health_GAM_statistics_R05km.csv');h=h.merge(b[['Outcome','Exposure','CV_R2','P_Exposure']],on=['Outcome','Exposure'],suffixes=('','_5km'));h['CV_R2_difference']=h.CV_R2-h.CV_R2_5km;c.csvout(OUT/'table_ready/health_radius_comparison.csv',h)
 c.js(OUT/'table_ready/completion.json',{'successful':sum(x['status']=='SUCCESS' for x in state.values()),'failed':[k for k,v in state.items() if v['status']=='FAILED'],'state':str(STATE),'scope':'national health models; settlement population statistics; no subnational health outcomes'})
 return list((OUT/'table_ready').glob('*'))
for r in [1,3,7,10]:
 for scheme in ['shared','independent']:task(f'access_{scheme}_{r}',lambda r=r,scheme=scheme:accessibility(r,scheme))
 task(f'sdi_HML_{r}',lambda r=r:sdihml(r))
 for scheme in ['shared','independent']:
  task(f'sdi_{scheme}_{r}',lambda r=r,scheme=scheme:sdistats(r,scheme))
  for kind in ['cphi','inactivity','life','obesity']:
   for i in range(4):task(f'health_{scheme}_{r}_{kind}_{i}',lambda r=r,scheme=scheme,kind=kind,i=i:health(r,scheme,kind,i))
task('comparison',compare)
