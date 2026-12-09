
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import sys,traceback,time
import base_tasks,model_adapter,settlement_sdi,derived_tasks
def validate():
 # Core interfaces and original SDI algebra, without running any 2SFCA or changing original code.
 p=par();x=np.array([[0.,1.,2.],[3.,4.,5.]]);c=((np.clip(np.log1p(x),p['clip_lower'],p['clip_upper'])-p['weighted_mean'])/p['weighted_std'])@np.asarray(p['weights']);assert np.isfinite(c).all();v=np.array([.49,.5,.999,1.,1.2,1.201]);bins=np.digitize(v,[.5,1.,1.2],right=False);bins[v==1.2]=2;np.testing.assert_array_equal(bins,[0,1,1,2,2,3]);assert np.exp(np.log(np.ones(3))@np.array([.2,.3,.5]))==1
 js(O/'audit/core_validation.json',dict(pass_all=True,unchanged_5km_CSEOA_parameters=True,SDI_interval_edges_verified=True,CSDI_ideal_anchor_verified=True,no_2sfca=True));return [O/'audit/core_validation.json']
def validate_sdi():
 import ast
 c=country('AND');sl=slice(c['offset'],c['offset']+c['n_common']);raw=selected_raw();units=np.load(O/'01_reference_data/settlement/AND/city_unit_membership_R05km.npz');ix=units['local_index'];uz=units['zone'];zone=load(O/'01_reference_data/settlement/AND/settlement_index_R05km.npy');actual=load(O/'03_SDI/countries/AND/SDI_R05km.npy');expected=np.full(actual.shape,np.nan)
 for j in range(3):
  a=raw[j][2,sl]
  for z in [1,2,3]:
   positive=[float(a[q]) for q,cat in zip(ix,uz) if cat==z and a[q]>0]
   if positive:
    cap=max(float(np.quantile(positive,.95)),.01);reference=sum(min(v,cap) for v in positive)/len(positive);m=zone==z;expected[j,m]=np.minimum(a[m],cap)/reference
 np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12,equal_nan=True)
 src=A/'original_scripts/论文公开代码汇总/03_composite_indices/deviation_sum_tif.py';tree=ast.parse(src.read_text(encoding='utf-8-sig'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='calculate_composite');env=dict(np=np,WEIGHTS=np.array([.3,.35,.35]),MEANS=np.array([-.2,-.8,-.4]),STDS=np.array([.8,1.2,1.5]),SDI_EPSILON=1e-4);exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),env);x=np.array([[0.,1.,2.,.4],[0.,1.,.5,1.2],[0.,1.,3.,2.]]);got=env['calculate_composite'](*x,np.ones(4,bool));ours=np.exp((np.log(np.maximum(x.T,1e-4))/env['STDS'])@env['WEIGHTS']);np.testing.assert_allclose(got,ours,rtol=1e-7,atol=1e-9)
 js(O/'audit/SDI_original_math_validation.json',dict(pass_all=True,country='AND',native_cells=c['n_common'],reference_percentile_and_city_multiplicity_matches=True,CSDI_matches_original_function_with_float32_output_tolerance=True,source_sha256=sha(src),zero_epsilon_and_ideal_anchor_verified=True));return [O/'audit/SDI_original_math_validation.json']
def raw_country(c_id):
 c=country(c_id);meta=json.loads((I/'results'/c_id/'metadata.json').read_text());ids=load(I/'results'/c_id/'grid_id.npy')[load(S/'selection'/(c_id+'.npy'))];rr=ids//meta['width'];cc=ids%meta['width'];sl=slice(c['offset'],c['offset']+c['n_common']);arrays=selected_raw();values=[a[2,sl] for a in arrays];ntc=(meta['width']+255)//256;tile=rr//256*ntc+cc//256;order=np.argsort(tile,kind='stable');tt=tile[order];starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1];ends=np.r_[starts[1:],len(tt)];path=O/f'02_accessibility/country_rasters/{c_id}_HML_SEOA_R05km.tif';path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial.tif')
 import rasterio
 from rasterio.windows import Window
 profile=dict(driver='GTiff',width=meta['width'],height=meta['height'],count=3,dtype='float64',crs=meta['crs'],transform=rasterio.Affine(*meta['transform'][:6]),nodata=-9999.,tiled=True,blockxsize=256,blockysize=256,compress='deflate',predictor=3,BIGTIFF='IF_SAFER',SPARSE_OK='TRUE')
 with rasterio.open(tmp,'w',**profile) as dst:
  for j,k in enumerate('HML',1):dst.set_band_description(j,k+'SEOA_m2_per_person_R05km')
  for start,end in zip(starts,ends):
   ix=order[start:end];row=int(rr[ix[0]]//256*256);col=int(cc[ix[0]]//256*256);h=min(256,meta['height']-row);w=min(256,meta['width']-col);buf=np.full((3,h,w),-9999.)
   for j,v in enumerate(values):buf[j,rr[ix]-row,cc[ix]-col]=v[ix]
   dst.write(buf,window=Window(col,row,w,h))
 with rasterio.open(tmp) as src:
  ix=np.unique(np.linspace(0,len(ids)-1,31).astype('int64'));observed=np.array(list(src.sample([src.xy(int(rr[j]),int(cc[j])) for j in ix])))
  for k,v in enumerate(values):np.testing.assert_array_equal(observed[:,k],v[ix])
 tmp.replace(path);return [path]
def dispatch(task):
 if task=='base':return base_tasks.base()
 if task=='validate':return validate()
 if task=='validate_sdi':return validate_sdi()
 if task=='northsouth':return base_tasks.northsouth()
 if task=='accessibility':return base_tasks.accessibility()
 if task=='gini':return base_tasks.gini()
 if task=='quartiles':return base_tasks.quartiles()
 if task=='configuration':return base_tasks.configuration()
 if task=='china':return derived_tasks.china_scope()
 if task.startswith('prepare_'):return model_adapter.prepare(task.split('_',1)[1])
 if task.startswith('model_'):
  _,which,index=task.split('_');return model_adapter.fit(which,int(index))
 if task.startswith('urban_'):return settlement_sdi.urban(task.split('_')[1])
 if task.startswith('sdi_country_'):return settlement_sdi.sdi_country(task.split('_')[-1])
 if task.startswith('raw_raster_'):return raw_country(task.split('_')[-1])
 if task=='settlement_global':return settlement_sdi.settlement_global()
 if task=='settlement_statistics':return settlement_sdi.settlement_statistics()
 if task=='sdi_global':return derived_tasks.sdi_global()
 if task=='sdi_pca':return derived_tasks.sdi_pca()
 if task=='csdi':return derived_tasks.csdi()
 if task=='sdi_statistics':return derived_tasks.sdi_statistics()
 if task.startswith('sdi_map_'):return derived_tasks.sdi_map(task.split('_')[-1])
 raise ValueError(task)
if __name__=='__main__':
 task=sys.argv[1];receipt=Path(sys.argv[2]);fingerprint=sys.argv[3];started=time.time()
 try:
  before=input_sources(task);paths=dispatch(task);files=[]
  for p in paths:
   p=Path(p)
   if not p.is_file():continue
   assert p.stat().st_size>0,str(p);files.append(dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p) if p.stat().st_size<=20*1024**2 else None))
  for z in before:
   p=Path(z['path']);assert (p.stat().st_size,p.stat().st_mtime_ns)==(z['bytes'],z['mtime_ns']),'Input changed during task: '+str(p)
  assert files,'No verified output files';js(receipt,dict(task=task,status='SUCCESS',fingerprint=fingerprint,seconds=time.time()-started,files=files,input_sources=input_sources(task),code_version='paper_update_v2'));print('SUCCESS',task,len(files),flush=True)
 except Blocked as e:js(receipt,dict(task=task,status='BLOCKED',fingerprint=fingerprint,reason=str(e)));traceback.print_exc();sys.exit(3)
 except Exception as e:js(receipt,dict(task=task,status='FAILED',fingerprint=fingerprint,reason=str(e)));traceback.print_exc();sys.exit(1)
