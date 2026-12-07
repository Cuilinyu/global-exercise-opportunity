
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
#!/usr/bin/env python3
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'): os.environ[k]='1'
os.environ['GDAL_CACHEMAX']='128'
import argparse,csv,json,re,unicodedata,sys,time,traceback,subprocess,hashlib,shutil
from pathlib import Path
C=json.loads(Path(__file__).with_name('config.json').read_text()); B=Path(C['base']); O=Path(C['output']); R=O/'registry'; RAD=(1000,3000,5000,7000,10000); TYPES={'H':'High_Intensity_Sports','M':'Medium_Intensity_Sports','L':'Low_Intensity_Sports'}
FIELDS=['country_id','country','continent','facility_dir','boundary_dir','population_tif','decision','match_note']
def norm(s): return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower())
def code(s):
 m=re.search(r'[_ -]([A-Z]{3})$',s); return m[1] if m else ''
def name(s): return norm(re.sub(r'[_ -][A-Z]{3}$','',s))
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
 with open(t,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
 t.replace(p)
def js(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False));t.replace(p)
def scan():
 import difflib
 roots=[B/'classification(no grass)',B/'data/city_boundary',B/'data/pop_data']
 for p in roots:
  if not p.is_dir(): raise RuntimeError(f'目录不存在: {p}; 请修改 config.json base 或建立正确路径')
 fac=sorted({p.parent for p in roots[0].rglob('High_Intensity_Sports.geojson')}); pop=sorted(p for p in roots[2].rglob('*.tif') if p.is_file()); bd=sorted(p for p in roots[1].glob('*/*') if p.is_dir())
 # Explicit aliases retained from the source script
 aliases=json.loads(Path(__file__).with_name('aliases.json').read_text()); rows=[]; candidates=[]
 old=B/'result/accessibility_colour/global_national_accessibility_new(no grass).csv'
 if not old.exists() and not (R/'targets.csv').exists(): raise RuntimeError(f'缺少原国家清单 {old}; 请提供 registry/targets.csv (country,continent)')
 target=R/'targets.csv'
 if target.exists(): targets=read(target)
 else:
  targets=[dict(country=a,continent=b) for a,b in sorted({(r['country'],r['continent']) for r in read(old)})];write(target,targets)
 def choose(paths,c,cont,kind):
  a=aliases.get(c,c); iso=code(a); key=name(a); keys={key,name(c)}
  def label(p):return p.parent.name if kind=='population' else p.name
  exact=[p for p in paths if (iso and code(label(p))==iso) or name(label(p)) in keys]
  if len(exact)>1:
   local=[p for p in exact if norm(cont) in norm(str(p.parent if kind!='population' else p.parent.parent))]
   if local:exact=local
  options=exact or sorted(paths,key=lambda p:difflib.SequenceMatcher(None,key,name(label(p))).ratio(),reverse=True)[:5]
  for p in options:candidates.append(dict(country=c,continent=cont,kind=kind,path=str(p),exact=p in exact))
  return str(exact[0]) if len(exact)==1 else ''
 for t in targets:
  c,cont=t['country'],t['continent']; f=choose(fac,c,cont,'facility'); b=choose(bd,c,cont,'boundary'); p=choose(pop,c,cont,'population'); iso=code(aliases.get(c,'')) or (code(Path(p).parent.name) if p else '')
  rows.append(dict(country_id=iso or re.sub(r'[^A-Za-z0-9]+','_',c),country=c,continent=cont,facility_dir=f,boundary_dir=b,population_tif=p,decision='REVIEW',match_note='unique candidates' if all((f,b,p)) else 'missing or ambiguous'))
 draft=R/'country_registry_draft.csv';write(draft,rows,FIELDS);write(R/'country_match_candidates.csv',candidates,['country','continent','kind','path','exact']);write(R/'unmatched_countries.csv',[r for r in rows if not all(r[k] for k in ('facility_dir','boundary_dir','population_tif'))],FIELDS)
 review=R/'country_review.csv'
 if not review.exists():write(review,rows,FIELDS)
 print(f'{len(rows)} targets; edit {review}; set decision APPROVE or EXCLUDE (with reason). Existing review never overwritten.')
def boundaries(p):
 p=Path(p); fs=sorted(p.rglob('*_boundaries.gpkg'))
 return fs or sorted(x for x in p.rglob('*') if x.suffix.lower() in ('.gpkg','.shp','.geojson'))
def finalize():
 rows=read(R/'country_review.csv'); targets={(x['country'],x['continent']) for x in read(R/'targets.csv')}; assert len(rows)==len(targets) and {(x['country'],x['continent']) for x in rows}==targets,'target mismatch'; ids=set(); used={k:set() for k in ('facility_dir','boundary_dir','population_tif')}; approved=[]
 for r in rows:
  if r['decision']=='EXCLUDE' and r['match_note'].strip():continue
  assert r['decision']=='APPROVE',f"Unreviewed: {r['country']}"
  i=r['country_id'];assert re.fullmatch(r'[A-Za-z0-9_-]+',i) and i not in ids,i;ids.add(i)
  for k in used:
   p=Path(r[k]);assert r[k] and p.is_absolute() and p.exists(),(i,k);p=str(p.resolve());assert p not in used[k],(i,k,'duplicate');used[k].add(p);r[k]=p
  assert all((Path(r['facility_dir'])/(v+'.geojson')).is_file() for v in TYPES.values()),i
  assert boundaries(r['boundary_dir']),i;assert Path(r['population_tif']).is_file(),i
  approved.append(r)
 assert approved;write(R/'global_country_registry.csv',approved,FIELDS);print('Approved:',len(approved),'excluded:',len(rows)-len(approved))
def imports():
 global np,gpd,rasterio,BallTree,shapely
 import numpy as np,geopandas as gpd,rasterio,shapely
 from sklearn.neighbors import BallTree

def clean(g):
 g=g[g.geometry.notna()].copy();g.geometry=g.geometry.apply(lambda x:x if x.is_valid else x.buffer(0));return g[~g.geometry.is_empty & g.geometry.is_valid]
def gini(a,p):
 ix=np.argsort(a); v=a[ix]; w=p[ix]; z=v*w; total=z.sum()
 if total<=0:return 0.,'all_zero'
 # trapezoid including origin, exact weighted Gini
 ca=np.cumsum(z)/total; cp=w/w.sum();return float(1-np.sum(cp*(2*ca-z/total))),'ok'
def calc(tree,p,coords,areas,out):
 served=np.zeros(len(RAD));n=len(coords);start=0
 while start<n:
  end=min(start+C['batch'],n)
  while True:
   counts=tree.query_radius(coords[start:end],r=RAD[-1]/6371000,count_only=True)
   if counts.sum()<=C['max_neighbors']:break
   if end-start==1:raise MemoryError('single facility exceeds neighbor budget')
   end=start+max(1,(end-start)//2)
  ix,dd=tree.query_radius(coords[start:end],r=RAD[-1]/6371000,return_distance=True)
  for j,(idx,d) in enumerate(zip(ix,dd)):
   d=d*6371000;area=areas[start+j]
   for k,r in enumerate(RAD):
    m=d<=r; ii=idx[m]; w=np.exp(-.5*(d[m]/r)**2); den=np.dot(p[ii],w)
    if den>0:out[k,ii]+=area/den*w;served[k]+=area
  start=end
 return served

def validate():
 imports();p=np.array([10.,70.,25.,100.]);x=np.radians([[0,0],[0,.01],[0,.03],[0,.09]]);f=np.radians([[0,.005],[0,.035]]);a=np.array([100.,200.]);out=np.zeros((5,4));s=calc(BallTree(x,metric='haversine'),p,f,a,out)
 from sklearn.metrics.pairwise import haversine_distances
 d=haversine_distances(f,x)*6371000
 for k,r in enumerate(RAD):
  w=np.exp(-.5*(d/r)**2)*(d<=r);den=w@p;ref=np.divide(a,den,out=np.zeros_like(a),where=den>0)@w;np.testing.assert_allclose(out[k],ref,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(out[k]@p,s[k])
 np.testing.assert_allclose(gini(np.array([0.,1.]),np.ones(2))[0],.5,atol=1e-12)
 np.testing.assert_allclose(gini(np.array([2.,2.]),np.ones(2))[0],0.,atol=1e-12)
 values=np.array([3.,0.,3.,7.]);weights=np.array([1.,4.,2.,9.])
 differences=np.abs(values[:,None]-values[None,:]);pairwise=(weights@differences@weights)/(2*weights.sum()*(values@weights))
 np.testing.assert_allclose(gini(values,weights)[0],pairwise,rtol=0,atol=1e-12)
 print('Synthetic dense-reference and Gini tests PASS')
def worker(r):
 imports(); i=r['country_id']; dest=O/'results'/i;dest.mkdir(parents=True,exist_ok=True); cache=O/'cache'/i;cache.mkdir(parents=True,exist_ok=True)
 # source fingerprint, including boundary sidecars where present
 fs=boundaries(r['boundary_dir']); sources=[Path(r['population_tif']),*fs,*[Path(r['facility_dir'])/(v+'.geojson') for v in TYPES.values()]]
 signature=hashlib.sha256(json.dumps([(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in sources]+[('version',1)],sort_keys=True).encode()).hexdigest()
 marker=dest/'metadata.json'
 if marker.exists() and json.loads(marker.read_text()).get('signature')==signature and all((dest/f'{k}SEOA.npy').exists() for k in TYPES) and (dest/'gini_summary.csv').exists():print('already complete',i);return
 marker.unlink(missing_ok=True)
 # preserve original national dissolve, buffered within test, and strict city within for Gini
 cities=[]
 for f in fs:
  g=clean(gpd.read_file(f));
  if g.empty:raise ValueError(f'empty boundary {f}')
  if g.crs is None:raise ValueError(f'missing CRS {f}')
  if g.crs.to_epsg()!=4326:raise ValueError(f'boundary CRS not EPSG:4326: {f}; audit original method first')
  cities.append(g.geometry.union_all() if hasattr(g.geometry,'union_all') else g.geometry.unary_union)
 from shapely.ops import unary_union
 national=unary_union(cities); buffered=national.buffer(.001)
 def within(geom,x,y):
  return shapely.contains_xy(geom,x,y) if hasattr(shapely,'contains_xy') else __import__('shapely.vectorized',fromlist=['contains']).contains(geom,x,y)
 cm=cache/'metadata.json'
 if not cm.exists() or json.loads(cm.read_text()).get('signature')!=signature:
  cm.unlink(missing_ok=True); chunks=[]
  with rasterio.open(r['population_tif']) as src:
   if src.crs is None or src.crs.to_epsg()!=4326:raise ValueError('population CRS not EPSG:4326; audit original method first')
   from rasterio.windows import Window
   for y in range(0,src.height,1024):
    for x in range(0,src.width,1024):
     z=src.read(1,window=Window(x,y,min(1024,src.width-x),min(1024,src.height-y))); rr,cc=np.where(np.isfinite(z)&(z>0));v=z[rr,cc];rr=rr+y;cc=cc+x; xx,yy=src.transform*(cc+.5,rr+.5);m=within(buffered,xx,yy)
     if m.any():chunks.append(np.column_stack((rr[m]*src.width+cc[m],xx[m],yy[m],v[m])))
   spatial={'crs':src.crs.to_string(),'transform':list(src.transform),'width':src.width,'height':src.height}
  if not chunks:raise ValueError('no population in boundary')
  arr=np.concatenate(chunks);del chunks;arr=arr[np.argsort(arr[:,0])];
  for k,col in [('grid_id',0),('longitude',1),('latitude',2),('population',3)]:np.save(cache/(k+'.npy'),arr[:,col].astype(np.int64 if k=='grid_id' else np.float64))
  del arr;js(cm,{'signature':signature,**spatial})
 meta=json.loads(cm.read_text()); x=np.load(cache/'longitude.npy',mmap_mode='r');y=np.load(cache/'latitude.npy',mmap_mode='r');p=np.load(cache/'population.npy',mmap_mode='r');
 for k in ('grid_id','longitude','latitude','population'):shutil.copyfile(cache/(k+'.npy'),dest/(k+'.npy'))
 # match original city aggregation: multiplicity counts, zero for buffer-only points
 mult=np.zeros(len(p),dtype=np.int32)
 for geom in cities:
  x0,y0,x1,y1=geom.bounds; ix=np.flatnonzero((x>=x0)&(x<=x1)&(y>=y0)&(y<=y1));mult[ix]+=within(geom,x[ix],y[ix])
 valid=mult>0
 if not valid.any():raise ValueError('no city interior population')
 gp=p[valid]*mult[valid];tree=BallTree(np.radians(np.column_stack((y,x))),metric='haversine'); rows=[]
 for k,v in TYPES.items():
  print(i,k,'start',flush=True); g=gpd.read_file(Path(r['facility_dir'])/(v+'.geojson'));g=clean(g)
  if g.empty:raise ValueError(f'empty facilities {v}')
  if g.crs is None:g.set_crs(4326,inplace=True)
  areas=g.to_crs(6933).geometry.area.to_numpy();cent=g.to_crs(4326).geometry.centroid;coords=np.radians(np.column_stack((cent.y,cent.x)));del g,cent
  if not np.isfinite(coords).all() or not np.isfinite(areas).all():raise ValueError('invalid facility coordinates/areas')
  out=np.lib.format.open_memmap(dest/f'{k}SEOA.npy',mode='w+',dtype='float64',shape=(5,len(p)));out[:]=0
  served=calc(tree,p,coords,areas,out)
  for j,rad in enumerate(RAD):
   a=out[j];total=float(a@p);err=abs(total-served[j])/max(1.,served[j]);assert err<1e-8,(i,k,rad,err)
   gi,status=gini(a[valid],gp);rows.append(dict(country_id=i,country=r['country'],continent=r['continent'],radius_m=rad,intensity=k,gini=gi,gini_status=status,mean_seoa=total/p.sum(),population=float(p.sum()),gini_population=float(gp.sum()),overlap_cells=int((mult>1).sum()),buffer_only_cells=int((mult==0).sum()),mass_balance_error=err,zero_population=float(p[a==0].sum())))
  out.flush();del out,coords,areas;print(i,k,'done',flush=True)
 write(dest/'gini_summary.csv',rows);js(marker,{**meta,'radii_m':RAD,'beta':.5,'gini_scope':'original city interiors with multiplicity; origin corrected','country':r,'n_cells':len(p)});print(i,'COMPLETE',flush=True)
def status():
 p=R/'global_country_registry.csv';rows=read(p) if p.exists() else [];done=[r for r in rows if (O/'results'/r['country_id']/'metadata.json').exists()];print(f'Complete markers: {len(done)}/{len(rows)}');print('Pending:',', '.join(r['country_id'] for r in rows if r not in done));
 if (O/'logs/state.json').exists():print((O/'logs/state.json').read_text())
def run(args):
 import psutil,fcntl,signal
 def interrupted(*_): raise KeyboardInterrupt
 signal.signal(signal.SIGTERM,interrupted)
 rows=read(R/'global_country_registry.csv'); rows=[r for r in rows if not args.country or r['country_id']==args.country];assert rows,'no targets';O.mkdir(parents=True,exist_ok=True);log=O/'logs';log.mkdir(exist_ok=True)
 lock=open(log/'run.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pending=list(rows);active={};failed=[];G=1024**3; prev=psutil.swap_memory();workers=min(args.workers or C['workers'],8);assert workers>0
 def rss(proc):
  try:return sum(p.memory_info().rss for p in [proc,*proc.children(recursive=True)] if p.is_running())
  except psutil.Error:return 0
 def stop(p):
  p.terminate()
  try:p.wait(timeout=10)
  except subprocess.TimeoutExpired:p.kill();p.wait()
 try:
  while pending or active:
   for i,(p,f,r) in list(active.items()):
    if p.poll() is not None:
     f.close();del active[i]
     if p.returncode:failed.append(i)
   mem=psutil.virtual_memory().available/G; usages={i:rss(psutil.Process(p.pid))/G for i,(p,f,r) in list(active.items()) if p.poll() is None};total=sum(usages.values());sw=psutil.swap_memory();pressure=sw.sout>prev.sout or sw.sin>prev.sin;prev=sw
   for i,v in sorted(usages.items(),key=lambda z:-z[1]):
    if v>C['worker_gib'] or total>C['budget_gib'] or mem<C['reserve_gib']:
     p,f,r=active.pop(i);stop(p);f.close();failed.append(i);total-=v
   if pending and len(active)<workers and mem>=C['reserve_gib']+C['worker_gib'] and total+C['worker_gib']<=C['soft_gib'] and not pressure:
    r=pending.pop(0);i=r['country_id'];f=open(log/f'{i}.log','a');p=subprocess.Popen([sys.executable,__file__,'worker','--country',i],stdout=f,stderr=subprocess.STDOUT,start_new_session=True);active[i]=(p,f,r)
   js(log/'state.json',dict(active=list(active),pending=len(pending),failed=failed,available_gib=round(mem,2),worker_rss_gib=usages,swap_activity=pressure,updated=time.strftime('%F %T')));time.sleep(5)
 finally:
  for p,f,r in active.values():stop(p);f.close()
 allrows=[]
 for r in read(R/'global_country_registry.csv'):
  d=O/'results'/r['country_id'];
  if (d/'metadata.json').exists() and (d/'gini_summary.csv').exists():allrows.extend(read(d/'gini_summary.csv'))
 if allrows:write(O/'summary/global_national_seoa_gini.csv',allrows)
 print('failed:',failed);return bool(failed)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['scan','finalize','validate','run','worker','status']);p.add_argument('--country');p.add_argument('--workers',type=int);a=p.parse_args()
 if a.action=='worker':worker(next(r for r in read(R/'global_country_registry.csv') if r['country_id']==a.country))
 elif a.action=='run':sys.exit(run(a))
 else:globals()[a.action]()
if __name__=='__main__':main()
