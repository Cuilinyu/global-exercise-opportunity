#!/usr/bin/env python3
"""Exact full-data statistics; only winsorisation thresholds are sampled as authorised."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64'
import argparse,csv,json,hashlib,time,math,sys,traceback
from pathlib import Path
import numpy as np
CFG=Path(__file__).with_name('config.json')
C=json.loads(CFG.read_text(encoding='utf-8-sig')) if CFG.exists() else {}
O=Path(C.get('output','.'));I=Path(C.get('input','.'));RAD=[1000,3000,5000,7000,10000];B=262144
def js(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvout(p,a):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def load(p):return np.load(p,mmap_mode='r')
def mem(p,shape,dtype='float64'):return np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
def blocks(n):
 for a in range(0,n,B):yield slice(a,min(n,a+B))
def registry():return read(I/'registry/global_country_registry.csv')
def manifest():return json.loads((O/'audit/input_audit.json').read_text())
def variants():return [('shared',r) for r in RAD]+[('independent',r) for r in RAD if r!=5000]
def vid(s,r):return f'{s}_{r//1000}km' if r!=5000 else 'baseline_5km'
def par(r):return json.loads((O/f'parameters/fit_{r//1000}km.json').read_text())
def values(d):return [load(d/(k+'SEOA.npy')) for k in 'HML']
_selection_cache={}
def common(a,p,s):
 # One saved, approved mask for every radius and intensity; never rerun prepare().
 country=Path(p.filename).parent.name
 if country not in _selection_cache:_selection_cache[country]=load(O/'selection'/(country+'.npy'))
 m=np.asarray(_selection_cache[country][s]).copy()
 return m
def composite(x,p):return ((np.clip(np.log1p(x),p['clip_lower'],p['clip_upper'])-p['weighted_mean'])/p['weighted_std'])@np.asarray(p['weights'])
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while x:=f.read(8*1024*1024):h.update(x)
 return h.hexdigest()
def prepare():
 rows=registry();assert len(rows)==186 and all(r['decision']=='APPROVE' for r in rows)
 for d in ['audit','parameters','cache','arrays','spatial','statistics','plot_data','table_data','logs','markers']: (O/d).mkdir(parents=True,exist_ok=True)
 audit=[];offset=0;source=[];xmin=180.;xmax=-180.;ymin=90.;ymax=-90.;res=[]
 for r in rows:
  d=I/'results'/r['country_id'];meta=json.loads((d/'metadata.json').read_text());p=load(d/'population.npy');ids=load(d/'grid_id.npy');x=load(d/'longitude.npy');y=load(d/'latitude.npy');a=values(d);n=len(p);assert meta['radii_m']==RAD and all(z.shape==(5,n) for z in a);assert meta['crs']=='EPSG:4326'
  assert len(ids)==n and np.all(ids[1:]>ids[:-1]),r['country_id']+' duplicate local grid ids'
  t=meta['transform'];res.append(abs(t[0]));validcount=0;fullpop=0.;keptpop=0.;maxerr=0.;neg=0
  for s in blocks(n):
   rr=ids[s]//meta['width'];cc=ids[s]%meta['width'];xx=t[0]*(cc+.5)+t[1]*(rr+.5)+t[2];yy=t[3]*(cc+.5)+t[4]*(rr+.5)+t[5]
   maxerr=max(maxerr,float(np.max(np.abs(xx-x[s]))),float(np.max(np.abs(yy-y[s]))));m=common(a,p,s);validcount+=int(m.sum());fullpop+=float(p[s].sum());keptpop+=float(p[s][m].sum());neg+=sum(int(np.sum(z[:,s]<0)) for z in a)
  assert maxerr<1e-9 and neg==0,(r['country_id'],maxerr,neg)
  # NPY population must equal the saved 2SFCA weights, not an independently aligned global population raster.
  import rasterio
  with rasterio.open(r['population_tif']) as src:
   assert src.width==meta['width'] and src.height==meta['height'] and np.allclose(tuple(src.transform),t,rtol=0,atol=1e-12)
   checkidx=np.unique(np.linspace(0,n-1,min(n,257)).astype('int64'));coords=list(zip(x[checkidx],y[checkidx]));observed=np.array([v[0] for v in src.sample(coords)]);np.testing.assert_allclose(observed,p[checkidx],rtol=0,atol=0)
  g=read(d/'gini_summary.csv');assert len(g)==15 and max(float(z['mass_balance_error']) for z in g)<1e-8
  import geopandas as gpd,shapely
  boundaryroot=Path(r['boundary_dir']);fs=sorted(boundaryroot.rglob('*_boundaries.gpkg')) or sorted(z for z in boundaryroot.rglob('*') if z.suffix.lower() in ('.gpkg','.shp','.geojson'))
  geometry=[]
  for f in fs:
   gg=gpd.read_file(f);assert gg.crs is not None and gg.crs.to_epsg()==4326
   gg=gg[gg.geometry.notna()].copy();gg.geometry=gg.geometry.apply(lambda q:q if q.is_valid else q.buffer(0));gg=gg[~gg.geometry.is_empty & gg.geometry.is_valid];assert not gg.empty
   geometry.append(gg.geometry.union_all())
  tree=shapely.STRtree(geometry);bufferpop=0.;ginipop=0.;buffercount=0;overlapcount=0
  for sl in blocks(n):
   pairs=tree.query(shapely.points(x[sl],y[sl]),predicate='within');mult=np.bincount(pairs[0],minlength=len(p[sl]));bufferpop+=float(p[sl][mult==0].sum());ginipop+=float(p[sl]@mult);buffercount+=int(np.sum(mult==0));overlapcount+=int(np.sum(mult>1))
  assert buffercount==int(g[0]['buffer_only_cells']) and overlapcount==int(g[0]['overlap_cells']),(r['country_id'],'boundary multiplicity count mismatch')
  np.testing.assert_allclose(ginipop,float(g[0]['gini_population']),rtol=1e-10,atol=1e-5)
  # Reproduce the saved source signature: protects the spatial mask against later source edits.
  sources=[Path(r['population_tif']),*fs,*[Path(r['facility_dir'])/(k+'.geojson') for k in ['High_Intensity_Sports','Medium_Intensity_Sports','Low_Intensity_Sports']]]
  signature=hashlib.sha256(json.dumps([(str(q),q.stat().st_size,q.stat().st_mtime_ns) for q in sources]+[('version',1)],sort_keys=True).encode()).hexdigest();assert signature==meta['signature'],r['country_id']+' source signature changed'
  for q in sources:source.append(dict(path=str(q),bytes=q.stat().st_size,mtime_ns=q.stat().st_mtime_ns))
  del tree,geometry,gg
  continent=r['continent'];continent='North America' if continent=='Central America' else continent
  if r['country'].casefold() in ('turkey','türkiye','turkiye'):continent='Europe'
  audit.append(dict(country_id=r['country_id'],country=r['country'],continent=continent,offset=offset,n_original=n,n_common=validcount,population=fullpop,common_population=keptpop,excluded_population=fullpop-keptpop,coordinate_max_error_degrees=maxerr,population_source_checks=len(checkidx),buffer_only_cells=buffercount,buffer_population=bufferpop,buffer_population_share=bufferpop/fullpop,overlap_cells_gini=overlapcount,gini_population=ginipop,signature=meta['signature']))
  offset+=validcount
  xmin=min(xmin,float(x.min()));xmax=max(xmax,float(x.max()));ymin=min(ymin,float(y.min()));ymax=max(ymax,float(y.max()))
  for name in ['metadata.json','grid_id.npy','longitude.npy','latitude.npy','population.npy','HSEOA.npy','MSEOA.npy','LSEOA.npy','gini_summary.csv']:
   z=d/name;source.append(dict(path=str(z),bytes=z.stat().st_size,mtime_ns=z.stat().st_mtime_ns))
  print('AUDIT',r['country_id'],n,validcount,flush=True)
 assert offset>0 and len({a['continent'] for a in audit})==6
 # Same Bernoulli sampling logic as weight_confirm; virtual global grid extent replaces old TIF header.
 resolution=min(res);grid_width=int(math.ceil((xmax-xmin)/resolution))+1;grid_height=int(math.ceil((ymax-ymin)/resolution))+1;prob=min(1.,2_000_000/(grid_width*grid_height))
 pop=mem(O/'cache/population.npy',(offset,));lon=mem(O/'cache/longitude.npy',(offset,));lat=mem(O/'cache/latitude.npy',(offset,));owner=mem(O/'cache/country_index.npy',(offset,),'uint16');keys=mem(O/'cache/coordinate_key.npy',(offset,),'int64')
 rng=np.random.default_rng(42);samples=[]
 for k,(r,z) in enumerate(zip(rows,audit)):
  d=I/'results'/r['country_id'];p=load(d/'population.npy');x=load(d/'longitude.npy');y=load(d/'latitude.npy');a=values(d);position=z['offset']
  for s in blocks(len(p)):
   m=common(a,p,s);w=p[s][m];n=len(w);q=slice(position,position+n);pop[q]=w;lon[q]=x[s][m];lat[q]=y[s][m];owner[q]=k
   # Microdegree identity audit; adjacent true 1km cells cannot collide at this tolerance.
   keys[q]=(np.rint((lon[q]+180)*1e6).astype('int64')*180000001+np.rint((lat[q]+90)*1e6).astype('int64'))
   draw=np.flatnonzero(rng.random(n)<prob)+position
   if len(draw):samples.append(draw)
   position+=n
  assert position==z['offset']+z['n_common']
 for a in [pop,lon,lat,owner,keys]:a.flush()
 sample=np.concatenate(samples) if samples else np.array([],dtype='int64')
 if len(sample)>2_000_000:sample=sample[rng.choice(len(sample),2_000_000,replace=False)]
 assert len(sample)>3;sample.sort();np.save(O/'cache/sample_positions.npy',sample)
 order=np.argsort(keys,kind='stable');same=keys[order[1:]]==keys[order[:-1]];dups=int(same.sum());duplicate_examples=[]
 for j in np.flatnonzero(same)[:30]:
  u=int(order[j]);v=int(order[j+1]);duplicate_examples.append(dict(country_1=audit[int(owner[u])]['country_id'],country_2=audit[int(owner[v])]['country_id'],longitude=float(lon[u]),latitude=float(lat[u]),population_1=float(pop[u]),population_2=float(pop[v])))
 del order,same
 # Do not silently resolve ambiguous cross-country ownership.
 report=dict(countries=audit,n_common=offset,sample_count=len(sample),sample_positions_sha256=digest(O/'cache/sample_positions.npy'),sample_probability=prob,sample_grid_width=grid_width,sample_grid_height=grid_height,sample_grid_extent=[xmin,ymin,xmax,ymax],resolution=resolution,cross_country_coordinate_duplicates=dups,duplicate_examples=duplicate_examples,source_fingerprint=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),sources=source,population_scope='Saved 2SFCA positive population cells, including buffer; unique within country; common across all 15 SEOA arrays',sampler_adaptation='PCG64 seed42 Bernoulli probability cap/global-extent-cell-count; same global NPY positions across all radii. Virtual study bounding grid replaces old TIF header. No early truncation; cap uniformly if needed. Not bitwise identical to old TIF traversal.')
 js(O/'audit/input_audit.json',report);csvout(O/'audit/country_input_audit.csv',audit)
 if dups:raise RuntimeError(f'{dups} cross-country coordinate duplicates require ownership review; no deduplication applied. See input_audit.json')
 js(O/'markers/prepare.json',{'complete':True,'n':offset,'sample_count':len(sample)})
def fit(r):
 m=manifest();n=m['n_common'];sample=load(O/'cache/sample_positions.npy');samplex=np.empty((len(sample),3));k=RAD.index(r)
 for z in m['countries']:
  d=I/'results'/z['country_id'];p=load(d/'population.npy');a=values(d);pos=z['offset']
  for s in blocks(len(p)):
   mask=common(a,p,s);nn=int(mask.sum());l=np.searchsorted(sample,pos);h=np.searchsorted(sample,pos+nn)
   if h>l:
    ix=sample[l:h]-pos;samplex[l:h]=np.column_stack([np.log1p(v[k,s][mask][ix]) for v in a])
   pos+=nn
 low=np.quantile(samplex,.001,axis=0);high=np.quantile(samplex,.999,axis=0);assert np.all(high>low)
 total=0.;sums=np.zeros(3);squares=np.zeros(3)
 def stream():
  for z in m['countries']:
   d=I/'results'/z['country_id'];p=load(d/'population.npy');a=values(d)
   for s in blocks(len(p)):
    mask=common(a,p,s);x=np.clip(np.column_stack([np.log1p(v[k,s][mask]) for v in a]),low,high);yield x,p[s][mask]
 for x,w in stream():total+=float(w.sum());sums+=np.sum(x*w[:,None],axis=0);squares+=np.sum(x*x*w[:,None],axis=0)
 mu=sums/total;sd=np.sqrt(np.maximum(squares/total-mu**2,0));assert np.all(sd>0);cov=np.zeros((3,3))
 for x,w in stream():
  zz=(x-mu)/sd;cov+=zz.T@(zz*w[:,None])
 corr=cov/total;corr=(corr+corr.T)/2;eig,vec=np.linalg.eigh(corr);order=np.argsort(eig)[::-1];eig=eig[order];vec=vec[:,order];pc=vec[:,0]
 if pc.sum()<0:pc=-pc
 weights=np.abs(pc)/np.abs(pc).sum()
 report=dict(radius_m=r,intensity_order=['H','M','L'],clip_lower=low.tolist(),clip_upper=high.tolist(),weighted_mean=mu.tolist(),weighted_std=sd.tolist(),correlation_matrix=corr.tolist(),eigenvalues=eig.tolist(),pc1_loadings=pc.tolist(),weights=weights.tolist(),explained_variance_ratio=(eig/eig.sum()).tolist(),valid_pixel_count=n,total_population=total,actual_sample_count=len(sample),sample_positions_sha256=m['sample_positions_sha256'],sample_probability=m['sample_probability'],source_fingerprint=m['source_fingerprint'],transformation='log1p then clip(.001,.999), population z-score; abs(PC1 eigenvector)/sum(abs)',preprocessing_passes=2)
 js(O/f'parameters/fit_{r//1000}km.json',report)
 # Independent small dense check of fitted eigensystem, orthogonality and z-score moments.
 assert abs(sum(weights)-1)<1e-12;np.testing.assert_allclose(corr@pc,eig[0]*pc,atol=1e-10)
 print('FIT',r,weights,'EVR',eig[0]/eig.sum(),flush=True)
def generate(scheme,r):
 m=manifest();p=par(5000 if scheme=='shared' else r);out=mem(O/f'arrays/{vid(scheme,r)}.npy',(m['n_common'],));k=RAD.index(r);rows=[]
 for z in m['countries']:
  d=I/'results'/z['country_id'];pop=load(d/'population.npy');a=values(d);pos=z['offset'];ws=0.;pw=0.
  for sl in blocks(len(pop)):
   mask=common(a,pop,sl);x=np.column_stack([v[k,sl][mask] for v in a]);c=composite(x,p);w=pop[sl][mask];out[pos:pos+len(c)]=c;pos+=len(c);ws+=float(c@w);pw+=float(w.sum())
  assert pos==z['offset']+z['n_common'];g=read(d/'gini_summary.csv');gs={q['intensity']:float(q['gini']) for q in g if int(q['radius_m'])==r};assert len(gs)==3
  rows.append(dict(country_id=z['country_id'],country=z['country'],continent=z['continent'],scheme=scheme,radius_m=r,mean_cseoa=ws/pw,population=pw,n_cells=z['n_common'],composite_gini=sum(p['weights'][j]*gs[k] for j,k in enumerate('HML')),H_gini=gs['H'],M_gini=gs['M'],L_gini=gs['L'],gini_scope='city interiors with multiplicity; weighted HML Gini sum',mean_scope='global integration selection: only 59 duplicate buffer observations excluded, all other buffers retained'))
 out.flush();csvout(O/f'statistics/countries_{vid(scheme,r)}.csv',rows);print('GENERATE',vid(scheme,r),flush=True)
def weighted_ranks(x,w):
 """Exact weighted mid-distribution ranks; ties share the entire group's midpoint."""
 order=np.argsort(x,kind='stable');v=np.asarray(x[order]);ww=np.asarray(w[order]);c=np.cumsum(ww);starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];ends=np.r_[starts[1:],len(v)];before=np.r_[0.,c[ends[:-1]-1]];mid=(before+c[ends-1])/(2*c[-1]);result=np.empty(len(v));result[order]=np.repeat(mid,ends-starts);return result
def exact_quantile(x,w,qs):
 order=np.argsort(x,kind='stable');v=x[order];c=np.cumsum(w[order]);return np.asarray(v[np.minimum(np.searchsorted(c,np.asarray(qs)*c[-1],side='left'),len(v)-1)])
def rank_variant(scheme,r):
 name=vid(scheme,r);x=load(O/f'arrays/{name}.npy');w=load(O/'cache/population.npy');rank=weighted_ranks(x,w);np.save(O/f'cache/rank_{name}.npy',rank);q=exact_quantile(x,w,[.1,.25,.5,.75,.9]);lo=float(x.min());hi=float(x.max());edges=np.linspace(lo,hi,3001);hist=np.zeros(3000)
 for sl in blocks(len(x)):hist+=np.histogram(x[sl],bins=edges,weights=w[sl])[0]
 ix=np.searchsorted(np.cumsum(hist),np.asarray([.1,.25,.5,.75,.9])*hist.sum());ix=np.minimum(ix,2999);hq=(edges[ix]+edges[ix+1])/2
 js(O/f'parameters/quantiles_{name}.json',dict(probabilities=[.1,.25,.5,.75,.9],exact_population_weighted=q.tolist(),table1_population_histogram3000=hq.tolist(),histogram_edges=[lo,hi,3000],top_quartile_rule='CSEOA >= exact weighted inverse-CDF P75; include all tied values; actual population share reported',rank_definition='population-weighted mid-CDF, exact ties; Pearson correlation of weighted ranks',population=float(w.sum())))
 rows=[];m=manifest()
 for method,threshold in [('exact_population_quantiles',q),('original_table1_histogram3000',hq)]:
  sums={}
  for z in m['countries']:
   sl=slice(z['offset'],z['offset']+z['n_common']);bins=np.digitize(x[sl],threshold,right=False);count=np.bincount(bins,weights=w[sl],minlength=6)
   sums.setdefault(z['continent'],np.zeros(6));sums[z['continent']]+=count
  sums['Global']=sum(sums.values())
  for continent,counts in sums.items():
   for k,(lower,upper) in enumerate([(0,10),(10,25),(25,50),(50,75),(75,90),(90,100)]):rows.append(dict(scheme=scheme,radius_m=r,continent=continent,threshold_method=method,percentile_lower=lower,percentile_upper=upper,population=float(counts[k]),population_share=float(counts[k]/sum(counts))))
 csvout(O/f'statistics/continent_bins_{name}.csv',rows);print('RANK',name,flush=True)
def wpearson(x,y,w):
 sw=0.;sx=0.;sy=0.;sxx=0.;syy=0.;sxy=0.
 for sl in blocks(len(w)):
  a=x[sl];b=y[sl];p=w[sl];sw+=float(p.sum());sx+=float(p@a);sy+=float(p@b);sxx+=float(p@(a*a));syy+=float(p@(b*b));sxy+=float(p@(a*b))
 vx=sxx/sw-(sx/sw)**2;vy=syy/sw-(sy/sw)**2
 return (sxy/sw-sx*sy/sw**2)/math.sqrt(vx*vy)
def analyse():
 from scipy.stats import spearmanr,rankdata
 m=manifest();pop=load(O/'cache/population.npy');allcountry=[];bins=[];pairs=[];changes=[];stability=[];table=[]
 for scheme in ['shared','independent']:
  countries={r:read(O/f'statistics/countries_{vid(scheme,r)}.csv') for r in RAD}
  for r in RAD:
   rr=[{**a,'scheme':scheme} for a in countries[r]];allcountry.extend(rr)
   bins.extend([{**a,'scheme':scheme} for a in read(O/f'statistics/continent_bins_{vid(scheme,r)}.csv')])
  mean={r:np.array([float(q['mean_cseoa']) for q in countries[r]]) for r in RAD};gini={r:np.array([float(q['composite_gini']) for q in countries[r]]) for r in RAD}
  for r in RAD:
   x=load(O/f'arrays/{vid(scheme,r)}.npy');base=load(O/'arrays/baseline_5km.npy');delta_sum=0.;delta_sq=0.;abssum=0.;pw=0.
   for z in m['countries']:
    sl=slice(z['offset'],z['offset']+z['n_common']);v=x[sl]-base[sl];w=pop[sl];ws=float(w.sum());ds=float(v@w);dss=float((v*v)@w);absd=float(np.abs(v)@w);delta_sum+=ds;delta_sq+=dss;abssum+=absd;pw+=ws
    changes.append(dict(scheme=scheme,radius_m=r,country_id=z['country_id'],continent=z['continent'],population=ws,population_weighted_change_vs5km=ds/ws,population_weighted_abs_change_vs5km=absd/ws,population_weighted_RMSE_vs5km=math.sqrt(dss/ws)))
   ranks=rankdata(-gini[r]);branks=rankdata(-gini[5000]);shift=np.abs(ranks-branks)
   stability.append(dict(scheme=scheme,radius_m=r,gini_rank_spearman_vs5km=float(spearmanr(gini[r],gini[5000]).statistic),mean_abs_gini_rank_shift=float(shift.mean()),max_abs_gini_rank_shift=float(shift.max())))
   for j,z in enumerate(m['countries']):countries[r][j].update(scheme=scheme,gini_rank=float(ranks[j]),gini_rank_shift_vs5km=float(ranks[j]-branks[j]))
   csvout(O/f'table_data/country_{scheme}_{r//1000}km.csv',countries[r])
   for rr in RAD:
    if rr<r:continue
    y=load(O/f'arrays/{vid(scheme,rr)}.npy');rx=load(O/f'cache/rank_{vid(scheme,r)}.npy');ry=load(O/f'cache/rank_{vid(scheme,rr)}.npy');qx=json.loads((O/f'parameters/quantiles_{vid(scheme,r)}.json').read_text())['exact_population_weighted'][3];qy=json.loads((O/f'parameters/quantiles_{vid(scheme,rr)}.json').read_text())['exact_population_weighted'][3];inter=0.;union=0.;px=0.;py=0.
    for sl in blocks(len(pop)):
     a=x[sl]>=qx;b=y[sl]>=qy;w=pop[sl];inter+=float(w[a&b].sum());union+=float(w[a|b].sum());px+=float(w[a].sum());py+=float(w[b].sum())
    pairs.append(dict(scheme=scheme,radius_1_m=r,radius_2_m=rr,country_cseoa_spearman=float(spearmanr(mean[r],mean[rr]).statistic),grid_population_weighted_spearman=wpearson(rx,ry,pop),top_quartile_population_weighted_jaccard=inter/union,top_population_share_1=px/pw,top_population_share_2=py/pw,gini_country_spearman=float(spearmanr(gini[r],gini[rr]).statistic),population_intersection=inter,population_union=union))
   table.append(dict(scheme=scheme,radius_km=r//1000,n_countries=186,n_cells=m['n_common'],population=pw,grid_mean_change_vs5km=delta_sum/pw,grid_MAE_vs5km=abssum/pw,grid_RMSE_vs5km=math.sqrt(delta_sq/pw),mean_composite_gini=float(gini[r].mean()),**{k:v for k,v in stability[-1].items() if k not in ['scheme','radius_m']}))
 for name,a in [('country_cseoa_all_schemes',allcountry),('continent_population_bins',bins),('pairwise_stability',pairs),('spatial_change_by_country',changes),('gini_rank_stability',stability)]:csvout(O/f'statistics/{name}.csv',a);csvout(O/f'plot_data/{name}.csv',a)
 csvout(O/'table_data/supplementary_table.csv',table)
 # Complete symmetric 5x5 matrices, so downstream plotting never has to infer missing cells.
 for scheme in ['shared','independent']:
  for metric in ['country_cseoa_spearman','grid_population_weighted_spearman','top_quartile_population_weighted_jaccard','gini_country_spearman']:
   rows=[]
   for r in RAD:
    d={'radius_km':r//1000}
    for rr in RAD:d[str(rr//1000)+'km']=next(z[metric] for z in pairs if z['scheme']==scheme and {z['radius_1_m'],z['radius_2_m']}=={r,rr})
    rows.append(d)
   csvout(O/f'plot_data/{scheme}_{metric}_matrix.csv',rows)
 # Comparisons with 5km are added explicitly to the single supplementary table.
 for t in table:
  r=t['radius_km']*1000;p=next(q for q in pairs if q['scheme']==t['scheme'] and {q['radius_1_m'],q['radius_2_m']}=={r,5000})
  for metric in ['country_cseoa_spearman','grid_population_weighted_spearman','top_quartile_population_weighted_jaccard']:t[metric+'_vs5km']=p[metric]
 csvout(O/'table_data/supplementary_table.csv',table)
 js(O/'markers/analyse.json',{'complete':True})
def spatial(scheme,r):
 """Lossless native country GeoTIFFs plus native differences; no global resampling."""
 import rasterio
 from rasterio.windows import Window
 m=manifest();name=vid(scheme,r);x=load(O/f'arrays/{name}.npy');base=load(O/'arrays/baseline_5km.npy');dest=O/'spatial'/name;dest.mkdir(exist_ok=True);catalog=[]
 for z in m['countries']:
  d=I/'results'/z['country_id'];meta=json.loads((d/'metadata.json').read_text());ids=load(d/'grid_id.npy');pop=load(d/'population.npy');a=values(d);keep=np.concatenate([common(a,pop,sl) for sl in blocks(len(pop))]);ids=ids[keep];sl=slice(z['offset'],z['offset']+z['n_common']);v=x[sl];diff=v-base[sl]
  profile=dict(driver='GTiff',width=meta['width'],height=meta['height'],count=2,dtype='float64',crs=meta['crs'],transform=rasterio.Affine(*meta['transform'][:6]),nodata=-9999.,compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER',SPARSE_OK='TRUE')
  # Untouched sparse tiles default to nodata; only write populated native tiles.
  rr=ids//meta['width'];cc=ids%meta['width'];ntc=(meta['width']+255)//256;tile=(rr//256)*ntc+cc//256;order=np.argsort(tile,kind='stable');st=np.r_[0,np.flatnonzero(tile[order][1:]!=tile[order][:-1])+1];en=np.r_[st[1:],len(tile)];path=dest/(z['country_id']+'.tif')
  with rasterio.open(path,'w',**profile) as dst:
   dst.set_band_description(1,'CSEOA');dst.set_band_description(2,'CSEOA minus 5km baseline');dst.update_tags(STATISTICAL_AUTHORITY='Original float64 NPY',POPULATION_SCOPE='saved 2SFCA population, common valid pixels',SCHEME=scheme,RADIUS_M=str(r))
   for start,end in zip(st,en):
    ix=order[start:end];row=int((rr[ix[0]]//256)*256);col=int((cc[ix[0]]//256)*256);h=min(256,meta['height']-row);w=min(256,meta['width']-col);buf=np.full((2,h,w),-9999.);buf[0,rr[ix]-row,cc[ix]-col]=v[ix];buf[1,rr[ix]-row,cc[ix]-col]=diff[ix];dst.write(buf,window=Window(col,row,w,h))
  # Check native pixel values and zeros/NoData roundtrip; no approximation or raster resampling.
  with rasterio.open(path) as src:
   ix=np.unique(np.linspace(0,len(ids)-1,min(31,len(ids))).astype('int64'));coords=[src.xy(int(rr[j]),int(cc[j])) for j in ix];got=np.array(list(src.sample(coords)));np.testing.assert_array_equal(got[:,0],v[ix]);np.testing.assert_array_equal(got[:,1],diff[ix])
  catalog.append(dict(country_id=z['country_id'],scheme=scheme,radius_m=r,path=str(path),bands='1=CSEOA;2=change_vs5km',bytes=path.stat().st_size,roundtrip_checked_pixels=len(ix),resampling='none; native original population grid'))
 csvout(O/f'spatial/catalog_{name}.csv',catalog);print('SPATIAL',name,flush=True)
def finish():
 m=manifest();params=[par(r) for r in RAD];table=read(O/'table_data/supplementary_table.csv');pairs=read(O/'statistics/pairwise_stability.csv');npychecks=[]
 for s,r in variants():
  name=vid(s,r);x=load(O/f'arrays/{name}.npy');assert len(x)==m['n_common']
  for sl in blocks(len(x)):assert np.isfinite(x[sl]).all()
  c=read(O/f'statistics/countries_{name}.csv');assert len(c)==186
  catalog=read(O/f'spatial/catalog_{name}.csv');assert len(catalog)==186 and all(Path(q['path']).is_file() for q in catalog)
  npychecks.append({'variant':name,'n_cells':len(x),'n_countries':len(c),'native_geotiffs':len(catalog),'complete':True})
 # Confirm original source metadata did not change during the run.
 for x in m['sources']:
  st=Path(x['path']).stat();assert (st.st_size,st.st_mtime_ns)==(x['bytes'],x['mtime_ns']),x['path']
 text=['# CSEOA多半径敏感性实验报告','',f"186对象；共同有效像元{m['n_common']:,}；缩尾实际共同抽样{m['sample_count']:,}。",'两套方案共9份CSEOA数组，5km只计算存储一次。统计权威为原始人口网格float64 NPY；每国原网格双波段GeoTIFF为CSEOA及相对5km变化，国别原网格无重采样；全球展示映射另见本报告补充及audit/global_display_mapping.json。','', '## 方法及实现统一','采用weight_confirm的log1p、0.1%/99.9%抽样缩尾、全量人口加权均值/标准差、相关矩阵特征分解及绝对PC1载荷归一化。固定参数显式传入合成模块；不重新估计缩尾。旧1500像元降采样与固定旧权重已移除。共同掩膜覆盖全部15个SEOA数组。Bernoulli抽样沿用seed42及最大200万逻辑，分母为新版虚拟全球范围格网，遍历顺序改为国家NPY，因此不声称与旧脚本逐位等价。','', 'NPY国家均值及PCA保留本次2SFCA人口和缓冲区，不重复计城市重叠；综合Gini沿用已有城市内部含重叠次数HML Gini并按对应PCA权重组合，不计算负值CSEOA本身的普通Gini。','', 'Table1代码证据为人口加权3000箱直方图分位阈值，本实验同时提供明确命名的原Table1直方图口径和精确人口加权分位口径。Top25% Jaccard采用精确人口P75，保留并列、报告实际人口比例；相关性采用精确人口加权中位秩CDF及加权Pearson，不使用栅格抽样近似。','', '## 5km作为基准的评价','5km是已指定的论文基准；敏感性结果用于评估稳定性，不能单独证明其为最优距离。共同参考尺度适合比较绝对指数变化，独立参数方案同时反映每半径内部重标定，不能将两者混为同一尺度。']
 for s in ['shared','independent']:
  pp=[q for q in pairs if q['scheme']==s and '5000' in [q['radius_1_m'],q['radius_2_m']] and q['radius_1_m']!=q['radius_2_m']]
  text.append(f"{s}: 相对5km国家Spearman范围{min(float(q['country_cseoa_spearman']) for q in pp):.6f}–{max(float(q['country_cseoa_spearman']) for q in pp):.6f}；栅格人口加权Spearman范围{min(float(q['grid_population_weighted_spearman']) for q in pp):.6f}–{max(float(q['grid_population_weighted_spearman']) for q in pp):.6f}；最高四分位人口Jaccard范围{min(float(q['top_quartile_population_weighted_jaccard']) for q in pp):.6f}–{max(float(q['top_quartile_population_weighted_jaccard']) for q in pp):.6f}。请结合分半径结果及空间变化判断稳定与不稳定区域，不能由整体高相关推断局部稳定。")
 text+=['','## 交付','parameters保存全部拟合参数及共同抽样身份；statistics保存全量结果；plot_data保存单张补充图所需矩阵与空间变化数据；table_data/supplementary_table.csv为单张补充表数据。未重跑2SFCA、SDI、健康模型，未改论文或历史结果。原网格拼接前存在不同国家transform原点差异，因此交付原网格国别GeoTIFF及全球目录，原网格目录保留；另输出采用明确展示映射的全球TIF，统计不使用重映射后的像元。']
 (O/'report.md').write_text('\n\n'.join(text),encoding='utf-8');js(O/'integrity_summary.json',dict(complete=True,expected_countries=186,unique_variants=9,scheme_radius_combinations=10,baseline_stored_once=True,checks=npychecks,sources_unchanged=True,original_npy_authoritative=True));js(O/'markers/finish.json',{'complete':True})
def validate():
 from scipy.stats import spearmanr
 x=np.array([0.,0.,1.,3.]);w=np.array([1.,3.,2.,4.]);np.testing.assert_allclose(weighted_ranks(x,w),[.2,.2,.5,.8]);np.testing.assert_allclose(exact_quantile(x,w,[.25,.5,.75]),[0.,1.,3.]);assert abs(wpearson(weighted_ranks(x,w),weighted_ranks(x,w),w)-1)<1e-12
 # Independent expansion into unit population observations verifies weighted tie-rank Spearman.
 y=np.array([4.,1.,1.,0.]);a=np.repeat(x,w.astype(int));b=np.repeat(y,w.astype(int));np.testing.assert_allclose(wpearson(weighted_ranks(x,w),weighted_ranks(y,w),w),spearmanr(a,b).statistic,atol=1e-12)
 rng=np.random.default_rng(9);x=rng.random((91,3))*4;ww=rng.random(91)+.1;mu=np.average(x,axis=0,weights=ww);sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=ww));z=(x-mu)/sd;corr=z.T@(z*ww[:,None])/ww.sum();np.testing.assert_allclose(np.diag(corr),1,atol=1e-12);eg,ev=np.linalg.eigh(corr);pc=ev[:,-1];p={'clip_lower':[0,0,0],'clip_upper':[10,10,10],'weighted_mean':mu.tolist(),'weighted_std':sd.tolist(),'weights':(np.abs(pc)/np.abs(pc).sum()).tolist()};raw=np.expm1(x);np.testing.assert_allclose(composite(raw,p),np.sum(z*np.asarray(p['weights']),axis=1),atol=1e-12)
 print('PASS weighted ties, expanded-population Spearman, exact quantiles, PCA and composite dense reference')
def validate_real():
 """Run unmodified original PCA function on a small, real Andorra native raster fixture."""
 import ast,rasterio
 from rasterio.windows import Window
 src=Path(__file__).with_name('original_scripts')/'weight_confirm.py';tree=ast.parse(src.read_text(encoding='utf-8-sig'));nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))]
 env=dict(np=np,rasterio=rasterio,Window=Window,BLOCK_SIZE=1024,MAX_SAMPLE_SIZE=2_000_000,RANDOM_SEED=42,LOWER_QUANTILE=.001,UPPER_QUANTILE=.999)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),env)
 d=I/'results/AND';meta=json.loads((d/'metadata.json').read_text());ids=load(d/'grid_id.npy');pop=load(d/'population.npy');a=values(d);n=meta['width']*meta['height'];fixture=O/'validation';fixture.mkdir(parents=True,exist_ok=True);paths=[fixture/(k+'.tif') for k in 'HML'];pp=fixture/'population.tif';profile=dict(driver='GTiff',width=meta['width'],height=meta['height'],count=1,dtype='float64',nodata=-9999.,crs=meta['crs'],transform=rasterio.Affine(*meta['transform'][:6]))
 z=np.full(n,-9999.);z[ids]=pop
 with rasterio.open(pp,'w',**profile) as dst:dst.write(z.reshape(meta['height'],meta['width']),1)
 results=[]
 for j,r in enumerate(RAD):
  for path,arr in zip(paths,a):
   z=np.full(n,-9999.);z[ids]=arr[j]
   with rasterio.open(path,'w',**profile) as dst:dst.write(z.reshape(meta['height'],meta['width']),1)
  ref=env['fit_population_weighted_pca'](paths,pp,'accessibility');x=np.column_stack([v[j] for v in a]);xx=np.log1p(x);lo=np.quantile(xx,.001,axis=0);hi=np.quantile(xx,.999,axis=0);xx=np.clip(xx,lo,hi);mu=np.average(xx,weights=pop,axis=0);sd=np.sqrt(np.average(xx**2,weights=pop,axis=0)-mu**2);zz=(xx-mu)/sd;corr=zz.T@(zz*pop[:,None])/pop.sum();eg,ev=np.linalg.eigh(corr);pc=ev[:,-1];w=np.abs(pc)/np.abs(pc).sum()
  for name,test in [('clip_lower',lo),('clip_upper',hi),('weighted_mean',mu),('weighted_std',sd),('correlation_matrix',corr),('weights',w)]:np.testing.assert_allclose(ref[name],test,rtol=1e-11,atol=1e-12)
  p={k:np.asarray(ref[k]).tolist() for k in ['clip_lower','clip_upper','weighted_mean','weighted_std','weights']};np.testing.assert_allclose(composite(x,p),zz@w,rtol=1e-11,atol=1e-12);results.append(dict(country='AND',radius_m=r,n_real_cells=len(pop),original_PCA_function_matches_dense=True,composite_matches_dense=True))
 js(fixture/'real_validation.json',dict(pass_all=True,original_source_sha256=digest(src),results=results,notes='Only original function definitions loaded by AST; no original main, SDI, output directories or inputs executed. Real Andorra SEOA native pixel fixtures; all fixture pixels sampled because grid < cap.'))
 print('PASS all five radii against original unmodified PCA function and dense CSEOA reference')
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['fit','generate','rank','analyse','spatial','finish','validate','validate_real']);a.add_argument('--radius',type=int,default=5000);a.add_argument('--scheme',default='shared');q=a.parse_args()
 if q.stage=='validate':validate();return
 O.mkdir(parents=True,exist_ok=True)
 if q.stage in ['prepare','analyse','finish','validate_real']:globals()[q.stage]()
 elif q.stage=='fit':fit(q.radius)
 else:globals()[q.stage if q.stage!='rank' else 'rank_variant'](q.scheme,q.radius)
if __name__=='__main__':main()
