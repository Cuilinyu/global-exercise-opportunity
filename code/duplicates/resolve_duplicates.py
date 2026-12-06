
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p/'repo_paths.py').is_file())
_repo_sys.path.insert(0,str(_repo_root))
from repo_paths import repository_path
#!/usr/bin/env python3
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64'
import json,csv,math,hashlib,time
from pathlib import Path
import numpy as np,geopandas as gpd,shapely,rasterio,psutil
BASE=Path(repository_path('inputs/raw'));I=Path(repository_path('outputs/SEOA_radius_sensitivity_v1'));O=Path(repository_path('outputs/CSEOA_radius_sensitivity_v1'));D=O/'duplicate_resolution';RAD=[1000,3000,5000,7000,10000]
def load(p):return np.load(p,mmap_mode='r')
def js(p,a):p.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def csvout(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def boundary(country):
 r=next(z for z in A['countries'] if z['country_id']==country);m=json.loads((I/'results'/country/'metadata.json').read_text());root=Path(m['country']['boundary_dir']);fs=sorted(root.rglob('*_boundaries.gpkg')) or sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.gpkg','.shp','.geojson'));gg=[]
 for p in fs:
  g=gpd.read_file(p);assert g.crs.to_epsg()==4326;g=g[g.geometry.notna()].copy();g.geometry=g.geometry.apply(lambda q:q if q.is_valid else q.buffer(0));gg.extend(g.geometry[~g.geometry.is_empty & g.geometry.is_valid].tolist())
 return shapely.union_all(gg),[str(p) for p in fs]
def sample(src,x,y):
 rr,cc=src.index(x,y)
 if rr<0 or cc<0 or rr>=src.height or cc>=src.width:return None,rr,cc
 a=next(src.sample([(x,y)],masked=True))[0]
 return (None if np.ma.is_masked(a) or not np.isfinite(a) else float(a)),rr,cc
def main():
 global A
 assert psutil.virtual_memory().available>140*1024**3
 assert not D.exists(),'Existing resolution evidence must not be overwritten'
 D.mkdir();A=json.loads((O/'audit/input_audit.json').read_text());keys=load(O/'cache/coordinate_key.npy');owner=load(O/'cache/country_index.npy');lon=load(O/'cache/longitude.npy');lat=load(O/'cache/latitude.npy');pop=load(O/'cache/population.npy')
 order=np.argsort(keys,kind='stable');j=np.flatnonzero(keys[order[1:]]==keys[order[:-1]]);assert len(j)==59;positions=set(int(order[k]) for q in j for k in (q,q+1));groups={}
 for ix in positions:groups.setdefault(int(keys[ix]),[]).append(ix)
 ordered=sorted((key,sorted(pos)) for key,pos in groups.items());del order,keys
 affected=sorted({A['countries'][int(owner[ix])]['country_id'] for ix in positions});print('Affected countries',affected,'groups',len(ordered),'records',len(positions),flush=True)
 country_geometries={};country_files={};metas={};pop_sources={};npys={}
 for country in affected:
  country_geometries[country],country_files[country]=boundary(country);metas[country]=json.loads((I/'results'/country/'metadata.json').read_text());pop_sources[country]=rasterio.open(metas[country]['country']['population_tif']);npys[country]={k:load(I/'results'/country/(k+'SEOA.npy')) for k in 'HML'}
 globalboundaries={}
 for name in ['global_country_boundaries1.gpkg','global_country_boundaries_china_clipped.gpkg','global_country_boundaries_china_replaced.gpkg']:
  path=BASE/'data'/name
  try:
   g=gpd.read_file(path,where='iso3_code IN ('+','.join("'"+c+"'" for c in affected)+')');assert g.crs.to_epsg()==4326
   globalboundaries[name]={c:shapely.union_all(g.loc[g.iso3_code==c].geometry.apply(lambda q:q if q.is_valid else q.buffer(0)).tolist()) for c in affected}
  except Exception as e:raise RuntimeError(str(path)+': '+str(e))
 globalpop={}
 for name in ['global_pop_2022_CN_1km_R2025A_UA_v1.tif','global_population_1km_aligned.tif']:
  p=BASE/'data/population_data'/name
  if p.exists():globalpop[name]=rasterio.open(p)
 rows=[];pairs=[];results=[]
 for gid,(key,pos) in enumerate(ordered,1):
  countries=[A['countries'][int(owner[ix])]['country_id'] for ix in pos];assert len(set(countries))==len(countries)
  dx=max(float(lon[ix]) for ix in pos)-min(float(lon[ix]) for ix in pos);dy=max(float(lat[ix]) for ix in pos)-min(float(lat[ix]) for ix in pos);maxulp=64*max(np.spacing(max(abs(float(lon[ix])),1.)) for ix in pos);maxulpy=64*max(np.spacing(max(abs(float(lat[ix])),1.)) for ix in pos);same=dx<=maxulp and dy<=maxulpy
  info=[]
  for ix,c in zip(pos,countries):
   z=A['countries'][int(owner[ix])];assert z['n_original']==z['n_common'],'Pre-existing filtered common mask needs explicit mapping';local=ix-z['offset'];meta=metas[c];gridid=int(load(I/'results'/c/'grid_id.npy')[local]);rr,cc=divmod(gridid,meta['width']);x=float(lon[ix]);y=float(lat[ix]);point=shapely.Point(x,y);v,pr,pc=sample(pop_sources[c],x,y);assert (pr,pc)==(rr,cc) and v==float(pop[ix]);geom=country_geometries[c]
   q=dict(group_id=gid,global_original_index=ix,country_id=c,country=z['country'],longitude=x,latitude=y,longitude_hex=x.hex(),latitude_hex=y.hex(),npy_local_index=local,grid_id=gridid,row=rr,col=cc,population=float(pop[ix]),worldpop_value=v,population_source=meta['country']['population_tif'],metadata_source=str(I/'results'/c/'metadata.json'),grid_transform_json=json.dumps(meta['transform']),boundary_files_json=json.dumps(country_files[c]),within_own_unbuffered=bool(geom.contains(point)),covered_by_own_unbuffered=bool(geom.covers(point)),within_own_0001deg_buffer=bool(geom.buffer(.001).contains(point)),distance_to_own_boundary_deg=float(geom.boundary.distance(point)),strict_float_coordinate_match=same,group_max_dx_deg=dx,group_max_dy_deg=dy)
   for other in countries:q['within_processing_'+other]=bool(country_geometries[other].contains(point))
   # Keep varying-country membership in one JSON field for a uniform CSV schema.
   q['processing_boundary_membership_json']=json.dumps({other:bool(country_geometries[other].contains(point)) for other in countries})
   for other in countries:del q['within_processing_'+other]
   q['global_boundary_membership_json']=json.dumps({name:{other:bool(g[other].contains(point)) for other in countries} for name,g in globalboundaries.items()})
   q['global_population_samples_json']=json.dumps({name:dict(zip(['population','row','col'],sample(src,x,y))) for name,src in globalpop.items()})
   for other in countries:q['worldpop_'+other]=sample(pop_sources[other],x,y)[0]
   q['cross_worldpop_samples_json']=json.dumps({other:q.pop('worldpop_'+other) for other in countries})
   for k in 'HML':
    q[k+'_source']=str(I/'results'/c/(k+'SEOA.npy'))
    for r,vv in zip(RAD,npys[c][k][:,local]):q[f'{k}_{r//1000}km']=float(vv)
   rows.append(q);info.append(q)
  # Evidence only: no silent decisions until all boundary/population checks have been evaluated.
  results.append(dict(group_id=gid,countries=countries,original_global_indices=pos,coordinate_match_within_64ULP=same,max_dx_degrees=dx,max_dy_degrees=dy,records=info))
 csvout(D/'all_duplicate_records.csv',rows);js(D/'duplicate_evidence.json',dict(n_flagged_pairs=59,n_groups=len(ordered),n_records=len(rows),affected_countries=affected,coordinate_identity_rule='Full float64 equality up to 64 ULP arithmetic tolerance; raw hex and native row/col retained. Microdegree bin collision alone never implies identity.',groups=results));print('Evidence saved',str(D),flush=True)
 print(json.dumps([dict(group_id=g['group_id'],countries=g['countries'],dx=g['max_dx_degrees'],dy=g['max_dy_degrees'],same=g['coordinate_match_within_64ULP'],own=[q['within_own_unbuffered'] for q in g['records']],globalmembership=[json.loads(q['global_boundary_membership_json'])['global_country_boundaries1.gpkg'] for q in g['records']],population=[q['population'] for q in g['records']]) for g in results],indent=2))
if __name__=='__main__':main()
