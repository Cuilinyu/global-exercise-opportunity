#!/usr/bin/env python3
"""Resolve only the 59 extracted groups; reuse completed audit and cached coordinates."""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p/'repo_paths.py').is_file())
_repo_sys.path.insert(0,str(_repo_root))
from repo_paths import repository_path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64'
import json,csv,hashlib,math,collections,shutil
from pathlib import Path
import numpy as np,rasterio,geopandas as gpd
from sklearn.neighbors import BallTree
BASE=Path(repository_path('inputs/raw'));I=Path(repository_path('outputs/SEOA_radius_sensitivity_v1'));OLD=Path(repository_path('outputs/CSEOA_radius_sensitivity_v1'));D=OLD/'duplicate_resolution';O=OLD/'integration_v2';RAD=[1000,3000,5000,7000,10000];B=262144
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvout(p,a):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def js(p,a):p.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load(p):return np.load(p,mmap_mode='r')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def spans(n):
 for x in range(0,n,B):yield slice(x,min(x+B,n))
def main():
 assert not O.exists(),'Do not overwrite a previous integration'
 rows=read(D/'all_duplicate_records.csv');groups=collections.defaultdict(list)
 for r in rows:groups[int(r['group_id'])].append(r)
 assert len(groups)==59 and len(rows)==118;decisions=[];unresolved=[];drop=[];boundaryconflicts=[]
 for gid,g in sorted(groups.items()):
  assert len(g)==2 and all(r['strict_float_coordinate_match']=='True' for r in g)
  memberships=[json.loads(r['processing_boundary_membership_json']) for r in g]
  assert memberships[0]==memberships[1],('Floating precision changes boundary classification',gid)
  owners=[c for c,inside in memberships[0].items() if inside]
  if len(owners)!=1:unresolved.append({'group_id':gid,'reason':'both or neither processing boundary'});continue
  owner=owners[0];keep=next(r for r in g if r['country_id']==owner);lose=next(r for r in g if r['country_id']!=owner)
  support=keep['within_own_unbuffered']=='True' and keep['worldpop_value']==keep['population']
  buffered_only=lose['within_own_unbuffered']=='False' and lose['within_own_0001deg_buffer']=='True'
  if not (support and buffered_only):unresolved.append({'group_id':gid,'reason':'native population/processing-boundary support incomplete'});continue
  auxiliary=json.loads(keep['global_boundary_membership_json']);conflict=any(v!=memberships[0] for v in auxiliary.values())
  if conflict:boundaryconflicts.append(gid)
  decisions.append(dict(group_id=gid,keep_country=owner,drop_country=lose['country_id'],keep_original_global_index=int(keep['global_original_index']),drop_original_global_index=int(lose['global_original_index']),keep_local_index=int(keep['npy_local_index']),drop_local_index=int(lose['npy_local_index']),longitude=keep['longitude'],latitude=keep['latitude'],keep_population=float(keep['population']),excluded_population=float(lose['population']),drop_is_buffer_only=True,auxiliary_boundary_conflict=conflict,rule='Unique owner in the unbuffered boundary actually used by this 2SFCA run; exact native WorldPop value supports owner. Exclude other buffered observation only in global integration. Auxiliary historical boundary products never replace the actual analysis boundary.'))
  drop.append(int(lose['global_original_index']))
 csvout(D/'duplicate_decisions.csv',decisions)
 js(D/'unresolved_records.json',unresolved)
 if unresolved:raise RuntimeError('Unresolved duplicate ownership; no integration or computation started')
 old=json.loads((OLD/'audit/input_audit.json').read_text());assert all(z['n_common']==z['n_original'] for z in old['countries']);N=old['n_common'];drop=np.array(sorted(drop),dtype='int64');assert len(drop)==59 and len(np.unique(drop))==59
 # Exact discarded-population/saved-accessibility mass only; no facility supply or demand is changed.
 impacts=[];bycountry=collections.defaultdict(list)
 for q in decisions:bycountry[q['drop_country']].append(q)
 for country,dd in bycountry.items():
  d=I/'results'/country;p=load(d/'population.npy');x=load(d/'longitude.npy');y=load(d/'latitude.npy');ii=np.array([q['drop_local_index'] for q in dd],dtype='int64');summary=read(d/'gini_summary.csv');meta=json.loads((d/'metadata.json').read_text());tree=BallTree(np.radians(np.column_stack((y,x))),metric='haversine');removed_tree=BallTree(np.radians(np.column_stack((y[ii],x[ii]))),metric='haversine')
  for k,label in zip('HML',['High_Intensity_Sports','Medium_Intensity_Sports','Low_Intensity_Sports']):
   a=load(d/(k+'SEOA.npy'));f=gpd.read_file(Path(meta['country']['facility_dir'])/(label+'.geojson'));f=f[f.geometry.notna()].copy();f.geometry=f.geometry.apply(lambda z:z if z.is_valid else z.buffer(0));f=f[~f.geometry.is_empty & f.geometry.is_valid];cent=f.to_crs(4326).geometry.centroid;coords=np.radians(np.column_stack((cent.y,cent.x)));near=removed_tree.query_radius(coords,r=10000/6371000,count_only=True)>0;fac=np.flatnonzero(near);stats={r:[] for r in RAD}
   # Diagnostic of only facilities near the excluded records: exact old denominators and hypothetical removed fractions.
   for j in fac:
    ix,dist=tree.query_radius(coords[j:j+1],r=10000/6371000,return_distance=True);idx=ix[0];dist=dist[0]*6371000;removed=np.isin(idx,ii)
    for r in RAD:
     valid=dist<=r;w=np.exp(-.5*(dist[valid]/r)**2);den=float(p[idx[valid]]@w);lost=float(p[idx[valid]][removed[valid]]@w[removed[valid]])
     if lost>0:stats[r].append((int(j),den,lost,lost/den))
   for j,r in enumerate(RAD):
    s=next(z for z in summary if int(z['radius_m'])==r and z['intensity']==k);lostmass=float(a[j,ii]@p[ii]);total=float(s['mean_seoa'])*float(s['population']);ss=stats[r];maxitem=max(ss,key=lambda z:z[3]) if ss else None
    impacts.append(dict(country_id=country,intensity=k,radius_m=r,excluded_buffer_cells=len(ii),excluded_population=float(p[ii].sum()),excluded_population_fraction=float(p[ii].sum()/p.sum()),original_mass_balance_error=float(s['mass_balance_error']),original_population_weighted_seoa_mass=total,masked_out_saved_seoa_mass=lostmass,masked_out_mass_fraction=lostmass/total if total>0 else 0.,nearby_facilities_with_positive_removed_demand=len(ss),max_hypothetical_demand_fraction=maxitem[3] if maxitem else 0.,max_fraction_facility_row=maxitem[0] if maxitem else -1,max_fraction_denominator_population=maxitem[1] if maxitem else 0.,max_fraction_removed_population_weight=maxitem[2] if maxitem else 0.,interpretation='Diagnostic only. Original country 2SFCA legitimately includes boundary buffers; it remains unchanged. Global integration exclusion does NOT remove demand or recompute saved accessibility.'))
   print('IMPACT',country,k,len(fac),'near facilities',flush=True)
 csvout(D/'upstream_2sfca_impact.csv',impacts)
 # A single explicit original-index mask, reused by all five radii and three intensities.
 for name in ['cache','audit','selection','parameters','arrays','statistics','plot_data','table_data','spatial','logs','markers']:(O/name).mkdir(parents=True,exist_ok=True)
 mask=np.lib.format.open_memmap(O/'selection/global_valid_mask_original_index.npy',mode='w+',dtype='bool',shape=(N,));mask[:]=True;mask[drop]=False;mask.flush();np.save(O/'selection/excluded_original_global_indices.npy',drop)
 selected=np.lib.format.open_memmap(O/'selection/selected_original_global_indices.npy',mode='w+',dtype='int64',shape=(N-59,));pos=0
 for sl in spans(N):
  ix=np.flatnonzero(mask[sl])+sl.start;selected[pos:pos+len(ix)]=ix;pos+=len(ix)
 selected.flush();assert pos==N-59
 countries=[];offset=0;countrychanges=[]
 for z in old['countries']:
  c=z['country_id'];start=z['offset'];end=start+z['n_common'];local=mask[start:end];np.save(O/'selection'/(c+'.npy'),local);removed=[q for q in decisions if q['drop_country']==c];lost=sum(q['excluded_population'] for q in removed);new=dict(z);new.update(offset=offset,n_common=z['n_common']-len(removed),common_population=z['common_population']-lost,excluded_population=z['excluded_population']+lost,duplicate_excluded_cells=len(removed),duplicate_excluded_population=lost,original_offset=start,original_n_common=z['n_common'],selected_buffer_only_cells=z['buffer_only_cells']-len(removed),selected_buffer_population=z['buffer_population']-lost);countries.append(new);offset+=new['n_common'];countrychanges.append(dict(country_id=c,country=z['country'],before_cells=z['n_common'],after_cells=new['n_common'],excluded_duplicate_cells=len(removed),before_population=z['common_population'],after_population=new['common_population'],excluded_population=lost,original_buffer_cells=z['buffer_only_cells'],retained_buffer_cells=new['selected_buffer_only_cells']))
 assert offset==N-59
 for name,dtype in [('population','float64'),('longitude','float64'),('latitude','float64'),('country_index','uint16')]:
  src=load(OLD/'cache'/(name+'.npy'));out=np.lib.format.open_memmap(O/'cache'/(name+'.npy'),mode='w+',dtype=dtype,shape=(N-59,));offset=0
  for sl in spans(N):
   v=src[sl][mask[sl]];out[offset:offset+len(v)]=v;offset+=len(v)
  out.flush()
 original_sample=load(OLD/'cache/sample_positions.npy');keep=~np.isin(original_sample,drop);sampleold=np.asarray(original_sample[keep]);sample=sampleold-np.searchsorted(drop,sampleold);np.save(O/'cache/sample_positions.npy',sample);np.save(O/'selection/sample_original_global_indices.npy',sampleold)
 report=dict(old);report.update(countries=countries,n_common=N-59,sample_count=len(sample),sample_positions_sha256=sha(O/'cache/sample_positions.npy'),population_scope='Saved 2SFCA population; only 59 duplicate buffer observations excluded for global integration. All other buffer cells retained.',cross_country_coordinate_duplicates=0,previous_audit=str(OLD/'audit/input_audit.json'),duplicate_resolution=str(D/'duplicate_decisions.csv'),selection_mask_sha256=sha(O/'selection/global_valid_mask_original_index.npy'),original_sample_count=len(original_sample),sampled_excluded_cells=int((~keep).sum()),original_common_cells=N,source_fingerprint=old['source_fingerprint']);js(O/'audit/input_audit.json',report);csvout(O/'audit/country_input_audit.csv',countries);csvout(D/'country_before_after.csv',countrychanges)
 beforepop=sum(z['common_population'] for z in old['countries']);afterpop=sum(z['common_population'] for z in countries);lostpop=sum(q['excluded_population'] for q in decisions)
 summary=dict(all_59_groups_resolved=True,unresolved_count=0,real_duplicate_groups=59,false_rounding_duplicates=0,duplicate_records=118,affected_countries=sorted({r['country_id'] for r in rows}),countries_with_excluded_records=sorted(bycountry),before_cells=N,after_cells=N-59,excluded_cells=59,before_population=beforepop,after_population=afterpop,excluded_population=lostpop,excluded_global_population_fraction=lostpop/beforepop,original_buffer_only_cells=sum(z['buffer_only_cells'] for z in old['countries']),retained_buffer_only_cells=sum(z['selected_buffer_only_cells'] for z in countries),nonduplicate_buffer_cells_deleted=0,auxiliary_boundary_conflict_groups=boundaryconflicts,processing_boundary_precedence='The exact unbuffered country geometry used in the already approved 2SFCA run is authoritative for this integration, per requested rule. Separate historical GAUL/China-edited display boundaries are recorded but do not change the study boundary.',national_npy_and_gini_modified=False,upstream_2sfca_recomputed=False,max_hypothetical_facility_demand_removal_fraction=max(q['max_hypothetical_demand_fraction'] for q in impacts),max_masked_saved_seoa_mass_fraction=max(q['masked_out_mass_fraction'] for q in impacts),integration_output=str(O),selection_mask=str(O/'selection/global_valid_mask_original_index.npy'))
 js(D/'resolution_summary.json',summary);js(O/'markers/prepare.json',dict(complete=True,reused_completed_186_country_audit=True,resolved_duplicates=True));shutil.copy2(D/'resolution_summary.json',O/'audit/duplicate_resolution_summary.json');print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
