#!/usr/bin/env python3
"""Spatial display and coverage outputs; original selected NPY remains statistical authority."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import pipeline as P
from pathlib import Path
import sys,json,math
import numpy as np,rasterio
from rasterio.windows import Window
O=P.O;I=P.I;B=P.B;RAD=P.RAD
def mapping():
 x=P.load(O/'cache/longitude.npy');y=P.load(O/'cache/latitude.npy');n=len(x)
 template=Path(repository_path('inputs/raw/data/population_data/global_pop_2022_CN_1km_R2025A_UA_v1.tif'))
 with rasterio.open(template) as src:t=src.transform;width=src.width;height=src.height;crs=src.crs
 assert crs.to_epsg()==4326 and t.b==t.d==0 and t.a>0 and t.e<0
 rr=np.empty(n,dtype='int32');cc=np.empty(n,dtype='int32');key=np.empty(n,dtype='int64');dist=np.empty(n)
 for sl in P.blocks(n):
  r=(y[sl]-t.f)/t.e;c=(x[sl]-t.c)/t.a;rr[sl]=np.floor(r).astype('int32');cc[sl]=np.floor(c).astype('int32');key[sl]=rr[sl].astype('int64')*width+cc[sl];dist[sl]=(r-(rr[sl]+.5))**2+(c-(cc[sl]+.5))**2
 assert rr.min()>=0 and cc.min()>=0 and rr.max()<height and cc.max()<width
 order=np.argsort(key,kind='stable');sortedkey=key[order];duplicatekey=np.unique(sortedkey[1:][sortedkey[1:]==sortedkey[:-1]]);keep=np.ones(n,dtype='bool');collisions=[];actualnewduplicates=[]
 for k in duplicatekey:
  lo=np.searchsorted(sortedkey,k,'left');hi=np.searchsorted(sortedkey,k,'right');ix=order[lo:hi];dx=float(np.ptp(x[ix]));dy=float(np.ptp(y[ix]))
  if dx<1e-10 and dy<1e-10:actualnewduplicates.append(dict(indices=ix.tolist(),dx=dx,dy=dy))
  dd=dist[ix];best=np.flatnonzero(np.abs(dd-dd.min())<=max(1e-25,64*np.spacing(max(float(dd.min()),1e-15))));keep[ix]=False
  if len(best)==1:keep[ix[best[0]]]=True
  collisions.append(dict(global_row=int(k//width),global_col=int(k%width),source_indices_json=json.dumps(ix.tolist()),native_longitude_span=dx,native_latitude_span=dy,display_kept_index=int(ix[best[0]]) if len(best)==1 else -1,rule='Nearest native centre to target display-pixel centre; exact distance ties -> display NoData. Statistical selection remains unchanged.'))
 if actualnewduplicates:
  P.js(O/'audit/new_true_duplicates_during_mapping.json',actualnewduplicates);raise RuntimeError('New true duplicates beyond resolved59; stop without scientific computation')
 del order,sortedkey,key
 ix=np.flatnonzero(keep);tile=(rr[ix]//256)*((width+255)//256)+cc[ix]//256;order=np.argsort(tile,kind='stable');ix=ix[order];tile=tile[order];starts=np.r_[0,np.flatnonzero(tile[1:]!=tile[:-1])+1];ends=np.r_[starts[1:],len(ix)]
 np.save(O/'cache/mapping_input_indices.npy',ix);np.save(O/'cache/mapping_rows.npy',rr[ix]);np.save(O/'cache/mapping_cols.npy',cc[ix]);np.save(O/'cache/mapping_tile_offsets.npy',np.column_stack((starts,ends)))
 profile=dict(driver='GTiff',width=width,height=height,crs=str(crs),transform=list(t),dtype='float64',nodata=-9999.,compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER',SPARSE_OK='TRUE')
 P.js(O/'audit/global_display_mapping.json',dict(profile=profile,template=str(template),statistical_source_cells=n,display_source_cells=len(ix),target_collision_groups=len(collisions),collision_rule='Nearest native centre, ties NoData; applies identically to all intensity/radius/scheme maps. Does not modify selection mask, population or any statistics.',max_nearest_centre_displacement_pixels=float(np.sqrt(dist[ix]).max()),mapping_input_indices_sha256=P.digest(O/'cache/mapping_input_indices.npy'),global_population_values_used_as_weights=False,statistical_authority='original saved positive NPY population after the resolved59 integration mask'))
 if collisions:P.csvout(O/'audit/display_mapping_collisions.csv',collisions)
 print('GLOBAL MAPPING',n,'statistical cells',len(ix),'display cells',len(collisions),'display collisions',flush=True)
def raster(path,arrays,descriptions,tags):
 meta=json.loads((O/'audit/global_display_mapping.json').read_text());profile=meta['profile'];profile['transform']=rasterio.Affine(*profile['transform'][:6]);profile['count']=len(arrays);ix=P.load(O/'cache/mapping_input_indices.npy');rr=P.load(O/'cache/mapping_rows.npy');cc=P.load(O/'cache/mapping_cols.npy');tiles=P.load(O/'cache/mapping_tile_offsets.npy');path.parent.mkdir(exist_ok=True)
 with rasterio.open(path,'w',**profile) as dst:
  for band,name in enumerate(descriptions,1):dst.set_band_description(band,name)
  dst.update_tags(STATISTICAL_AUTHORITY='selected original float64 NPY; TIFF is a nearest-centre spatial display',POPULATION_RESAMPLED='NO',**tags)
  for start,end in tiles:
   start=int(start);end=int(end);row=int((rr[start]//256)*256);col=int((cc[start]//256)*256);h=min(256,profile['height']-row);w=min(256,profile['width']-col);buf=np.full((len(arrays),h,w),-9999.)
   for j,a in enumerate(arrays):buf[j,rr[start:end]-row,cc[start:end]-col]=a[ix[start:end]]
   dst.write(buf,window=Window(col,row,w,h))
 # Original values including zeros survive float64 raster writing exactly.
 j=np.unique(np.linspace(0,len(ix)-1,min(len(ix),97)).astype('int64'))
 with rasterio.open(path) as src:
  observed=np.array(list(src.sample([src.xy(int(rr[k]),int(cc[k])) for k in j])))
  for band,a in enumerate(arrays):np.testing.assert_array_equal(observed[:,band],a[ix[j]])
 return dict(path=str(path),bytes=path.stat().st_size,bands=descriptions,roundtrip_pixels=len(j),no_population_resampling=True)
def hml(k):
 m=P.manifest();out=P.mem(O/f'arrays/raw_{k}.npy',(5,m['n_common']))
 for z in m['countries']:
  d=I/'results'/z['country_id'];a=P.load(d/(k+'SEOA.npy'));selection=P.load(O/'selection'/(z['country_id']+'.npy'));pos=z['offset']
  for sl in P.blocks(a.shape[1]):
   v=a[:,sl][:,selection[sl]];out[:,pos:pos+v.shape[1]]=v;pos+=v.shape[1]
  assert pos==z['offset']+z['n_common']
 out.flush();catalog=raster(O/'spatial'/f'Global_{k}SEOA_five_radii.tif',[out[j] for j in range(5)],[f'{k}SEOA_{r//1000}km_m2_per_person' for r in RAD],dict(INTENSITY=k,RADII_M=json.dumps(RAD)))
 P.js(O/f'spatial/global_{k}_catalog.json',catalog);print('GLOBAL HML',k,flush=True)
def cseoa(s,r):
 name=P.vid(s,r);a=P.load(O/f'arrays/{name}.npy');base=P.load(O/'arrays/baseline_5km.npy');difference=P.mem(O/f'cache/difference_{name}.npy',(len(a),))
 for sl in P.blocks(len(a)):difference[sl]=a[sl]-base[sl]
 difference.flush();catalog=raster(O/'spatial'/f'Global_CSEOA_{name}.tif',[a,difference],['CSEOA','CSEOA_difference_from_5km'],dict(SCHEME=s,RADIUS_M=str(r)))
 P.js(O/f'spatial/global_{name}_catalog.json',catalog);print('GLOBAL CSEOA',name,flush=True)
def coverage():
 m=P.manifest();pop=P.load(O/'cache/population.npy');arrays=[P.load(O/f'arrays/raw_{k}.npy') for k in 'HML'];rows=[]
 for j,r in enumerate(RAD):
  sums={}
  for z in m['countries']:
   sl=slice(z['offset'],z['offset']+z['n_common']);p=pop[sl];v=np.column_stack([a[j,sl] for a in arrays]);sums.setdefault(z['continent'],np.zeros(6));sums[z['continent']]+=np.r_[p.sum(),[(p[v[:,k]>0]).sum() for k in range(3)],p[np.any(v>0,axis=1)].sum(),p[np.all(v>0,axis=1)].sum()]
  sums['Global']=sum(sums.values())
  for continent,x in sums.items():
   for k,name in enumerate(['H','M','L','any_HML','all_HML'],1):rows.append(dict(radius_m=r,continent=continent,intensity_coverage=name,population_total=float(x[0]),population_with_positive_accessibility=float(x[k]),population_coverage_share=float(x[k]/x[0]),scope='same global selection mask for all radii/intensities; valid zero accessibility retained'))
 P.csvout(O/'statistics/population_coverage.csv',rows);P.csvout(O/'plot_data/population_coverage.csv',rows)
def finish():
 P.finish();mapping=json.loads((O/'audit/global_display_mapping.json').read_text());summary=json.loads((O/'integrity_summary.json').read_text());catalog=[]
 for k in 'HML':
  a=P.load(O/f'arrays/raw_{k}.npy');assert a.shape==(5,P.manifest()['n_common']);catalog.append(json.loads((O/f'spatial/global_{k}_catalog.json').read_text()))
 for s,r in P.variants():catalog.append(json.loads((O/f'spatial/global_{P.vid(s,r)}_catalog.json').read_text()))
 for c in catalog:
  with rasterio.open(c['path']) as src:assert src.count==len(c['bands']) and src.nodata==-9999. and src.width==mapping['profile']['width']
 summary.update(global_HML_geotiffs=3,global_HML_band_groups=15,global_CSEOA_geotiffs=9,global_raster_checks_pass=True,single_selection_mask_all_15_inputs=True,duplicate_resolution=json.loads((O/'audit/duplicate_resolution_summary.json').read_text()))
 P.js(O/'integrity_summary.json',summary);P.js(O/'spatial/global_raster_catalog.json',catalog)
 with (O/'report.md').open('a',encoding='utf-8') as f:f.write('\n\n## 59组重复处理及全球地图\n仅复用已完成186国审计。以原2SFCA使用的未缓冲国家几何和对应WorldPop值解决59组重复，全局整合排除59条缓冲观察，其余缓冲观察保留。国家NPY、Gini、供需分母完全不变。另存全球边界23组冲突已记录，未替换本次原始研究边界。\n\n新增3份五波段H/M/L全球GeoTIFF及9份双波段CSEOA全球GeoTIFF，基于原全球WorldPop网格作最近中心展示映射，所有半径/强度共用同一映射；空间碰撞不改变统计掩膜和人口，距离并列的展示像元为NoData，不求均值或叠加人口。正式统计始终使用原始NPY人口及筛选后的50,760,772个观察。详见audit/global_display_mapping.json。\n')
 P.js(O/'markers/global_finish.json',{'complete':True})
if __name__=='__main__':
 stage=sys.argv[1]
 if stage in ['mapping','coverage','finish']:globals()[stage]()
 elif stage=='hml':hml(sys.argv[2])
 elif stage=='cseoa':cseoa(sys.argv[2],int(sys.argv[3]))
 else:raise ValueError(stage)
