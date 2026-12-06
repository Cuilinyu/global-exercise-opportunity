
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import rasterio,ast,types,sys
from rasterio.windows import Window
LABELS=['High_Intensity_Sports_accessibility.tif','Medium_Intensity_Sports_accessibility.tif','Low_Intensity_Sports_accessibility.tif']
def find_country_root(parent,c):
 from model_adapter import country_mapper
 mapper=country_mapper();key=norm(mapper(c['country']));aliases={key,norm(c['country'])}
 registry=read(I/'registry/global_country_registry.csv');r=registry[registry.country_id==c['country_id']].iloc[0]
 aliases|={norm(Path(r.boundary_dir).name),norm(Path(r.facility_dir).name)}
 matches=[p for p in parent.glob('*/*') if p.is_dir() and (norm(mapper(p.name)) in aliases or norm(p.name) in aliases)]
 if len(matches)>1:
  local=[p for p in matches if p.parent.name==c['continent']]
  if len(local)==1:matches=local
 if len(matches)>1:raise Blocked('Ambiguous settlement country directories '+str(matches))
 return matches[0] if matches else None
def original_classifier():
 src=A/'original_scripts/论文公开代码汇总/04_spatial_statistics/urbanrural_accessibility.py';tree=ast.parse(src.read_text(encoding='utf-8-sig'));nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.Import,ast.ImportFrom))];m=types.ModuleType('original_settlement');exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),m.__dict__);m.CONFIG=dict(min_light_threshold=.1,max_light_threshold=500,min_valid_pixel=100,resampling_method=rasterio.enums.Resampling.bilinear,force_crs_check=True,out_nodata_value=255);return m
def urban(c_id):
 c=country(c_id);work=O/'01_reference_data/settlement'/c_id;work.mkdir(parents=True,exist_ok=True);otsuroot=find_country_root(BASE/'result/Output_UrbanRural_Accessibility',c);accroot=find_country_root(BASE/'result/Population accessibility_gray_new(no grass)/Global(no grass)',c)
 if otsuroot is None and accroot is None:raise Blocked(c_id+': missing legacy city classification and original city-grid templates')
 units={}
 if otsuroot:
  for f in otsuroot.rglob('UrbanRural_OTSU_*Sports_accessibility.tif'):units.setdefault(str(f.parent.relative_to(otsuroot)),{})[f.name.replace('UrbanRural_OTSU_','')]=f
 if accroot:
  for f in accroot.rglob('*Sports_accessibility.tif'):
   if f.name in LABELS:units.setdefault(str(f.parent.relative_to(accroot)),{})['template_'+f.name]=f
 if not units:raise Blocked(c_id+': no original city units found')
 sl=slice(c['offset'],c['offset']+c['n_common']);x=load(S/'cache/longitude.npy')[sl];y=load(S/'cache/latitude.npy')[sl];population=load(S/'cache/population.npy')[sl];meta=json.loads((I/'results'/c_id/'metadata.json').read_text());ids=load(I/'results'/c_id/'grid_id.npy')[load(S/'selection'/(c_id+'.npy'))];native=rasterio.Affine(*meta['transform'][:6]);globalzone=np.zeros(len(x),dtype='uint8');ixparts=[];zparts=[];uparts=[];records=[];conflicts=0;classification=None
 with rasterio.open(BASE/'data/LongNTL_2022.tif') as ntl:
  for unitcode,(unit,files) in enumerate(sorted(units.items())):
   available=[files[k] for k in LABELS if k in files];templates=[files['template_'+k] for k in LABELS if 'template_'+k in files];template=(available or templates)[0]
   with rasterio.open(template) as anchor:
    if anchor.crs is None or anchor.crs.to_epsg()!=4326:raise Blocked('Original settlement template CRS requires explicit adapter: '+str(template))
    bounds=anchor.bounds;r0=max(0,int(np.floor((bounds.top-native.f)/native.e))-1);r1=min(meta['height'],int(np.ceil((bounds.bottom-native.f)/native.e))+1);lo=np.searchsorted(ids,r0*meta['width']);hi=np.searchsorted(ids,r1*meta['width']);candidate=np.arange(lo,hi,dtype='int64');candidate=candidate[(x[candidate]>=bounds.left)&(x[candidate]<bounds.right)&(y[candidate]<=bounds.top)&(y[candidate]>bounds.bottom)]
    if not len(candidate):continue
    categories=np.zeros((len(candidate),3),dtype='uint8');sourceinfo=[]
    for k,label in enumerate(LABELS):
     if label not in files:continue
     file=files[label]
     with rasterio.open(file) as src:
      rr,cc=rasterio.transform.rowcol(src.transform,x[candidate],y[candidate]);rr=np.asarray(rr);cc=np.asarray(cc);ok=(rr>=0)&(cc>=0)&(rr<src.height)&(cc<src.width)
      if ok.any():
       rmin=int(rr[ok].min());rmax=int(rr[ok].max());cmin=int(cc[ok].min());cmax=int(cc[ok].max());a=src.read(1,window=Window(cmin,rmin,cmax-cmin+1,rmax-rmin+1));vv=a[rr[ok]-rmin,cc[ok]-cmin];categories[np.flatnonzero(ok),k]=np.where(np.isin(vv,[1,2,3]),vv,0)
      sourceinfo.append(dict(path=str(file),bytes=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns,transform=list(src.transform),shape=[src.height,src.width]))
    recomputed=0
    # Reuse a known label across H/M/L only when the categories agree; classification is accessibility independent.
    known=categories.max(axis=1);bad=np.any((categories>0)&(categories!=known[:,None]),axis=1)
    if bad.any():raise Blocked(c_id+' intensity-specific settlement labels conflict at '+unit)
    categories=np.where((categories==0)&(known[:,None]>0),known[:,None],categories).astype('uint8')
    eligible=np.zeros(len(candidate),bool)
    if np.any(known==0):
     import geopandas as gpd,shapely
     bd=Path(meta['country']['boundary_dir']);fs=sorted(bd.rglob('*_boundaries.gpkg'));ukey=norm(Path(unit).name);matched=[f for f in fs if norm(f.stem.removesuffix('_boundaries'))==ukey]
     if len(matched)==1:
      g=gpd.read_file(matched[0]);assert g.crs.to_epsg()==4326;g=g[g.geometry.notna()].copy();g.geometry=g.geometry.apply(lambda q:q if q.is_valid else q.buffer(0));geom=g.geometry.union_all();eligible=(known==0)&shapely.contains_xy(geom,x[candidate],y[candidate])
     # No unique original unit geometry => retain NoData and report coverage, never fill the rectangle as rural.
    if eligible.any():
     if classification is None:classification=original_classifier()
     if anchor.width*anchor.height>200_000_000:raise Blocked(c_id+' city grid too large for exact legacy classifier under budget: '+unit)
     data,trans,crs=classification.read_viirs_area(ntl,anchor.bounds,anchor.crs);aligned=classification.align_viirs_to_target(data,trans,crs,anchor);labels=classification.classify_urban_rural_otsu(aligned,unit,'shared_original_grid');rr,cc=rasterio.transform.rowcol(anchor.transform,x[candidate],y[candidate]);fallback=labels[np.asarray(rr),np.asarray(cc)]
     for k in range(3):
      valid=categories[:,k]>0
      if np.any(categories[valid,k]!=fallback[valid]):raise Blocked(c_id+' legacy night-light classes not reproducible for '+unit+'; no replacement permitted')
      missing=(~valid)&eligible;recomputed+=int(missing.sum());categories[missing,k]=fallback[missing]
    if np.any(categories[:,0]!=categories[:,1]) or np.any(categories[:,1]!=categories[:,2]):raise Blocked(c_id+' intensity-specific settlement labels conflict at '+unit)
    zone=categories[:,0];valid=zone>0;candidate=candidate[valid];zone=zone[valid];occupied=globalzone[candidate]>0;conflicts+=int(np.sum(occupied&(globalzone[candidate]!=zone)));set_ix=candidate[~occupied];globalzone[set_ix]=zone[~occupied];ixparts.append(candidate);zparts.append(zone);uparts.append(np.full(len(candidate),unitcode,dtype='uint32'));records.append(dict(unit=unit,n_native_observations=len(candidate),missing_intensity_labels_filled=recomputed,template=str(template),sources_json=json.dumps(sourceinfo),mapping='native population centre -> original classified pixel; new missing labels only inside uniquely matched original city geometry; first sorted city wins overlap'))
   if unitcode%50==0:print(c_id,'URBAN UNIT',unitcode,'/',len(units),flush=True)
 if not ixparts or not (globalzone>0).any():raise Blocked(c_id+': no original classification unit covers any selected population cell')
 path=work/'settlement_index_R05km.npy';temp=path.with_suffix('.partial.npy');np.save(temp,globalzone);temp.replace(path)
 path=work/'city_unit_membership_R05km.npz';temp=path.with_suffix('.partial.npz');np.savez_compressed(temp,local_index=np.concatenate(ixparts),zone=np.concatenate(zparts),unit_id=np.concatenate(uparts));temp.replace(path);csvout(work/'unit_source_manifest.csv',records)
 js(work/'coverage.json',dict(country_id=c_id,n_cells=len(x),classified_cells=int((globalzone>0).sum()),missing_cells=int((globalzone==0).sum()),population=float(population.sum()),classified_population=float(population[globalzone>0].sum()),missing_population=float(population[globalzone==0].sum()),classification_coverage=float(population[globalzone>0].sum()/population.sum()),n_units=len(records),overlapping_units_conflicting_zones=conflicts,overlap_rule='first lexicographic city, matching original merge(first)',unknown_code=0,rural_code=1,suburban_code=2,urban_code=3,reclassification='only missing labels, original LongNTL2022 bilinear .009deg city grids and original MultiOtsu recipe; existing valid labels must reproduce exactly before filling',population_resampled=False))
 return [work/'settlement_index_R05km.npy',work/'city_unit_membership_R05km.npz',work/'coverage.json',work/'unit_source_manifest.csv']
def sdi_country(c_id):
 c=country(c_id);work=O/'03_SDI/countries'/c_id;work.mkdir(parents=True,exist_ok=True);zone=load(O/'01_reference_data/settlement'/c_id/'settlement_index_R05km.npy');units=np.load(O/'01_reference_data/settlement'/c_id/'city_unit_membership_R05km.npz');ix=units['local_index'];uz=units['zone'];sl=slice(c['offset'],c['offset']+c['n_common']);arrays=selected_raw();out=mem(work/'SDI_R05km.partial.npy',(3,c['n_common']));out[:]=np.nan;refs=[]
 for j,k in enumerate('HML'):
  a=arrays[j][2,sl]
  for z,label in [(1,'Rural'),(2,'Suburban'),(3,'Urban')]:
   vals=np.asarray(a[ix[uz==z]]);vals=vals[np.isfinite(vals)&(vals>0)];cap=max(float(np.percentile(vals,95)),.01) if len(vals) else np.nan;mean=float(np.minimum(vals,cap).mean()) if len(vals) else np.nan;refs.append(dict(country_id=c_id,settlement=label,intensity=k,positive_reference_observations=len(vals),cap_P95_floor001=cap,positive_winsorized_reference_mean=mean,reference_weighting='equal city-unit pixel observation; city overlap multiplicity retained',zero_rule='valid zeros retained in SDI output, excluded from reference mean'))
   if len(vals) and mean>0:
    mask=zone==z;out[j,mask]=np.minimum(np.asarray(a[mask]),cap)/mean
 out.flush();del out;(work/'SDI_R05km.partial.npy').replace(work/'SDI_R05km.npy');csvout(work/'country_settlement_SDI_references_R05km.csv',refs);return [work/'SDI_R05km.npy',work/'country_settlement_SDI_references_R05km.csv']
def settlement_global():
 m=info();temp=O/'01_reference_data/settlement_index_R05km.partial.npy';z=mem(temp,(m['n_common'],),'uint8');coverage=[]
 for c in m['countries']:
  work=O/'01_reference_data/settlement'/c['country_id'];a=load(work/'settlement_index_R05km.npy');assert len(a)==c['n_common'];z[c['offset']:c['offset']+len(a)]=a;coverage.append(json.loads((work/'coverage.json').read_text()))
 z.flush();del z;temp.replace(O/'01_reference_data/settlement_index_R05km.npy');csvout(O/'01_reference_data/settlement_coverage_R05km.csv',coverage);pop=load(S/'cache/population.npy');z=load(O/'01_reference_data/settlement_index_R05km.npy');stats=aggregate_records(lambda sl:[np.ones(len(pop[sl]))],pop,z,['population'],['count'],['persons']);csvout(O/'01_reference_data/settlement_population_all_levels_R05km.csv',stats);return [O/'01_reference_data/settlement_index_R05km.npy',O/'01_reference_data/settlement_coverage_R05km.csv',O/'01_reference_data/settlement_population_all_levels_R05km.csv']
def settlement_statistics():
 from base_tasks import quartiles
 z=load(O/'01_reference_data/settlement_index_R05km.npy');raw=selected_raw();p=par();pop=load(S/'cache/population.npy');com=load(S/'arrays/baseline_5km.npy')
 def vals(sl):
  x=np.column_stack([a[2,sl] for a in raw]);l=np.clip(np.log1p(x),p['clip_lower'],p['clip_upper']);zz=(l-p['weighted_mean'])/p['weighted_std'];return [x[:,j] for j in range(3)]+[l[:,j] for j in range(3)]+[zz[:,j] for j in range(3)]+[com[sl]]
 df=aggregate_records(vals,pop,z,list('HML')*3+['CSEOA'],['raw']*3+['log1p_winsorized']*3+['global_population_z']*3+['composite_index'],['m2/person']*3+['log1p(m2/person)']*3+['z_score']*3+['composite_index']);csvout(O/'02_accessibility/settlement_accessibility_all_levels_R05km.csv',df);out=quartiles(z);return [O/'02_accessibility/settlement_accessibility_all_levels_R05km.csv',*out]
