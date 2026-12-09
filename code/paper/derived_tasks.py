
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import rasterio,geopandas as gpd,shapely
def sdi_global():
 m=info();temp=O/'03_SDI/global_HML_SDI_R05km.partial.npy';out=mem(temp,(3,m['n_common']));refs=[]
 for c in m['countries']:
  d=O/'03_SDI/countries'/c['country_id'];a=load(d/'SDI_R05km.npy');assert a.shape==(3,c['n_common']);out[:,c['offset']:c['offset']+c['n_common']]=a;refs.append(read(d/'country_settlement_SDI_references_R05km.csv'))
 out.flush();del out;temp.replace(O/'03_SDI/global_HML_SDI_R05km.npy');csvout(O/'03_SDI/country_settlement_SDI_references_R05km.csv',pd.concat(refs,ignore_index=True));return [O/'03_SDI/global_HML_SDI_R05km.npy',O/'03_SDI/country_settlement_SDI_references_R05km.csv']
def sdi_pca():
 m=info();a=load(O/'03_SDI/global_HML_SDI_R05km.npy');p=load(S/'cache/population.npy');rng=np.random.default_rng(42);prob=m['sample_probability'];samples=[];positions=[];nvalid=0
 for sl in blocks(m['n_common']):
  x=np.asarray(a[:,sl]).T;valid=np.all(np.isfinite(x)&(x>0),axis=1)&(p[sl]>0);ix=np.flatnonzero(valid);nvalid+=len(ix);take=rng.random(len(ix))<prob
  if take.any():samples.append(np.log(x[ix[take]]));positions.append(ix[take]+sl.start)
 if not samples:raise Blocked('No positive common HML SDI sample for original log-SDI PCA')
 sample=np.vstack(samples);pos=np.concatenate(positions)
 if len(sample)>2_000_000:
  ix=rng.choice(len(sample),2_000_000,replace=False);sample=sample[ix];pos=pos[ix]
 low=np.quantile(sample,.001,axis=0);high=np.quantile(sample,.999,axis=0)
 if not np.all(high>low):raise Blocked('Degenerate original SDI-PCA winsor limits')
 sw=0.;sx=np.zeros(3);sxx=np.zeros(3)
 def stream():
  for sl in blocks(m['n_common']):
   x=np.asarray(a[:,sl]).T;w=p[sl];valid=np.all(np.isfinite(x)&(x>0),axis=1)&(w>0);yield np.clip(np.log(x[valid]),low,high),w[valid]
 for x,w in stream():sw+=w.sum();sx+=(x*w[:,None]).sum(axis=0);sxx+=(x*x*w[:,None]).sum(axis=0)
 mean=sx/sw;sd=np.sqrt(np.maximum(sxx/sw-mean**2,0));assert np.all(sd>0);cov=np.zeros((3,3))
 for x,w in stream():z=(x-mean)/sd;cov+=z.T@(z*w[:,None])
 corr=cov/sw;corr=(corr+corr.T)/2;eig,vec=np.linalg.eigh(corr);order=np.argsort(eig)[::-1];eig=eig[order];pc=vec[:,order[0]];pc=pc if pc.sum()>0 else -pc;weights=np.abs(pc)/np.abs(pc).sum();np.save(O/'03_SDI/SDI_PCA_sample_positions_R05km.npy',pos)
 params=dict(transform='ln(SDI) of joint positive HML cells',clip_lower=low,clip_upper=high,weighted_mean=mean,weighted_std=sd,correlation_matrix=corr,pc1_loadings=pc,weights=weights,eigenvalues=eig,explained_variance=eig/eig.sum(),positive_common_cells=nvalid,total_PCA_population=sw,actual_sample_count=len(sample),sample_seed=42,sample_probability=prob,epsilon_for_synthesis=.0001,CSDI_formula='exp(sum(w_i * ln(max(SDI_i,1e-4))/sd_i)); means cancel against SDI=1 anchor; original synthesis does not re-clip SDI at PCA limits',source='original weight_confirm.py SDI PCA plus original deviation_sum_tif.py calculate_composite')
 js(O/'03_SDI/CSDI_parameters_R05km.json',params);return [O/'03_SDI/CSDI_parameters_R05km.json',O/'03_SDI/SDI_PCA_sample_positions_R05km.npy']
def csdi():
 p=json.loads((O/'03_SDI/CSDI_parameters_R05km.json').read_text());a=load(O/'03_SDI/global_HML_SDI_R05km.npy');temp=O/'03_SDI/global_CSDI_R05km.partial.npy';out=mem(temp,(a.shape[1],));out[:]=np.nan
 for sl in blocks(a.shape[1]):
  x=np.asarray(a[:,sl]).T;valid=np.all(np.isfinite(x)&(x>=0),axis=1);v=np.full(len(x),np.nan);v[valid]=np.exp((np.log(np.maximum(x[valid],1e-4))/p['weighted_std'])@np.asarray(p['weights']));out[sl]=v
 out.flush();del out;temp.replace(O/'03_SDI/global_CSDI_R05km.npy');assert abs(np.exp((np.log(np.ones(3))/p['weighted_std'])@np.asarray(p['weights']))-1)<1e-12;return [O/'03_SDI/global_CSDI_R05km.npy']
def sdi_statistics():
 a=load(O/'03_SDI/global_HML_SDI_R05km.npy');c=load(O/'03_SDI/global_CSDI_R05km.npy');pop=load(S/'cache/population.npy');zone=load(O/'01_reference_data/settlement_index_R05km.npy');df=aggregate_records(lambda sl:[a[j,sl] for j in range(3)]+[c[sl]],pop,zone,['HSDI','MSDI','LSDI','CSDI'],['relative_to_positive_settlement_reference']*4,['ratio']*4,[.5,1.,1.2]);csvout(O/'03_SDI/SDI_all_levels_R05km.csv',df);js(O/'03_SDI/SDI_population_interval_definition.json',dict(intervals=['x<0.50','0.50<=x<1.00','1.00<=x<=1.20','x>1.20'],denominator='valid SDI population; missing reference/unknown settlement is NoData, not zero',zeros='valid zero retained for single intensity; CSDI uses original epsilon=1e-4'))
 for lev in ['country','continent','global','north_south']:csvout(O/f'03_SDI/{lev}_SDI_R05km.csv',df[df.level==lev])
 return [O/'03_SDI/SDI_all_levels_R05km.csv']
def sdi_map(k):
 from rasterio.windows import Window
 a=load(O/'03_SDI/global_CSDI_R05km.npy') if k=='C' else load(O/'03_SDI/global_HML_SDI_R05km.npy')['HML'.index(k)];meta=json.loads((S/'audit/global_display_mapping.json').read_text());profile=meta['profile'];profile['transform']=rasterio.Affine(*profile['transform'][:6]);profile['count']=1;ix=load(S/'cache/mapping_input_indices.npy');rr=load(S/'cache/mapping_rows.npy');cc=load(S/'cache/mapping_cols.npy');tiles=load(S/'cache/mapping_tile_offsets.npy');path=O/f'03_SDI/Global_{k}SDI_R05km.tif';tmp=path.with_suffix('.partial.tif')
 with rasterio.open(tmp,'w',**profile) as dst:
  dst.set_band_description(1,k+'SDI');dst.update_tags(STATISTICAL_AUTHORITY='native selected float64 SDI NPY',RADIUS_M='5000',DISPLAY_MAPPING=str(S/'audit/global_display_mapping.json'))
  for start,end in tiles:
   start=int(start);end=int(end);row=int(rr[start]//256*256);col=int(cc[start]//256*256);h=min(256,profile['height']-row);w=min(256,profile['width']-col);buf=np.full((h,w),-9999.);v=a[ix[start:end]];buf[rr[start:end]-row,cc[start:end]-col]=np.where(np.isfinite(v),v,-9999.);dst.write(buf,1,window=Window(col,row,w,h))
 with rasterio.open(tmp) as src:
  j=np.unique(np.linspace(0,len(ix)-1,101).astype('int64'));got=np.array([x[0] for x in src.sample([src.xy(int(rr[q]),int(cc[q])) for q in j])]);v=a[ix[j]];np.testing.assert_array_equal(got,np.where(np.isfinite(v),v,-9999.))
 tmp.replace(path);return [path]
def china_scope():
 c=country('CHN');registry=read(I/'registry/global_country_registry.csv');r=registry[registry.country_id=='CHN'].iloc[0];source=BASE/'data/global_country_boundaries1.gpkg';g=gpd.read_file(source,where="iso3_code = 'TWN'");notes=[]
 if g.empty:
  js(O/'audit/china_spatial_scope_R05km.json',dict(status='NEEDS_REVIEW',reason='No independent TWN geometry in available named boundary; Taiwan inclusion cannot be inferred from population totals',population_source=r.population_tif,facility_source=r.facility_dir,boundary_source=r.boundary_dir));return [O/'audit/china_spatial_scope_R05km.json']
 tw=g.geometry.union_all();pop=load(S/'cache/population.npy');x=load(S/'cache/longitude.npy');y=load(S/'cache/latitude.npy');n=0;p=0.
 for sl0 in blocks(c['n_common']):
  sl=slice(c['offset']+sl0.start,c['offset']+sl0.stop);inside=shapely.contains_xy(tw,x[sl],y[sl]);n+=int(inside.sum());p+=float(pop[sl][inside].sum())
 facilities=[]
 for k,label in zip('HML',['High_Intensity_Sports','Medium_Intensity_Sports','Low_Intensity_Sports']):
  path=Path(r.facility_dir)/(label+'.geojson');f=gpd.read_file(path).to_crs(4326);f=f[f.geometry.notna()];cent=f.geometry.centroid;inside=shapely.contains_xy(tw,cent.x.to_numpy(),cent.y.to_numpy());facilities.append(dict(intensity=k,n_centres_inside_TWN=int(inside.sum()),source=str(path)))
 bd=[]
 for path in Path(r.boundary_dir).rglob('*_boundaries.gpkg'):
  f=gpd.read_file(path).to_crs(4326);f=f[f.geometry.notna()];inter=f.geometry.intersects(tw)
  if inter.any():bd.append(str(path))
 with rasterio.open(r.population_tif) as src:
  rr0,cc0=src.index(tw.bounds[0],tw.bounds[3]);rr1,cc1=src.index(tw.bounds[2],tw.bounds[1]);window=rasterio.windows.Window(max(0,cc0),max(0,rr0),max(0,min(src.width,cc1+1)-max(0,cc0)),max(0,min(src.height,rr1+1)-max(0,rr0)));positive=0;rawsum=0.
  if window.width>0 and window.height>0:
   data=src.read(1,window=window,masked=True);rs,cs=np.indices(data.shape);xx,yy=src.transform*(cs+window.col_off+.5,rs+window.row_off+.5);valid=shapely.contains_xy(tw,xx,yy)&(~np.ma.getmaskarray(data))&np.isfinite(data.data)&(data.data>0);positive=int(valid.sum());rawsum=float(data.data[valid].sum(dtype='float64'))
 report=dict(status='CHECKED_WITH_SCOPE_LIMITATIONS',actual_selected_CHN_population_inside_TWN_geometry=p,actual_selected_cells_inside_TWN_geometry=n,source_worldpop_positive_cells_inside_TWN_geometry=positive,source_worldpop_population_inside_TWN_geometry=rawsum,facility_centres=facilities,boundary_files_intersecting_TWN=bd,TWN_geometry_source=str(source),development_health_scope='Original national loaders use CHN/China labels and original sources/years. Labels alone do not prove subnational Taiwan inclusion; no population-difference inference or unapproved replacement performed.',all_scope_checks_are_direct_spatial_checks=True)
 js(O/'audit/china_spatial_scope_R05km.json',report);return [O/'audit/china_spatial_scope_R05km.json']
