"""Exact regular-grid Robinson sampling; reference uses installed Cartopy KDTree.
No fitting of research indicators. Original render functions are AST-isolated.
"""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import os,time,json,ast,hashlib,resource,traceback
os.environ['MPLBACKEND']='Agg'
import numpy as np, rasterio, matplotlib.pyplot as plt
from rasterio.enums import Resampling
from rasterio.windows import Window
from cartopy import crs as ccrs, img_transform as it
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.figure import Figure
from matplotlib import colors as mc
import geopandas as gpd
import psutil
O=Path(repository_path('outputs/SEOA_paper_updated_5km_v2'))
S=O.parent/'CSEOA_radius_sensitivity_v1/integration_v2'
R=O/'12_paper_figures'; C=Path(__file__).parent
from matplotlib import font_manager
for font in (C/'fonts').glob('*.ttf'):font_manager.fontManager.addfont(str(font))
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,default=str));tmp.replace(p)
def guard():
 if psutil.virtual_memory().available<128*1024**3:raise RuntimeError('RESOURCE_WAIT: system available memory below 128 GiB')
def load_original(name):
 tree=ast.parse((C/'original_maps'/name).read_text());nodes=[]
 for n in tree.body:
  if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.FunctionDef,ast.ClassDef)):nodes.append(n)
 # Only renderer/constants are loaded; no top-level mkdir, main, or calculation is executed.
 class Dpi(ast.NodeTransformer):
  def visit_Assign(self,n):
   if any(isinstance(t,ast.Name) and t.id in ('RASTER_DPI','PNG_DPI') for t in n.targets):n.value=ast.Constant(300)
   return self.generic_visit(n)
 module=Dpi().visit(ast.Module(body=nodes,type_ignores=[]));ast.fix_missing_locations(module)
 ns={};exec(compile(module,name,'exec'),ns);return ns
def grid(src):
 src_crs=ccrs.PlateCarree();proj=ccrs.Robinson()
 f=plt.figure();a=f.add_subplot(projection=proj);a.set_global();extent=a.get_extent(proj);nx,ny=a._regrid_shape_aspect(1200,extent);plt.close(f)
 tx,ty,te=it.mesh_projection(proj,nx,ny,x_extents=extent[:2],y_extents=extent[2:])
 b=src.bounds
 # Exactly the linspace+half-step centres used by Cartopy warp_array.
 xs=np.linspace(b.left,b.right,src.width,endpoint=False);xs+=(b.right-b.left)/src.width/2
 ys=np.linspace(b.bottom,b.top,src.height,endpoint=False);ys+=(b.top-b.bottom)/src.height/2
 xyz=src_crs.transform_points(proj,tx.ravel(),ty.ravel());x=xyz[:,0].reshape(tx.shape);y=xyz[:,1].reshape(tx.shape)
 finite=np.isfinite(x)&np.isfinite(y)
 def nearest(v,centres):
  z=np.searchsorted(centres,np.where(np.isfinite(v),v,centres[0]));lo=np.clip(z-1,0,len(centres)-1);hi=np.clip(z,0,len(centres)-1)
  return np.where(np.abs(v-centres[hi])<np.abs(v-centres[lo]),hi,lo)
 cols=nearest(x,xs);ascrows=nearest(y,ys);rows=src.height-1-ascrows
 back=proj.transform_points(src_crs,x.ravel(),y.ravel());dx=np.abs(tx-back[:,0].reshape(tx.shape))/np.ptp(proj.x_limits);dy=np.abs(ty-back[:,1].reshape(ty.shape))/np.ptp(proj.y_limits)
 valid=finite&(dx<=.1)&(dy<=.1)&(x>=xs[0]-(xs[1]-xs[0])/2)&(x<=xs[-1]+(xs[1]-xs[0])/2)&(y>ys[0]-(ys[1]-ys[0])/2)&(y<ys[-1]+(ys[1]-ys[0])/2)
 return dict(tx=tx,ty=ty,extent=te,xs=xs,ys=ys,rows=rows,cols=cols,ascrows=ascrows,valid=valid,x=x,y=y)
def verify_reference(g):
 """All target pixels compared to installed Cartopy, not a sampled subset.
 On a Cartesian source lattice all excluded latitude rows are farther than
 both bracketing rows for every longitude. Keeping all longitudes and the
 two bracketing latitude rows therefore leaves the exact NN unchanged.
 """
 t=time.perf_counter();ny,nx=g['tx'].shape;ref=np.zeros((ny,nx),np.int64);bad=0;comparisons=0
 for j in range(ny):
  f=np.isfinite(g['y'][j]);v=g['y'][j][f]
  if not len(v):continue
  # Robinson inverse latitude is constant along each projected horizontal row.
  if np.ptp(v)>1e-8:raise ValueError('Inverse latitude not constant: row pruning proof does not apply')
  k=int(np.searchsorted(g['ys'],v[0]));iy=np.unique(np.clip([k-1,k],0,len(g['ys'])-1))
  sx,sy=np.meshgrid(g['xs'],g['ys'][iy]);ids=iy[:,None]*len(g['xs'])+np.arange(len(g['xs']))[None,:]
  result=it.regrid(ids,sx,sy,ccrs.PlateCarree(),ccrs.Robinson(),g['tx'][j:j+1],g['ty'][j:j+1],mask_extrapolated=False)
  ref[j]=np.ma.filled(result,0).ravel();m=g['valid'][j];expected=g['ascrows'][j]*len(g['xs'])+g['cols'][j]
  bad+=np.count_nonzero(ref[j][m]!=expected[m]);comparisons+=m.sum()
  if j%100==0:print('REFERENCE_ROW',j,'of',ny,flush=True)
 report=dict(reference='installed Cartopy regrid KDTree; exact two-bracketing-latitude restriction, all original longitude centres',reference_scope='every Robinson target pixel; no source resolution change',comparisons=int(comparisons),index_mismatches=int(bad),seconds=time.perf_counter()-t,target_shape=[ny,nx],regrid_shape=1200,mask_rule='installed Cartopy full original global bounds and roundtrip tolerance 0.1',proof='For a regular Cartesian PlateCarree grid, squared Euclidean distance separates into independent longitude and latitude terms. Any non-bracketing source row is farther for every longitude. No inverse-latitude variation above 1e-8 degrees was allowed.')
 save(R/'07_reports/projection_equivalence.json',report)
 if bad:raise ValueError(f'Projection index mismatch {bad}; optimization forbidden')
 return ref
def sample_native(src,band,g):
 out=np.full(g['rows'].shape,np.nan,np.float32);valid=g['valid'];rs=g['rows'];cs=g['cols']
 # Read source tiles without prior resampling, retain native float32 rendering precision.
 bh,bw=src.block_shapes[band-1];keys=(rs//bh)*((src.width+bw-1)//bw)+(cs//bw);flat=np.flatnonzero(valid)
 order=flat[np.argsort(keys.ravel()[flat],kind='stable')];ks=keys.ravel()[order];starts=np.r_[0,np.flatnonzero(np.diff(ks))+1,len(order)]
 for begin,end in zip(starts[:-1],starts[1:]):
  ix=order[begin:end];rr=rs.ravel()[ix];cc=cs.ravel()[ix];r0=int(rr[0]//bh*bh);c0=int(cc[0]//bw*bw)
  data=src.read(band,window=Window(c0,r0,min(bw,src.width-c0),min(bh,src.height-r0))).astype(np.float32)
  vals=data[rr-r0,cc-c0];vals[np.isclose(vals,src.nodata)]=np.nan;out.ravel()[ix]=vals
 return out
def fit_display_knots(paths,composite=False):
 vals=[];levels=np.array([0,.01,.05,.15,.35,.60,.82,.94,.99,1],np.float32)
 for path,band in paths:
  with rasterio.open(path) as s:
   scale=min(1200/s.width,1200/s.height,1);a=s.read(band,out_shape=(max(1,int(s.height*scale)),max(1,int(s.width*scale))),resampling=Resampling.nearest).astype(np.float32);a[np.isclose(a,s.nodata)]=np.nan
   if not composite:a=np.log1p(np.where(a>=0,a,np.nan));a=a[a>0]
   vals.append(a[np.isfinite(a)])
 k=np.quantile(np.concatenate(vals),levels).astype(np.float32)
 for i in range(1,len(k)):
  if k[i]<=k[i-1]:k[i]=k[i-1]+np.finfo(np.float32).eps
 return k
def main():
 guard();report={'status':'RUNNING','completed':[],'errors':[]};save(R/'logs/map_state.json',report)
 try:
  names=['HSEOA','MSEOA','LSEOA','CSEOA','HSDI','MSDI','LSDI','CSDI']
  paths=[(S/f'spatial/Global_{v}_five_radii.tif',3) for v in names[:3]]+[(S/'spatial/Global_CSEOA_baseline_5km.tif',1)]+[(O/f'03_SDI/Global_{v}_R05km.tif',1) for v in names[4:]]
  with rasterio.open(paths[0][0]) as src:g=grid(src);profile=src.meta.copy()
  reference=verify_reference(g);np.savez_compressed(R/'cache/verified_projection_indices.npz',rows=g['rows'].astype(np.int32),cols=g['cols'].astype(np.int32),valid=g['valid'],extent=g['extent'])
  n_h=load_original('intensity_xuanran.py');n_c=load_original('intensity_xuanran_sum.py');n_s=load_original('deviation_index_picture_C_picture.py');n_cs=load_original('deviation_index_sum_1.py')
  boundary=n_h['load_boundaries']();knots=fit_display_knots(paths[:3]);cknots=fit_display_knots([paths[3]],True)
  save(R/'01_styles/map_display_knots.json',dict(HML=knots.tolist(),CSEOA=cknots.tolist(),scope='display only; original longest-side1200 nearest sample, not research fitting'))
  plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','axes.unicode_minus':False})
  for name,(path,band) in zip(names,paths):
   guard();t=time.perf_counter();report['current']=name;save(R/'logs/map_state.json',report)
   try:
    with rasterio.open(path) as src:
     if src.shape!=(profile['height'],profile['width']) or src.transform!=profile['transform']:raise ValueError('grid mismatch')
     data=sample_native(src,band,g);bounds=(src.bounds.left,src.bounds.right,src.bounds.bottom,src.bounds.top);description=src.descriptions[band-1]
     np.save(R/'cache'/f'{name}_projected_native_values.npy',data)
     if name=='HSEOA':
      gr=dict(g);gr['rows']=src.height-1-reference//src.width;gr['cols']=reference%src.width
      refdata=sample_native(src,band,gr)
      if not np.array_equal(data,refdata,equal_nan=True):raise ValueError('Reference/optimized native values mismatch')
    good=np.isfinite(data)&g['valid'];norm=np.zeros(data.shape,np.float32)
    if name.endswith('SEOA'):
     ns=n_c if name=='CSEOA' else n_h;k=cknots if name=='CSEOA' else knots
     if name=='CSEOA':norm[good]=np.interp(data[good],k,ns['Q_POS'])**.55
     else:
      good&=data>=0;pos=good&(data>0);norm[pos]=.12+.88*np.interp(np.log1p(data[pos]),k,ns['Q_POS'])**.55
     cmap=ns['get_blue_red_cmap']();rgba=(cmap(norm)*255).astype(np.uint8);rgba[...,3]=np.where(good,255,0)
    else:
     ns=n_cs if name=='CSDI' else n_s;cmap=ns['get_custom_cmap'](1e-4,2.0);norm=mc.LogNorm(1e-4,2.0)(np.clip(np.nan_to_num(data,nan=1e-4),1e-4,2));rgba=(cmap(norm)*255).astype(np.uint8);rgba[...,3]=np.where(good,255,0)
    # Verify bytes=True on actual mapped values before selecting that optimization.
    direct=cmap(norm,bytes=True);direct[...,3]=rgba[...,3];byte_equal=bool(np.array_equal(direct,rgba))
    out=R/'02_python_svg'/f'Map_{name}_R05km.svg';base_imshow=GeoAxes.imshow;base_save=Figure.savefig
    def imshow(ax,X,*args,**kw):
     kw.update(origin='lower',extent=g['extent'],transform=ax.projection);kw.pop('regrid_shape',None);artist=base_imshow(ax,X,*args,**kw);artist.set_gid('Map_Body');return artist
    def savefig(fig,*args,**kw):
     kw['dpi']=300
     for ax in fig.axes:
      ax.set_gid('Map_Frame' if isinstance(ax,GeoAxes) else 'Colorbar')
     result=base_save(fig,*args,**kw);base_save(fig,R/'05_previews'/f'Map_{name}_R05km.png',dpi=300)
     renderer=fig.canvas.get_renderer();meta={'axes':[{'position':list(a.get_position().bounds),'type':type(a).__name__} for a in fig.axes]}
     save(R/'00_manifest'/f'{name}_layout.json',meta)
     # Export the same validated axes as an independent transparent body and colorbar.
     for ax in fig.axes:
      tag='body' if isinstance(ax,GeoAxes) else 'colorbar';base_save(fig,R/'02_python_svg'/f'Map_{name}_{tag}.svg',format='svg',dpi=300,transparent=True,bbox_inches=ax.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()))
     return result
    GeoAxes.imshow=imshow;Figure.savefig=savefig
    try:
     if name.endswith('SEOA'):ns['render_global'](norm,good,out,profile,boundary)
     else:ns['render_map'](rgba,bounds,out,boundary,1e-4,2.0,cmap)
    finally:GeoAxes.imshow=base_imshow;Figure.savefig=base_save;plt.close('all')
    meta=dict(source=str(path),band=band,description=description,crs='Robinson',data_crs='PlateCarree',regrid_shape=1200,interpolation='nearest',figure_size=[7.087,3.8],dpi=300,source_grid=[17280,43200],byte_cmap_equal=byte_equal,bytes_optimization_enabled=False,legal_zero_preserved=True,CSEOA_negative_valid=True,seconds=time.perf_counter()-t,peak_rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,projection_equivalence='07_reports/projection_equivalence.json',original_renderer='AST isolated original '+('intensity_xuanran_sum.py' if name=='CSEOA' else 'intensity_xuanran.py' if name.endswith('SEOA') else 'deviation_index_sum_1.py' if name=='CSDI' else 'deviation_index_picture_C_picture.py'),cmap=cmap.name,fonts='Project-private original Windows Arial fonts registered before rendering',reference_native_values_checked=(name=='HSEOA'))
    save(R/'00_manifest'/f'{name}_map_metadata.json',meta);report['completed'].append(name)
   except Exception as e:report['errors'].append(dict(id=name,error=str(e),traceback=traceback.format_exc()))
   save(R/'logs/map_state.json',report)
  report['status']='COMPLETED_WITH_ERRORS' if report['errors'] else 'SUCCESS'
 except Exception as e:report.update(status='FAILED',error=str(e),traceback=traceback.format_exc())
 finally:save(R/'logs/map_state.json',report)
if __name__=='__main__':main()
