
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from statistical_figures import *
import geopandas as gpd,cartopy.crs as ccrs,cartopy.feature as cf
def main():
 state={'status':'RUNNING'};savej(R/'logs/configuration_state.json',state)
 try:
  d=read(O/'06_country_configuration/national_accessibility_configuration_R05km.csv');assert len(d)==186 and d.country_id.nunique()==186
  palette=json.loads((C/'configuration_palette.json').read_text());p=repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg');world=gpd.read_file(p).to_crs(4326)
  available=set(world.iso3_code);missing=sorted(set(d.country_id)-available);counts=d.HML_combination.value_counts();colors={k:palette.get(k,{'rgb':[.6,.6,.6]})['rgb'] for k in counts.index};newcats=[k for k in counts.index if k not in palette]
  fig=plt.figure(figsize=(7.087,2.4));ax=fig.add_axes([.015,.06,.60,.90],projection=ccrs.Robinson());ax.set_global();ax.set_facecolor('#EEF5FA');ax.add_feature(cf.LAND.with_scale('110m'),facecolor='#D9D9D9',edgecolor='none');ax.set_rasterization_zorder(0)
  # Every geometry uses an exact ISO3 lookup. Non-study areas remain neutral.
  for combo,part in d.groupby('HML_combination'):
   geo=world[world.iso3_code.isin(part.country_id)];ax.add_geometries(geo.geometry,crs=ccrs.PlateCarree(),facecolor=colors[combo],edgecolor='white',linewidth=.12,zorder=1)
  # Mask inland waters after country fills; administrative boundaries may include lakes.
  ax.add_feature(cf.LAKES.with_scale('110m'),facecolor='#EEF5FA',edgecolor='#8F8F8F',linewidth=.22,zorder=2)
  # Natural Earth 110m LAKES excludes the Caspian; extract its explicit hole in LAND.
  from cartopy.io import shapereader
  from shapely.geometry import Point, Polygon
  caspian=[]
  for record in shapereader.Reader(shapereader.natural_earth('110m','physical','land')).records():
   for landpart in (list(record.geometry.geoms) if hasattr(record.geometry,'geoms') else [record.geometry]):
    for ring in landpart.interiors:
     water=Polygon(ring)
     if water.covers(Point(51,42)):caspian.append(water)
  assert len(caspian)==1, 'Caspian water mask must be explicitly present'
  ax.add_geometries(caspian,crs=ccrs.PlateCarree(),facecolor='#EEF5FA',edgecolor='#8F8F8F',linewidth=.22,zorder=2)

  ax.coastlines('110m',color='#8F8F8F',linewidth=.25);ax.spines['geo'].set_color('#777');ax.spines['geo'].set_linewidth(.5)
  bx=fig.add_axes([.70,.14,.27,.78]);y=np.arange(len(counts));bars=bx.barh(y,counts.to_numpy(),color=[colors[k] for k in counts.index],height=.65)
  for k,b in zip(counts.index,bars):b.set_gid('Bars_'+k)
  bx.set_yticks(y,counts.index,fontsize=5.5);bx.invert_yaxis();bx.spines[['top','right']].set_visible(False);bx.set_xlabel('Number of countries',fontsize=6);bx.tick_params(labelsize=5.5);bx.set_xlim(0,max(counts)*1.18)
  for b,v in zip(bars,counts):gid(bx.text(v+.5,b.get_y()+b.get_height()/2,str(v),va='center',fontsize=5.5),'Value_Labels_'+str(v))
  hi=d.highest_intensity_all_ties.value_counts();ix=fig.add_axes([.025,.02,.22,.18]);ix.bar(range(len(hi)),hi.to_numpy()/186*100,color=['#7a93c9' if k=='H' else '#e79259' if k=='M' else '#85c252' if k=='L' else '#999' for k in hi.index]);ix.set_xticks(range(len(hi)),hi.index,fontsize=5);ix.tick_params(labelsize=5,pad=1,length=2);ix.spines[['top','right']].set_visible(False);ix.set_ylabel('Countries (%)',fontsize=5)
  for i,v in enumerate(hi):ix.text(i,v/186*100+1,f'{v/186*100:.1f}',ha='center',fontsize=5)
  ix.set_ylim(0,110);finish(fig,'Fig2e',{'countries':186,'mapped_country_ids':186-len(missing),'missing_boundary_iso3':missing,'category_counts':counts.to_dict(),'new_category_palette_neutral_gray':newcats,'color_source':'original AI bar colors linked by geometry to explicit HML label, not object order','highest_intensity':'explicit final highest_intensity_all_ties field; no arbitrary tie break','map_scope_note':'Display boundary source retained; neutral non-study polygons do not change statistical scope','review_status':'boundary coverage and labels QA pending'})
  d.to_csv(R/'plot_data/Fig2e_all186_country_configuration.csv',index=False);state={'status':'SUCCESS_RENDERED_QA_PENDING','missing_boundary_iso3':missing,'new_category_palette':newcats}
 except Exception as e:state={'status':'FAILED','error':str(e),'traceback':traceback.format_exc()}
 savej(R/'logs/configuration_state.json',state)
if __name__=='__main__':main()
