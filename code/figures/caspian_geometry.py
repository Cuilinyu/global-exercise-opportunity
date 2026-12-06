
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import json
import cartopy.crs as ccrs
from cartopy.io import shapereader as sr
from shapely.geometry import Point,Polygon
B=Path(repository_path('inputs/raw/Codex_work'));pt=Point(51,42);found=[]
for kind in ['land','ocean']:
 for rec in sr.Reader(repository_path('inputs/cartopy/shapefiles/natural_earth/physical/ne_110m_')+kind+'.shp').records():
  parts=list(rec.geometry.geoms) if hasattr(rec.geometry,'geoms') else [rec.geometry]
  for poly in parts:
   if kind=='land':
    for ring in poly.interiors:
     g=Polygon(ring)
     if g.covers(pt):found.append((kind+'_interior',g))
   elif poly.covers(pt):found.append((kind,poly))
assert found, 'No explicit Caspian water polygon found'
kind,g=found[0];assert g.area<200, (kind,g.area)
proj=ccrs.Robinson();b=proj.boundary.bounds;pg=proj.project_geometry(g,ccrs.PlateCarree());parts=list(pg.geoms) if hasattr(pg,'geoms') else [pg];rows=[]
for q in parts:rows.append({'name':'Caspian Sea','exterior':[[(x-b[0])/(b[2]-b[0]),(y-b[1])/(b[3]-b[1])] for x,y in q.exterior.coords],'holes':[]})
(B/'caspian_explicit.json').write_text(json.dumps({'source':'Natural Earth 110m '+kind,'geographic_bounds':g.bounds,'test_point_covered':g.covers(pt),'polygons':rows}));print(kind,g.bounds,g.area,flush=True)
