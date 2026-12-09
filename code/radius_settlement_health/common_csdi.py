import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,csv,json
from repo_paths import repository_path
R=Path(repository_path('outputs/SEOA_radius_settlement_health_v1')).parent;O=R/'SEOA_radius_settlement_health_v1';B=R/'SEOA_paper_updated_5km_v2';D=O/'table_ready/global_population_weighted_mean_changes';D.mkdir(exist_ok=True)
pop=np.load(R/'CSEOA_radius_sensitivity_v1/integration_v2/cache/population.npy',mmap_mode='r');zone=np.load(B/'01_reference_data/settlement_index_R05km.npy',mmap_mode='r')
paths={'baseline_5':B/'03_SDI/global_CSDI_R05km.npy'}
for s in ['shared','independent']:
 for r in [1,3,7,10]:paths[f'{s}_{r}']=O/f'{s}_{r}km/03_SDI/global_CSDI_R{r:02d}km.npy'
arrays={k:np.load(p,mmap_mode='r') for k,p in paths.items()};assert all(len(v)==len(pop)==len(zone) for v in arrays.values())
numer={k:np.zeros(3) for k in arrays};den=np.zeros(3);cells=np.zeros(3,dtype='int64');original={k:np.zeros(3) for k in arrays}
for start in range(0,len(pop),262144):
 sl=slice(start,min(start+262144,len(pop)));w=pop[sl];z=zone[sl];vs={k:v[sl] for k,v in arrays.items()};ok=np.isfinite(w)&(w>0)
 for v in vs.values():ok &= np.isfinite(v)&(v>=0)
 for j,code in enumerate([3,2,1]):
  ix=ok&(z==code);den[j]+=w[ix].sum();cells[j]+=ix.sum()
  for k,v in vs.items():numer[k][j]+=np.dot(v[ix],w[ix]);original[k][j]+=w[(z==code)&np.isfinite(v)&(v>=0)].sum()
rows=[]
for s in ['shared','independent']:
 for r in [1,3,5,7,10]:
  key='baseline_5' if r==5 else f'{s}_{r}'
  for j,z in enumerate(['Urban','Suburban','Rural']):
   b=numer['baseline_5'][j]/den[j];v=numer[key][j]/den[j]
   rows.append(dict(Scheme=s.title(),Radius_km=r,Settlement=z,Population_weighted_mean=v,Baseline_5km_population_weighted_mean=b,Mean_change_vs5km=v-b,Effective_population=den[j],Common_valid_cells=int(cells[j]),Original_radius_valid_population=original[key][j],Original_baseline_valid_population=original['baseline_5'][j],Common_population_fraction_of_baseline=den[j]/original['baseline_5'][j]))
with (D/'CSDI_common_support.csv').open('w',newline='') as f:
 out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
(D/'method.json').write_text(json.dumps(dict(mask='joint finite nonnegative CSDI across 5km baseline and both schemes at 1,3,7,10km, with positive original population; fixed settlement labels',sources={k:str(p) for k,p in paths.items()},population=den.tolist(),cells=cells.tolist()),indent=2))
print(json.dumps(rows[:3],indent=2))
