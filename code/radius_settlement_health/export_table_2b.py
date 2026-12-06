"""Export settlement-specific, population-weighted changes for Supplementary Table 2b."""
from pathlib import Path
import csv, math, json
from repo_paths import repository_path

B = Path(repository_path('outputs/supplementary_table_2b'))
B.mkdir(parents=True, exist_ok=True)
I = Path(repository_path('data/radius_settlement_health'))
P = Path(repository_path('data/paper'))
SUPPORT = I/'table_ready/global_population_weighted_mean_changes/CSDI_common_support.csv'

def input_table(name):
 stem, metric = name.removesuffix('.csv').rsplit('_',1)
 radius = int(stem.rsplit('_',1)[1].removesuffix('km'))
 root = P if radius == 5 else I/stem
 suffix = f'R{radius:02d}km.csv'
 return root/('02_accessibility/settlement_accessibility_all_levels_' + suffix if metric == 'SEOA' else '03_SDI/SDI_all_levels_' + suffix)

def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (B/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
checks=[];long=[];wide=[];cache={};raw_sdi=[]
common={(x['Scheme'],int(x['Radius_km']),x['Settlement']):x for x in read(SUPPORT)}
def mean(file,metric,z):
 if file not in cache:cache[file]=read(input_table(file))
 rows=cache[file];q=[x for x in rows if x['level']=='global' and x['settlement']==z and x['metric']==metric]
 assert len(q)==1,(file,metric,z,len(q));q=q[0]
 countries=[x for x in rows if x['level']=='country' and x['settlement']==z and x['metric']==metric]
 # The metric has exactly one transformation; avoid pooling transformed variants.
 assert all(x['transformation']==q['transformation'] for x in countries)
 pop=math.fsum(float(x['effective_population']) for x in countries)
 total=math.fsum(float(x['weighted_sum']) for x in countries)
 v=float(q['mean']);den=float(q['effective_population'])
 assert math.isclose(pop,den,rel_tol=1e-12)
 assert math.isclose(total/pop,v,rel_tol=1e-11,abs_tol=1e-12)
 assert math.isclose(float(q['weighted_sum'])/den,v,rel_tol=1e-12,abs_tol=1e-12)
 checks.append({'source':file,'settlement':z,'metric':metric,'country_count':len(countries),'population':den,'mean':v,'country_pooled_check':'PASS'})
 return v,den
for scheme in ['shared','independent']:
 for r in [1,3,5,7,10]:
  row={'Scheme':scheme.title(),'Radius_km':r}
  for label,metric in [('SEOA','CSEOA'),('SDI','CSDI')]:
   for z in ['Urban','Suburban','Rural']:
    baseline,bpop=mean('baseline_5km_'+label+'.csv',metric,z)
    file=f'{scheme}_{r}km_{label}.csv' if r!=5 else 'baseline_5km_'+label+'.csv'
    value,pop=mean(file,metric,z)
    aggregation='global settlement population-weighted; no equal-country averaging'
    if label=='SDI':
     raw_sdi.append({'Scheme':scheme.title(),'Radius_km':r,'Settlement':z,'Mean':value,'Baseline_mean':baseline,'Mean_change_vs5km':value-baseline,'Population':pop,'Baseline_population':bpop})
     q=common[(scheme.title(),r,z)];value=float(q['Population_weighted_mean']);baseline=float(q['Baseline_5km_population_weighted_mean']);pop=bpop=float(q['Effective_population']);aggregation+='; CSDI joint valid support across all radii and schemes'
    assert math.isclose(pop,bpop,rel_tol=1e-12),(file,z,pop,bpop)
    delta=value-baseline
    row[metric+'_'+z+'_Mean_change']=delta
    long.append({'Scheme':scheme.title(),'Radius_km':r,'Metric':metric,'Settlement':z,'Population_weighted_mean':value,'Baseline_5km_population_weighted_mean':baseline,'Mean_change_vs5km':delta,'Effective_population':pop,'Baseline_effective_population':bpop,'Aggregation':aggregation,'Source_file':str((SUPPORT if label=='SDI' else input_table(file)).relative_to(P.parent.parent))})
  wide.append(row)
write('mean_change_full_precision.csv',wide);write('settlement_means_with_denominators.csv',long)
write('csdi_original_support_comparison.csv',raw_sdi)
rounded=[{k:(f'{v:.3f}' if isinstance(v,float) and abs(v)>=.0005 else '0.000' if isinstance(v,float) else v) for k,v in row.items()} for row in wide]
write('mean_change_display.csv',rounded)
print('PASS: country-weighted sums and common population denominators agree.')
