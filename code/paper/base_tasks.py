
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import shutil,itertools,collections
DIRS=['00_manifest','01_reference_data','02_accessibility','03_SDI','04_Gini','05_population_quartiles','06_country_configuration','07_development_associations','08_health_associations','09_radius_sensitivity','10_figure_data','11_paper_tables','12_paper_figures','audit','logs']
def base():
 for n in DIRS:(O/n).mkdir(parents=True,exist_ok=True)
 integrity=json.loads((S/'integrity_summary.json').read_text());assert integrity['complete'] and integrity['sources_unchanged'] and integrity['single_selection_mask_all_15_inputs'];m=info();assert len(m['countries'])==186 and m['n_common']==50760772
 p=par();assert abs(sum(p['weights'])-1)<1e-12 and all(abs(a-b)<1e-5 for a,b in zip(p['weights'],[.337623,.337875,.324502]))
 refs=[]
 for q in ['arrays/baseline_5km.npy','arrays/raw_H.npy','arrays/raw_M.npy','arrays/raw_L.npy','cache/population.npy','cache/longitude.npy','cache/latitude.npy','selection/global_valid_mask_original_index.npy','parameters/fit_5km.json','parameters/quantiles_baseline_5km.json','statistics/countries_baseline_5km.csv','spatial/Global_HSEOA_five_radii.tif','spatial/Global_MSEOA_five_radii.tif','spatial/Global_LSEOA_five_radii.tif','spatial/Global_CSEOA_baseline_5km.tif']:
  z=S/q;assert z.is_file();refs.append(dict(role=q,absolute_path=str(z),bytes=z.stat().st_size,mtime_ns=z.stat().st_mtime_ns,sha256=sha(z) if z.stat().st_size<20*1024**2 else '',reuse_without_copy=True))
 for z in m['sources']:
  pth=Path(z['path']);st=pth.stat();assert (st.st_size,st.st_mtime_ns)==(z['bytes'],z['mtime_ns']),str(pth)
 for path in ['manifests/table_code_inventory.csv','manifests/source_data_manifest.csv','manifests/method_parameter_inventory.json','reports/pipeline_dependency_report.md']:
  src=A/path;assert src.is_file();shutil.copy2(src,O/'00_manifest'/src.name)
 for path in ['report.md','integrity_summary.json','table_data/supplementary_table.csv','statistics/pairwise_stability.csv','statistics/population_coverage.csv']:
  src=S/path;shutil.copy2(src,O/'09_radius_sensitivity'/src.name)
 js(O/'01_reference_data/CSEOA_parameters_R05km.json',par());csvout(O/'00_manifest/base_data_references.csv',refs);js(O/'00_manifest/base_version.json',dict(authoritative_source=str(S),statistical_scope=m['population_scope'],selection_sha256=m['selection_mask_sha256'],CSEOA_parameter_sha256=sha(S/'parameters/fit_5km.json'),source_fingerprint=m['source_fingerprint'],radius_m=5000,raw_radius_row=2,parameters_full_precision=True,no_2sfca=True,source_metadata_unchanged=True))
 return [O/'00_manifest/base_version.json',O/'00_manifest/base_data_references.csv']
def northsouth():
 from model_adapter import country_mapper
 mapper=country_mapper();source=reference('ns_country_groups_used.csv');old=read(source);assert len(old)==186 and old.NS.value_counts().to_dict()=={'S':124,'N':62}
 def key(s):
  s=mapper(s);return norm({'Bosnia Herzegovina':'Bosnia and Herzegovina','Ireland And Northern Ireland':'Ireland','Germany Latest':'Germany','Us':'United States'}.get(s,s))
 lookup={key(r.Country):r._asdict() for r in old.itertuples(index=False)};assert len(lookup)==186;rows=[];missing=[]
 for z in info()['countries']:
  k=key(z['country']);matched=lookup.get(k)
  if not matched:missing.append((z['country_id'],z['country'],k));continue
  rows.append(dict(country_id=z['country_id'],country=z['country'],continent=z['continent'],NS=matched['NS'],original_group_country=matched['Country'],GDP_threshold_USD=13845,GDP_year=2022,source=str(source)))
 if missing:js(O/'audit/north_south_unmatched.json',missing);raise Blocked('North/South exact aliases unresolved; see audit/north_south_unmatched.json')
 assert len(rows)==186 and collections.Counter(q['NS'] for q in rows)=={'N':62,'S':124};csvout(O/'01_reference_data/global_north_south_R05km.csv',rows);return [O/'01_reference_data/global_north_south_R05km.csv']
def accessibility():
 raw=selected_raw();cseo=load(S/'arrays/baseline_5km.npy');pop=load(S/'cache/population.npy');p=par();metrics=list('HML')*3+['CSEOA'];scales=['raw']*3+['log1p_winsorized']*3+['global_population_z']*3+['composite_index'];units=['m2/person']*3+['log1p(m2/person)']*3+['z_score']*3+['composite_index']
 def vals(sl):
  x=np.column_stack([a[2,sl] for a in raw]);l=np.clip(np.log1p(x),p['clip_lower'],p['clip_upper']);z=(l-p['weighted_mean'])/p['weighted_std'];return [x[:,j] for j in range(3)]+[l[:,j] for j in range(3)]+[z[:,j] for j in range(3)]+[cseo[sl]]
 df=aggregate_records(vals,pop,metrics=metrics,scales=scales,units=units);csvout(O/'02_accessibility/accessibility_all_levels_R05km.csv',df);rows=[];long=[]
 for c in info()['countries']:
  d=df[(df.level=='country')&(df.region==c['country_id'])];row=dict(country_id=c['country_id'],country=c['country'],continent=c['continent'],population=c['common_population'],n_cells=c['n_common'])
  for k in 'HML':row[k]=float(d[(d.metric==k)&(d.transformation=='raw')]['mean'].iloc[0])
  row['CSEOA']=float(d[d.metric=='CSEOA']['mean'].iloc[0]);rows.append(row)
  for k in 'HMLC':long.append(dict(Country=c['country'],continent=c['continent'],facility_type=long_name(k),national_weighted_access=row[k if k!='C' else 'CSEOA'],total_population=c['common_population'],country_id=c['country_id']))
 csvout(O/'02_accessibility/national_accessibility_wide_R05km.csv',rows);csvout(O/'02_accessibility/model_exposure_long_R05km.csv',long)
 for lev in ['country','continent','global','north_south']:csvout(O/f'02_accessibility/{lev}_accessibility_R05km.csv',df[df.level==lev])
 old=read(I/'summary/global_national_seoa_gini.csv');comparison=[]
 for z in rows:
  for k in 'HML':
   prior=old[(old.country_id==z['country_id'])&(old.radius_m==5000)&(old.intensity==k)].iloc[0];comparison.append(dict(country_id=z['country_id'],intensity=k,saved_full_country_mean=prior.mean_seoa,new_global_selection_mean=z[k],difference=z[k]-prior.mean_seoa,reason='Only the previously resolved duplicate buffers differ; no saved SEOA values changed'))
 csvout(O/'audit/mean_scope_comparison_R05km.csv',comparison);return [O/'02_accessibility/national_accessibility_wide_R05km.csv',O/'02_accessibility/accessibility_all_levels_R05km.csv',O/'02_accessibility/model_exposure_long_R05km.csv']
def gini():
 df=read(S/'statistics/countries_baseline_5km.csv');assert len(df)==186;p=par();np.testing.assert_allclose(df.composite_gini,df[['H_gini','M_gini','L_gini']].to_numpy()@p['weights'],rtol=1e-12,atol=1e-12);groups=ns();df['NS']=df.country_id.map(groups);csvout(O/'04_Gini/national_composite_gini_R05km.csv',df);rows=[]
 for lev,field in [('continent','continent'),('north_south','NS'),('global',None)]:
  it=[('Global',df)] if field is None else list(df.groupby(field))
  for name,z in it:
   for k in ['H_gini','M_gini','L_gini','composite_gini']:rows.append(dict(level=lev,region=name,metric=k,value=z[k].mean(),n_countries=len(z),denominator='equal country count',scope='saved city interiors, multiplicity retained',radius_m=5000))
 csvout(O/'04_Gini/gini_group_summary_R05km.csv',rows);return [O/'04_Gini/national_composite_gini_R05km.csv',O/'04_Gini/gini_group_summary_R05km.csv']
def quartiles(zones=None):
 x=load(S/'arrays/baseline_5km.npy');pop=load(S/'cache/population.npy');q=json.loads((S/'parameters/quantiles_baseline_5km.json').read_text());threshold=q['table1_population_histogram3000'];name='settlement' if zones is not None else 'all_levels';df=aggregate_records(lambda sl:[x[sl]],pop,zones,metrics=['CSEOA'],scales=['composite_index'],units=['composite_index'],intervals=threshold);csvout(O/f'05_population_quartiles/{name}_population_quantile_groups_R05km.csv',df);js(O/'05_population_quartiles/global_CSEOA_thresholds_R05km.json',dict(source=str(S/'parameters/quantiles_baseline_5km.json'),histogram_bins=3000,population_weighted=True,percentiles=[10,25,50,75,90],thresholds=threshold,classification='np.digitize right=False'))
 return [O/f'05_population_quartiles/{name}_population_quantile_groups_R05km.csv']
def configuration():
 from scipy.stats import rankdata
 d=national();rows=[];params={};classes={}
 for k in 'HML':
  v=d[k].to_numpy();assert np.all(v>0),'Original ln classification undefined for zero national means';l=np.log(v);normv=(l-l.min())/(l.max()-l.min());classes[k]=np.where(normv<.25,'L',np.where(normv<.75,'M','H'));d[k+'_class']=classes[k];d[k+'_rank']=rankdata(-v,method='average');params[k]=dict(log_min=float(l.min()),log_max=float(l.max()),normalized_thresholds=[.25,.75],raw_thresholds=np.exp(l.min()+np.array([.25,.75])*(l.max()-l.min())).tolist())
 d['CSEOA_rank']=rankdata(-d.CSEOA.to_numpy(),method='average');d['HML_combination']=['-'.join(v) for v in zip(classes['H'],classes['M'],classes['L'])];raw=d[['H','M','L']].to_numpy();mx=raw.max(axis=1);d['highest_intensity_all_ties']=['|'.join(np.array(list('HML'))[row==v]) for row,v in zip(raw,mx)];d['highest_intensity_tie_count']=(raw==mx[:,None]).sum(axis=1)
 csvout(O/'06_country_configuration/national_accessibility_configuration_R05km.csv',d);count=d.HML_combination.value_counts();csvout(O/'06_country_configuration/all_27_combinations_R05km.csv',[dict(HML_combination='-'.join(c),n_countries=int(count.get('-'.join(c),0))) for c in itertools.product('LMH',repeat=3)]);js(O/'06_country_configuration/classification_parameters_R05km.json',params)
 chosen=['Ethiopia','Kenya','Rwanda','Tanzania','Mozambique','Ghana','China','India','Japan','South_Korea','Yemen','France','Belgium','Norway','Italy','Croatia','Montenegro','United_Kingdom','Canada','Us','Brazil','Australia','Niue','Fiji'];rep=d[d.country.isin(chosen)].copy();assert len(rep)==24;rep['selection']='Original manual 24-country list retained as candidates; no automatic replacement';csvout(O/'06_country_configuration/representative_country_candidates_R05km.csv',rep);js(O/'06_country_configuration/representative_coverage_review.json',dict(manual_selection=True,n_selected=24,observed_types=d.HML_combination.nunique(),uncovered_new_types=sorted(set(d.HML_combination)-set(rep.HML_combination)),author_review_required_for_final_presentation=True));return [O/'06_country_configuration/national_accessibility_configuration_R05km.csv',O/'06_country_configuration/all_27_combinations_R05km.csv']
