#!/usr/bin/env python3
"""Table assembly only: never imports or fits a research model."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import argparse,json,csv,hashlib,time,traceback,shutil,copy,math,re
import pandas as pd
HERE=Path(__file__).resolve().parent
DEFAULT=Path(repository_path('outputs/SEOA_paper_updated_5km_v2'))
TABLES=['Table_1','Table_2','Extended_Data_Table_2','Supplementary_Table_2','Supplementary_Table_3','Supplementary_Table_4']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8');tmp.replace(p)
def clean(v):
 if hasattr(v,'item'):v=v.item()
 return None if isinstance(v,float) and not math.isfinite(v) else v
def csvwrite(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(p)
def col(c):
 s='';c+=1
 while c:c,r=divmod(c-1,26);s=chr(65+r)+s
 return s
class Build:
 def __init__(self,source,version,previous=None):
  self.source=Path(source).resolve();self.version=version;self.out=self.source/'11_paper_tables'/version;self.previous=Path(previous) if previous else None
  self.out.mkdir(parents=True,exist_ok=True);self.layouts=json.loads((HERE/'layouts.json').read_text(encoding='utf-8'));self.manifest=json.loads((self.out/'source_manifest.json').read_text()) if (self.out/'source_manifest.json').exists() else {};self.states=json.loads((self.out/'task_status.json').read_text()) if (self.out/'task_status.json').exists() else {};self.cache={};self.current_dependencies=set()
 def input(self,name):
  self.current_dependencies.add(name)
  p=self.source/name
  if not p.is_file():raise FileNotFoundError(str(p))
  h=sha(p);dest=self.out/'inputs'/name
  if dest.exists():
   if sha(dest)!=h:raise RuntimeError('Immutable input version changed; choose a NEW --version: '+name)
  else:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
  self.manifest[name]=dict(source=str(p),snapshot=str(dest),sha256=h,bytes=p.stat().st_size)
  return dest
 def df(self,name):
  self.current_dependencies.add(name)
  if name not in self.cache:self.cache[name]=pd.read_csv(self.input(name))
  return self.cache[name]
 def one(self,name,**filters):
  d=self.df(name);mask=pd.Series(True,index=d.index)
  for k,v in filters.items():mask &= d[k]==v
  hit=d[mask]
  if len(hit)!=1:raise RuntimeError(f'Expected one source record: {name} {filters}, got {len(hit)}')
  return hit.iloc[0],dict(source_file=name,selection=filters,source_rows_1based=[int(hit.index[0])+2])
 def init(self,key):
  self.key=key;self.layout=copy.deepcopy(self.layouts[key]);self.matrix=self.layout['matrix'];self.cells=[];self.formats={}
 def put(self,r,c,value,provenance,field,formula='identity',fmt=None):
  value=clean(value);old=self.matrix[r][c];self.matrix[r][c]=value;addr=col(c)+str(r+1)
  self.cells.append(dict(table=self.key,cell=addr,row_1based=r+1,col_1based=c+1,new_value=value,old_paper_display=old,source=provenance,source_field=field,assembly_rule=formula,source_version=self.version))
  if fmt:self.formats[addr]=fmt
 def metric(self,r,c,file,filters,field='mean',factor=1,fmt='0.000'):
  d,source=self.one(file,**filters)
  if 'effective_population' in d and not d.effective_population>0:raise RuntimeError('No valid denominator: '+str(filters))
  value=float(d[field])*factor
  if not math.isfinite(value):raise RuntimeError('Nonfinite required statistic: '+str(filters))
  self.put(r,c,value,source,field,'identity' if factor==1 else f'{factor} * {field}',fmt)
 def table1(self):
  self.init('Table_1');acc='02_accessibility/settlement_accessibility_all_levels_R05km.csv';q='05_population_quartiles/all_levels_population_quantile_groups_R05km.csv';sdi='03_SDI/SDI_all_levels_R05km.csv';gini='04_Gini/gini_group_summary_R05km.csv'
  self.input('05_population_quartiles/global_CSEOA_thresholds_R05km.json');self.input('03_SDI/SDI_population_interval_definition.json');self.input('01_reference_data/CSEOA_parameters_R05km.json');self.input('03_SDI/CSDI_parameters_R05km.json');self.input('03_SDI/country_settlement_SDI_references_R05km.csv')
  for r,region in enumerate(['Africa','Asia','Europe','North America','South America','Oceania','Global'],2):
   level='global' if region=='Global' else 'continent';base=dict(level=level,region=region,settlement='All')
   self.metric(r,1,acc,dict(**base,metric='CSEOA',transformation='composite_index'))
   d,src=self.one(q,**base)
   self.put(r,2,100*sum(float(d[f'bin{i}_share']) for i in [0,1,2]),src,'bin0_share+bin1_share+bin2_share','100 * sum(global bins below P50)','0.00')
   self.put(r,3,100*sum(float(d[f'bin{i}_share']) for i in [4,5]),src,'bin4_share+bin5_share','100 * sum(global bins >= P75)','0.00')
   for c,zone in [(4,'Urban'),(5,'Suburban'),(6,'Rural')]:self.metric(r,c,acc,dict(level=level,region=region,settlement=zone,metric='CSEOA',transformation='composite_index'))
   self.metric(r,7,gini,dict(level=level,region=region,metric='composite_gini'),field='value',fmt='0.0000')
   for c,field in [(8,'bin0_share'),(9,'bin3_share')]:self.metric(r,c,sdi,dict(**base,metric='CSDI'),field,100,'0.00')
  self.layout['note']+=' Global population quantile thresholds use the original 3,000-bin population-weighted histogram; ties at a threshold are assigned by np.digitize(right=False).'
 def table2(self):
  self.init('Table_2');f='02_accessibility/settlement_accessibility_all_levels_R05km.csv';self.input('01_reference_data/global_north_south_R05km.csv');self.input('01_reference_data/CSEOA_parameters_R05km.json')
  for r,metric in enumerate(['CSEOA','H','M','L'],2):
   transform='composite_index' if metric=='CSEOA' else 'log1p_winsorized'
   for c,ns,z in [(1,'N','All'),(2,'S','All'),(3,'N','Urban'),(4,'N','Suburban'),(5,'N','Rural'),(6,'S','Urban'),(7,'S','Suburban'),(8,'S','Rural')]:self.metric(r,c,f,dict(level='north_south',region=ns,settlement=z,metric=metric,transformation=transform))
  self.layout['note']=self.layout['note'].replace('with Turkey included using the supplied valid-population subset','with Turkey included once using the updated native population selection')
 def extended2(self):
  self.init('Extended_Data_Table_2');f='06_country_configuration/representative_country_candidates_R05km.csv';d=self.df(f);self.input('06_country_configuration/classification_parameters_R05km.json');counts=self.df('06_country_configuration/all_27_combinations_R05km.csv');review=json.loads(self.input('06_country_configuration/representative_coverage_review.json').read_text())
  assert len(d)==24 and not d.country_id.duplicated().any() and counts.n_countries.sum()==186
  aliases={'United States':'Us','United Kingdom':'United_Kingdom','South Korea':'South_Korea'}
  for r in range(1,9):
   for c in [0,2,4]:
    name=self.matrix[r][c];country=aliases.get(name,name);hit=d[d.country==country]
    if len(hit)!=1:raise RuntimeError('Representative lookup '+str(name))
    row=hit.iloc[0];self.put(r,c+1,row.HML_combination,dict(source_file=f,selection=dict(country_id=row.country_id),source_rows_1based=[int(hit.index[0])+2]),'HML_combination')
  if review['uncovered_new_types']:self.layout['note']+=' The retained manual list does not cover these updated types: '+','.join(review['uncovered_new_types'])+'. Author selection review is required.'
 def supplementary2(self):
  self.init('Supplementary_Table_2')
  for c,i in enumerate(range(4),1):
   f=f'07_development_associations/development/model_{i}_R05km/updated_R05km_significant_trend_intervals.csv';d=self.df(f)
   for r,exposure in [(2,'Log_GDP'),(3,'Urbanization_Rate'),(4,'Log_Vehicle')]:self.intervals(r,c,d[d.Exposure==exposure],f,dict(Exposure=exposure),0 if r==2 else 2)
   for r,kind in [(6,'cphi'),(7,'inactivity'),(8,'life'),(9,'obesity')]:
    f=f'08_health_associations/{kind}/model_{i}_R05km/updated_R05km_significant_trend_intervals.csv';d=self.df(f);self.intervals(r,c,d,f,{},2)
 def intervals(self,r,c,d,f,selection,decimals):
  d=d.sort_values('Start_X_Display');text='\n'.join(f'{a.Start_X_Display:,.{decimals}f} to {a.End_X_Display:,.{decimals}f} '+('↑' if a.Trend=='increasing' else '↓') for a in d.itertuples(index=False)) or 'None'
  if len(d) and not (d.N_Grid_Points>=6).all():raise RuntimeError('Trend interval shorter than original minimum')
  self.put(r,c,text,dict(source_file=f,selection=selection,source_rows_1based=[int(i)+2 for i in d.index]),'Start_X_Display,End_X_Display,Trend','format existing significant intervals; no new derivative test')
 def supplementary3(self):
  self.init('Supplementary_Table_3');f='08_health_associations/health_GAM_statistics_R05km.csv';ex=['Composite_Accessibility','High_Intensity_Sports_accessibility','Medium_Intensity_Sports_accessibility','Low_Intensity_Sports_accessibility']
  for j,outcome in enumerate(['Physical_Inactivity_Continent_FE','Obesity_Rate','Life_Expectancy','CPHI']):
   for i,e in enumerate(ex):
    r=j*4+i+1
    for c,field,fmt in [(2,'N','0'),(3,'R2','0.00'),(4,'CV_R2','0.00'),(5,'EDF_Exposure','0.000'),(6,'P_Exposure','0.00E+00')]:
     if field=='P_Exposure':fmt='0.00E+00' if self.one(f,Outcome=outcome,Exposure=e)[0][field]<.001 else '0.000'
     self.metric(r,c,f,dict(Outcome=outcome,Exposure=e),field,fmt=fmt)
 def supplementary4(self):
  self.init('Supplementary_Table_4');f='07_development_associations/development_GAM_statistics_R05km.csv'
  for j,outcome in enumerate(['Composite','High_Intensity','Medium_Intensity','Low_Intensity']):
   for i,(e,label) in enumerate([('Log_GDP','GDP per capita'),('Urbanization_Rate','Urbanization rate'),('Log_Vehicle','Vehicle ownership')]):
    r=j*3+i+1;d,src=self.one(f,Outcome=outcome,Exposure=e)
    self.put(r,0,['CSEOA','HSEOA','MSEOA','LSEOA'][j],src,'Outcome');self.put(r,1,label,src,'Exposure')
    for c,field,fmt in [(2,'N','0'),(3,'R2','0.00'),(4,'CV_R2','0.00'),(5,'EDF_Exposure','0.000'),(6,'P_Exposure','0.00E+00')]:
     if field=='P_Exposure':fmt='0.00E+00' if d[field]<.001 else '0.000'
     self.metric(r,c,f,dict(Outcome=outcome,Exposure=e),field,fmt=fmt)
 def emit(self):
  key=self.key;dest=self.out/key;dest.mkdir(parents=True,exist_ok=True)
  missing=json.loads(self.input('audit/settlement_missing_population_summary.json').read_text());coverage=1-missing['missing_fraction'];n_missing=int(self.df('01_reference_data/settlement_coverage_R05km.csv').missing_cells.sum());note=f'Provisional data version: {self.version}. Settlement coverage: {coverage:.6%}; {n_missing:,} unclassified native population cells, {missing["population_missing"]:,.6f} people ({missing["missing_fraction"]:.6%}). Overall accessibility includes the selected native population; settlement-specific statistics and SDI/CSDI use their recorded valid populations. Unknown is not rural and is not zero accessibility. Diagnosis is independent and does not block this table.'
  # Preserve merged-cell anchors and avoid writing duplicate values into merged children.
  for a,b,c,d in self.layout['merges']:
   for r in range(a,c+1):
    for col0 in range(b,d+1):
     if (r,col0)!=(a,b):self.matrix[r][col0]=None
  payload=dict(key=key,title=self.layout['title'],matrix=self.matrix,merges=self.layout['merges'],header_rows=self.layout['header_rows'],number_formats=self.formats,note=self.layout['note'],version_note=note,version=self.version)
  dump(dest/'table_payload.json',payload);csvwrite(dest/'cell_provenance.csv',[{**{k:v for k,v in a.items() if k!='source'},'source':json.dumps(a['source'],ensure_ascii=False)} for a in self.cells]);dump(dest/'cell_provenance.json',self.cells)
  with (dest/'table_data.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(self.matrix)
  comparisons=[]
  for a in self.cells:
   old=a['old_paper_display'];new=a['new_value'];oldnum=None
   try:oldnum=float(str(old).replace('−','-').replace(',','').replace('×10','e'))
   except (ValueError,TypeError):pass
   comparisons.append(dict(table=key,cell=a['cell'],old_paper_display=old,new_unrounded_value=new,absolute_difference_from_old_display=new-oldnum if isinstance(new,(int,float)) and oldnum is not None else None,comparison_basis='old published rounded display vs updated full precision; new table has no old baseline' if key=='Supplementary_Table_4' else 'old published rounded display vs updated full precision',changed=str(old)!=str(new)))
  csvwrite(dest/'old_new_comparison.csv',comparisons)
  if self.previous:
   f=self.previous/key/'table_payload.json'
   if f.exists():
    old=json.loads(f.read_text())['matrix'];csvwrite(dest/'previous_version_comparison.csv',[dict(table=key,cell=col(c)+str(r+1),old=old[r][c],new=v,changed=old[r][c]!=v) for r,row in enumerate(self.matrix) for c,v in enumerate(row)])
  # On server artifact-tool is optional. Frozen artifact-generated XLSX templates permit exact value-only XML updates.
  template=HERE/'xlsx_templates'/(key+'.xlsx')
  if template.exists():
   from xml_renderer import render
   render(template,dest/(key+'.xlsx'),payload)
  dump(dest/'receipt.json',dict(status='SUCCESS',version=self.version,source_files=sorted({a['source']['source_file'] for a in self.cells}),cells=len(self.cells),payload_sha256=sha(dest/'table_payload.json')))
  return payload
 def one_table(self,key):
  self.current_dependencies=set();start=time.time()
  try:
   import psutil
   if psutil.virtual_memory().available<128*2**30:raise RuntimeError('System available memory below 128 GiB reserve; table task waits for explicit resume')
   funcs=dict(Table_1=self.table1,Table_2=self.table2,Extended_Data_Table_2=self.extended2,Supplementary_Table_2=self.supplementary2,Supplementary_Table_3=self.supplementary3,Supplementary_Table_4=self.supplementary4);funcs[key]();self.emit();self.states[key]=dict(status='SUCCESS',seconds=time.time()-start,dependencies=sorted(self.current_dependencies))
  except Exception:self.states[key]=dict(status='FAILED',reason=traceback.format_exc(),seconds=time.time()-start)
  dump(self.out/'task_status.json',self.states);dump(self.out/'source_manifest.json',self.manifest);print(key,self.states[key]['status'],flush=True)
  if self.states[key]['status']=='FAILED':print(self.states[key]['reason'],flush=True)
 def finish(self):
  dump(self.out/'table_dependencies.json',{k:v.get('dependencies',[]) for k,v in self.states.items()})
  dump(self.out/'update_dependency_graph.json',dict(urban_label_change=['settlement_population','settlement_accessibility','settlement_quartiles','affected_country_SDI_references','affected_country_SDI','global_SDI_PCA','global_CSDI','SDI_statistics','SDI_maps','Table_1','Table_2'],unaffected=['2SFCA','raw_HML','CSEOA','national_Gini','national_configuration','health_GAM','development_GAM','Extended_Data_Table_2','Supplementary_Table_2','Supplementary_Table_3','Supplementary_Table_4'],rule='Do not rerun unaffected models. Generate corrected research metrics under a NEW source-root version, then refresh tables by source hashes. Tables have no dependency on diagnosis completion.'))
  dump(self.out/'run_summary.json',dict(status='COMPLETE' if all(v['status']=='SUCCESS' for v in self.states.values()) else 'FINISHED_WITH_ISSUES',tasks=self.states,source_root=str(self.source),version=self.version,diagnosis_is_dependency=False,research_models_refitted=False,formal_word_modified=False))
  (self.out/'report.md').write_text('# 阶段性论文表格生成\n\n'+json.dumps(self.states,ensure_ascii=False,indent=2)+'\n\n当前版本保留99.860452%城乡分类覆盖口径。Unknown未填充，未重跑2SFCA/CSEOA/SDI/GAM。诊断状态不属于表格依赖。每张表具有独立入口、精确单元格来源及旧稿显示值对照；六表失败独立隔离。\n\n新版Supplementary Table 4为发展背景GAM统计，4个模型各含3项发展变量，不将12个平滑项误称为12个独立模型。R²与CV-R²分列。表格源数据CSV及JSON由服务器构建；XLSX按冻结模板更新，保留样式和合并结构。\n',encoding='utf-8')
 def reuse_table(self,key):
  start=time.time();self.current_dependencies=set()
  try:
   prior=self.previous/key;payload=json.loads((prior/'table_payload.json').read_text());self.key=key;self.layout=payload;self.matrix=payload['matrix'];self.cells=json.loads((prior/'cell_provenance.json').read_text());self.formats=payload['number_formats']
   for name in json.loads((self.previous/'table_dependencies.json').read_text())[key]:self.input(name)
   self.emit();self.states[key]=dict(status='SUCCESS',numeric_reused_from=str(prior),seconds=time.time()-start,dependencies=sorted(self.current_dependencies))
  except Exception:self.states[key]=dict(status='FAILED',reason=traceback.format_exc())
  dump(self.out/'task_status.json',self.states);dump(self.out/'source_manifest.json',self.manifest)
def main():
 a=argparse.ArgumentParser();a.add_argument('--source-root',default=str(DEFAULT));a.add_argument('--version',default='stage_20261125_v1');a.add_argument('--table',choices=TABLES);a.add_argument('--previous');a.add_argument('--plan',action='store_true');a.add_argument('--refresh',action='store_true');args=a.parse_args();b=Build(args.source_root,args.version,args.previous);affected=TABLES
 if args.plan or args.refresh:
  if not args.previous:a.error('--previous required for --plan/--refresh')
  prev=Path(args.previous);assert prev.resolve()!=b.out.resolve(),'Choose a NEW table version for refresh';deps=json.loads((prev/'table_dependencies.json').read_text());old=json.loads((prev/'source_manifest.json').read_text());changed=[f for f,rec in old.items() if not (b.source/f).exists() or sha(b.source/f)!=rec['sha256']];affected=[k for k,v in deps.items() if set(v)&set(changed)];metadata={'audit/settlement_missing_population_summary.json','01_reference_data/settlement_coverage_R05km.csv'};numeric=[k for k,v in deps.items() if (set(v)-metadata)&set(changed)];dump(b.out/'refresh_plan.json',dict(changed_inputs=changed,affected_tables=affected,numerically_affected_tables=numeric,metadata_only_tables=[k for k in affected if k not in numeric],unchanged_tables=[k for k in deps if k not in affected],research_recompute=False))
  if args.plan:return
 for key in ([args.table] if args.table else TABLES):
  if args.refresh and key not in numeric:b.reuse_table(key)
  else:b.one_table(key)
 b.finish()
 checked=[args.table] if args.table else b.states
 if any(b.states[k]['status']=='FAILED' for k in checked):raise SystemExit(1)
if __name__=='__main__':main()
