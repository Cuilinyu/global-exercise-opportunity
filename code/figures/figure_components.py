"""Additional panels from existing 5km indicators; no indicator/model refitting."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from statistical_figures import *
import ast,shutil
def pure(name):
 p=C/'original_stats'/name;tr=ast.parse(p.read_text(encoding='utf-8-sig'));nodes=[n for n in tr.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.FunctionDef))];ns={'__file__':str(p)};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);return ns
def ed1():
 ns=pure('one_circle_gdp_groups_v5_layout_v3.py');d=read(O/'01_reference_data/model_inputs/cphi/prepared_country_data.csv');d=d.dropna(subset=['GDP_per_capita_USD','Composite_Accessibility']).copy();d['Country']=d.Standard_Country;d['Country']=d.Country.replace({'Ireland And Northern Ireland':'Ireland'});d['GDP_Group']=np.select([d.GDP_per_capita_USD>=13845,d.GDP_per_capita_USD>=4466],['High GDP','Medium GDP'],default='Low GDP');d['GroupOrder']=d.GDP_Group.map({g:i for i,g in enumerate(ns['GROUP_ORDER'])});d=d.sort_values(['GroupOrder','Composite_Accessibility']);v=np.log1p(d.Composite_Accessibility-d.Composite_Accessibility.min());d['V_Len']=2.6+(v-v.min())/(v.max()-v.min())*2.8
 ns['OUT_SVG']=str(R/'02_python_svg/ED1_updated_5km_v2.svg');ns['OUT_PNG']=str(R/'05_previews/ED1_updated_5km_v2.png')
 from matplotlib.figure import Figure
 from matplotlib.transforms import ScaledTranslation
 original_save=Figure.savefig
 def adjusted_save(fig,*args,**kwargs):
  if not getattr(fig,'_group_labels_checked',False):
   fig.canvas.draw();renderer=fig.canvas.get_renderer();adjustments=[]
   for ax in fig.axes:
    titles=[t for t in ax.texts if t.get_text() in ('High GDP','Medium GDP','Low GDP')]
    details=[t for t in ax.texts if t.get_text().startswith('N = ')]
    for title in titles:
     tb=title.get_window_extent(renderer)
     for detail in details:
      db=detail.get_window_extent(renderer)
      if not tb.overlaps(db):continue
      direction=-1 if (db.y0+db.y1)<=(tb.y0+tb.y1) else 1
      shift=(tb.y1-db.y0+6*fig.dpi/72) if direction==1 else (db.y1-tb.y0+6*fig.dpi/72)
      detail.set_transform(detail.get_transform()+ScaledTranslation(0,direction*shift/fig.dpi,fig.dpi_scale_trans));adjustments.append({'group':title.get_text(),'shift_points':direction*shift*72/fig.dpi})
   fig._group_labels_checked=True
   savej(R/'07_reports/ED1_layout_adjustments.json',{'adjustments':adjustments,'method':'Measured native text bounds; move summary away from title, preserve all bars and values'})
  return original_save(fig,*args,**kwargs)
 Figure.savefig=adjusted_save
 try:ns['plot_one_circle'](d)
 finally:Figure.savefig=original_save
 d.to_csv(R/'plot_data/ED1_country_GDP_CSEOA.csv',index=False);savej(R/'00_manifest/ED1_plot_metadata.json',{'N':len(d),'groups':d.GDP_Group.value_counts().to_dict(),'CSEOA':'direct final national composite index; old recomputation in load_data never executed','radial_length':'original display log1p shift/minmax only','Ireland_label':'Ireland, not Northern Ireland combined','style_status':'AI palette/layout comparison required'})
def sdi_panel():
 m=json.loads((S/'audit/input_audit.json').read_text());a=np.load(O/'03_SDI/global_CSDI_R05km.npy',mmap_mode='r');pop=np.load(S/'cache/population.npy',mmap_mode='r');zone=np.load(O/'01_reference_data/settlement_index_R05km.npy',mmap_mode='r');stats={}
 for country in m['countries']:
  guard_available=psutil.virtual_memory().available
  if guard_available<128*1024**3:raise RuntimeError('RESOURCE_WAIT: less than128GiB available')
  for start in range(country['offset'],country['offset']+country['n_common'],262144):
   sl=slice(start,min(start+262144,country['offset']+country['n_common']));x=np.asarray(a[sl]);w=np.asarray(pop[sl]);z=np.asarray(zone[sl]);valid=np.isfinite(x)&(w>0)
   for code,sett in [(1,'Rural'),(2,'Suburban'),(3,'Urban')]:
    ok=valid&(z==code);ww=w[ok];xx=x[ok];lx=np.log(np.maximum(xx,1e-4));v=np.array([ww.sum(),np.dot(ww,xx),np.dot(ww,xx*xx),np.dot(ww,lx),np.dot(ww,lx*lx)])
    for reg in [country['continent'],'Global']:stats.setdefault((reg,sett),np.zeros(5));stats[(reg,sett)]+=v
 saved=read(O/'03_SDI/SDI_all_levels_R05km.csv');rows=[]
 for (reg,sett),v in stats.items():
  level='global' if reg=='Global' else 'continent';q=saved[(saved.level==level)&(saved.region==reg)&(saved.settlement==sett)&(saved.metric=='CSDI')]
  if len(q)!=1:raise ValueError('Missing saved SDI group')
  q=q.iloc[0];np.testing.assert_allclose([v[0],v[1]/v[0]],[q.effective_population,q['mean']],rtol=1e-10,atol=1e-8)
  row=dict(Region=reg,Settlement_type=sett,Metric='Composite',Population=v[0],Population_weighted_mean_SDI=q['mean'],Population_weighted_SD_SDI=np.sqrt(max(0,v[2]/v[0]-(v[1]/v[0])**2)),Population_weighted_log_SD=np.sqrt(max(0,v[4]/v[0]-(v[3]/v[0])**2)))
  row.update(dict(zip(['share_lt_0_5','share_0_5_to_1_0','share_1_0_to_1_2','share_gt_1_2'],[100*q[f'bin{i}_share'] for i in range(4)])));rows.append(row)
 d=pd.DataFrame(rows);d.to_csv(R/'plot_data/Fig3e_CSDI_population_statistics.csv',index=False)
 ns=pure('SDI_three_panels.py');ns['OUTPUT_DIR']=str(R/'cache/Fig3e_original_renderer');ns['plot_final'](d)
 for ext,folder in [('svg','02_python_svg'),('png','05_previews')]:
  p=next(Path(ns['OUTPUT_DIR']).glob('*.'+ext));shutil.copy2(p,R/folder/f'Fig3e_updated_5km_v2.{ext}')
 savej(R/'00_manifest/Fig3e_plot_metadata.json',{'source':'current native CSDI, original population and settlement arrays','bin_means_source':'saved current SDI_all_levels_R05km.csv','log_SD':'sqrt(population weighted variance of ln(max(CSDI,1e-4))), matching original deviation_index_sum.py add()','unknown':'excluded where CSDI NoData; not set0 or rural','calculation':'only missing plot dispersion summary; no SDI/CSDI recalculation'})
def insets():
 ns=read(O/'01_reference_data/global_north_south_R05km.csv');d=read(O/'02_accessibility/national_accessibility_wide_R05km.csv');d=d.merge(ns[['country_id','NS']],on='country_id',validate='one_to_one');sdi=read(O/'03_SDI/country_SDI_R05km.csv');palette=['#EB7547','#20A2CB']
 for family in ['SEOA','SDI']:
  for name,col in [('C','CSEOA'),('H','H'),('M','M'),('L','L')]:
   if family=='SEOA':
    x=d[['country_id','NS',col]].copy();v=x[col].to_numpy()
    if name=='C':lo,hi=np.quantile(v,[.01,.99]);v=np.clip((np.clip(v,lo,hi)-lo)/(hi-lo),0,1)
    else:v=np.log1p(v);v=np.clip(v/np.quantile(v,.95),0,1)
    x['plot_value']=v;x.to_csv(R/'plot_data'/f'Inset_{name}SEOA_country_plot_values.csv',index=False)
   else:
    key='CSDI' if name=='C' else name+'SDI';x=sdi[(sdi.settlement=='All')&(sdi.metric==key)][['region','mean']].merge(d[['country_id','NS']],left_on='region',right_on='country_id',validate='one_to_one');v=x['mean'].to_numpy()
   fig,ax=plt.subplots(figsize=(1.12,1.35));fig.subplots_adjust(left=.4,right=.95,bottom=.20,top=.96);bp=ax.boxplot([v[x.NS=='N'],v[x.NS=='S']],widths=.48,whis=(0,100) if family=='SEOA' else 1.5,showfliers=False,patch_artist=True,medianprops=dict(color='#222',lw=1),boxprops=dict(lw=.8),whiskerprops=dict(lw=.8),capprops=dict(lw=.8))
   for b,c in zip(bp['boxes'],palette):b.set_facecolor(c)
   ax.set_xticks([1,2],['N','S']);ax.set_ylabel('Accessibility' if family=='SEOA' else 'SDI',labelpad=1,fontsize=7);ax.tick_params(labelsize=6,pad=1)
   fig.savefig(R/'02_python_svg'/f'Inset_{name}{family}.svg',transparent=True,dpi=300);plt.close(fig)
 savej(R/'00_manifest/inset_metadata.json',{'SEOA':'equal national weight; HML log1p/q95 capped[0,1]; CSEOA final existing composite robust1%-99% rescaling; no composite recalculation; whiskers min/max','SDI':'equal national mean distribution, raw SDI means, whiskers1.5IQR','NS_counts':d.NS.value_counts().to_dict(),'original_definition':'code/legacy_reference/07_figures/plot_north_south_accessibility.py:q95_normalize,robust_01','review_status':'Original display transformations recovered; legacy composite construction not executed'})
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--task',action='append');args=ap.parse_args()
 status={}
 for key,fn in [('ED1',ed1),('Fig3e',sdi_panel),('NS_insets',insets)]:
  if args.task and key not in args.task:continue
  t=time.perf_counter();status[key]={'status':'RUNNING'};savej(R/'logs/component_state.json',status)
  try:fn();status[key]={'status':'SUCCESS_RENDERED_QA_PENDING','seconds':time.perf_counter()-t}
  except Exception as e:status[key]={'status':'FAILED','error':str(e),'traceback':traceback.format_exc()};plt.close('all')
  savej(R/'logs/component_state.json',status)
if __name__=='__main__':main()
