"""Pure rendering from saved final model coordinates; never fits a model."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import os,json,time,hashlib,traceback,resource
os.environ['MPLBACKEND']='Agg'
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib import font_manager
import psutil
O=Path(repository_path('outputs/SEOA_paper_updated_5km_v2'));S=O.parent/'CSEOA_radius_sensitivity_v1/integration_v2';R=O/'12_paper_figures';C=Path(__file__).parent
ST=json.loads((C/'figure_style_inventory.json').read_text())
for font in (C/'fonts').glob('*.ttf'):font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','font.size':7,'axes.labelsize':8,'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.unicode_minus':False,'svg.hashsalt':'updated_5km_v2'})
STATE={};LAYOUT={};SOURCES=[]
def read(p):
 p=Path(p);a=pd.read_csv(p);SOURCES.append(dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(a)));return a
def savej(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,default=str));q.replace(p)
def gid(a,name):a.set_gid(name);return a
def axis_style(ax):
 ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(True,color='#d3d3d3',ls='--',lw=.4,alpha=.65)
 for a in ax.get_xticklabels()+ax.get_yticklabels():a.set_fontsize(7)
def finish(fig,fid,meta):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();texts=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and not t.get_text().startswith('$')];collisions=[]
 for i,a in enumerate(texts):
  ab=a.get_window_extent(renderer)
  if ab.width<1 or ab.height<1:continue
  for b in texts[i+1:]:
   bb=b.get_window_extent(renderer)
   if bb.width<1 or bb.height<1:continue
   inter=ab.intersection(ab,bb)
   if inter and inter.width*inter.height>min(ab.width*ab.height,bb.width*bb.height)*.15:collisions.append([a.get_text(),b.get_text()])
 LAYOUT[fid]=dict(texts_checked=len(texts),overlap_candidates=collisions,review_status='NEEDS_VISUAL_REVIEW' if collisions else 'NO_TEXT_COLLISION_DETECTED',note='Includes axis labels/ticks/annotations; intentional grid/data intersections not counted as automatic failures.')
 fig.savefig(R/'02_python_svg'/f'{fid}_updated_5km_v2.svg',dpi=300);fig.savefig(R/'05_previews'/f'{fid}_updated_5km_v2.png',dpi=180)
 savej(R/'00_manifest'/f'{fid}_plot_metadata.json',meta);savej(R/'07_reports/layout_validation_report.json',LAYOUT);plt.close(fig)
def model_data(kind,n):
 root=O/(('07_development_associations/development') if kind=='development' else f'08_health_associations/{kind}')/f'model_{n}_R05km'
 d=read(root/'updated_R05km_country_model_data.csv');cu=read(root/'updated_R05km_curve_grid_and_derivatives.csv');sm=read(root/'updated_R05km_model_summary.csv');par=json.loads((root/'fitted_GAM_parameters.json').read_text())
 # Health IDs/population use the already linked CPHI input, no fuzzy rematching.
 link=read(O/'01_reference_data/model_inputs/cphi/prepared_country_data.csv')
 national=read(O/'02_accessibility/national_accessibility_wide_R05km.csv')
 exact_ids=national.set_index('country')['country_id']
 link['ISO3']=link.ISO3.fillna(link.Standard_Country.map(exact_ids))
 link=link[['Standard_Country','ISO3','Total_Population']].drop_duplicates('Standard_Country')
 if 'ISO3' not in d:d=d.merge(link[['Standard_Country','ISO3']],on='Standard_Country',how='left',validate='many_to_one')
 if 'Total_Population' not in d:d=d.merge(link[['Standard_Country','Total_Population']],on='Standard_Country',how='left',validate='many_to_one')
 return d,cu,sm,par
def scatter_panel(fig,rect,kind,n,style,label,xlabel,panel_index):
 d,cu,sm,par=model_data(kind,n);development=kind=='development'
 if development:
  d=d.drop_duplicates('Standard_Country');cu=cu[cu.Exposure=='Log_GDP'];sm=sm[sm.Exposure=='Log_GDP'];size=d.Motor_Vehicles_Per_1000.to_numpy();cv=d.Urbanization_Rate.to_numpy();c_label='Urban population share (%)';country_id=d.Standard_Country.to_numpy()
 else:
  if d.ISO3.isna().any() or d.Total_Population.isna().any():raise ValueError('Existing audited model ID/population links incomplete; no guessed country match allowed')
  if kind=='inactivity':
   features=[t.get('feature') for t in par.get('terms',[]) if t.get('term_type')=='linear_term']
   design=read(O/f'08_health_associations/inactivity/model_{n}_R05km/complete_design_matrix_R05km.csv')
   if features!=[2,3,4,5,6] or not np.isin(design[['X_'+str(i) for i in features]].to_numpy(),[0,1]).all():raise ValueError('Saved continent fixed-effect dummy design not confirmed')
  size=d.Total_Population.to_numpy();cv=d.Development_PC1.to_numpy();c_label='Development-PC1';country_id=d.ISO3.to_numpy()
 x=d.Exposure_Model_Scale.to_numpy();y=d.Outcome_Model_Scale.to_numpy();cx=cu.X_Model_Scale.to_numpy();cy=cu.Curve_Model_Scale.to_numpy();lo=cu.Curve_Bootstrap_Lower95.to_numpy();hi=cu.Curve_Bootstrap_Upper95.to_numpy()
 if kind=='obesity':lo=np.log(lo);hi=np.log(hi)
 left,bottom,width,height=rect
 ax=fig.add_axes([left,bottom,width*.8,height]);axh=fig.add_axes([left+width*.84,bottom,width*.14,height],sharey=ax);axis_style(ax);axis_style(axh);axh.grid(False);axh.tick_params(axis='y',labelleft=False)
 cmap=mc.ListedColormap(np.array(style['colorbar_rgb_lut'])/255);norm=mc.Normalize(np.nanmin(cv),np.nanmax(cv))
 ref=np.log1p(size);p5,p95=np.nanpercentile(ref,[5,95]);sizes=8+32*(np.clip(ref,p5,p95)-p5)/(p95-p5)
 for idx,(ident,xx,yy,col,ss,group) in enumerate(zip(country_id,x,y,cv,sizes,d.GDP_Group)):
  marker={'High_GDP':'s','Medium_GDP':'o','Low_GDP':'^'}.get(group)
  if not marker:raise ValueError('Unknown GDP group '+str(group))
  gid(ax.scatter([xx],[yy],s=ss,marker=marker,color=[cmap(norm(col))],edgecolors='white',linewidths=.3,alpha=.78,zorder=3),'Scatter_Points_'+label+'_'+str(ident))
 gid(ax.fill_between(cx,lo,hi,color='#d3d3d3',alpha=.25,zorder=1),'Confidence_Interval_'+label)
 gid(ax.plot(cx,cy,color=style['curve_color'],lw=style['curve_width'],zorder=4)[0],'GAM_Curve_'+label)
 # Saved bootstrap classifications; no new significance calculation.
 sig=cu.Trend_Significance.to_numpy();core=cu.In_Core_P05_P95.to_numpy(dtype=bool)
 for s in ['significant_increase','significant_decrease']:
  ys=np.where((sig==s)&core,cy,np.nan);gid(ax.plot(cx,ys,color=style['curve_color'],lw=style['curve_width']+.35,zorder=5)[0],'Significant_Trend_'+label+'_'+s)
 hcolor=style['histogram_panel_colors'][panel_index]
 _,_,bars=axh.hist(y,bins=35,orientation='horizontal',color=hcolor,edgecolor='white',lw=.25)
 for i,b in enumerate(bars):gid(b,'Histograms_'+label+'_'+str(i))
 axh.set_xlabel('Country count',fontsize=6);axh.xaxis.set_major_locator(plt.MaxNLocator(2,integer=True))
 ylabel={'cphi':'CPHI','inactivity':'Insufficient physical\nactivity (%)','life':'Life expectancy\n(years)','obesity':'Obesity prevalence (ln)','development':['CSEOA','HSEOA','MSEOA','LSEOA'][n]}[kind]
 ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.xaxis.set_major_locator(plt.MaxNLocator(5));ax.yaxis.set_major_locator(plt.MaxNLocator(5))
 # Existing master AI reports CV R2 using the label R2. Preserve requested label and original numeric convention.
 stat=sm.iloc[0];t=ax.text(.025,.97,f'R²={stat.CV_R2:.2f}\nN={int(stat.N)}',transform=ax.transAxes,fontsize=6,va='top',bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1));gid(t,'Model_Statistics_'+label)
 t=ax.text(-.19,1.04,label,transform=ax.transAxes,fontsize=10,fontweight='bold');gid(t,'Panel_Label_'+label)
 cax=fig.add_axes([left,bottom-.072,width*.8,.007]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal');cax.set_gid('Colorbar_'+label);cb.set_label(c_label,fontsize=6,labelpad=1);cb.ax.tick_params(labelsize=6,pad=1,length=2)
 legend=[Line2D([],[],marker=m,color='none',markeredgecolor='#555',markersize=3,label=l) for l,m in [('High GDP','s'),('Medium GDP','o'),('Low GDP','^')]]
 quant=np.nanpercentile(size,[25,50,75]);qsize=8+32*(np.clip(np.log1p(quant),p5,p95)-p5)/(p95-p5)
 for q,ss in zip(quant,qsize):
  txt=f'{q:.0f}' if development else f'{q/1e6:.1f} M'
  legend.append(Line2D([],[],marker='o',color='none',markeredgecolor='#555',markersize=np.sqrt(ss),label=txt))
 ax.legend(handles=legend,loc='lower right',fontsize=5,framealpha=.7,ncol=3,columnspacing=.5,handletextpad=.2,title='GDP group / '+('vehicles per 1,000' if development else 'total population'),title_fontsize=5)
 (R/'plot_data'/f'{kind}_{n}_scatter.csv').parent.mkdir(exist_ok=True);d.to_csv(R/'plot_data'/f'{kind}_{n}_scatter.csv',index=False)
 cu.to_csv(R/'plot_data'/f'{kind}_{n}_curves.csv',index=False)
 return dict(kind=kind,model=n,N=len(d),model_terms=par.get('terms'),statistics_label='R² retained per manuscript instruction',statistics_numeric_source='saved CV_R2, matching original AI convention',source_root=str(O),source_scales={'x':'Exposure_Model_Scale','y':'Outcome_Model_Scale','curve':'Curve_Model_Scale','CI':'saved bootstrap 95%, converted to ln for obesity only'},scope_review='China/Taiwan health-source spatial correspondence remains a manuscript audit qualification; no data scope changed')
def association(fid,n=0):
 style=ST[fid];w,h=style['artboard_points'];fig=plt.figure(figsize=(w/72,h/72));has_top=fid in ('Fig4','Fig5');meta=[]
 if fid=='Fig4':kinds=['development']*4;ns=range(4);xlabel='Log(GDP per capita, USD)'
 else:kinds=['cphi','inactivity','life','obesity'];ns=[n]*4;xlabel=['CSEOA','HSEOA, ln(1+x)','MSEOA, ln(1+x)','LSEOA, ln(1+x)'][n]
 bottoms=[.56,.56,.13,.13] if has_top else [.59,.59,.15,.15]
 heights=.30 if has_top else .32
 for i,(kind,ni) in enumerate(zip(kinds,ns)):
  label=chr(ord('c')+i) if has_top else chr(ord('a')+i);meta.append(scatter_panel(fig,[.075+(i%2)*.50,bottoms[i],.405,heights],kind,ni,style,label,xlabel,i))
 if has_top:
  d,*_=model_data('development' if fid=='Fig4' else 'cphi',0);d=d.drop_duplicates('Standard_Country')
  if fid=='Fig4':arrays=[d.Log_GDP,d.Motor_Vehicles_Per_1000];labels=['Log(GDP per capita, USD)','Vehicles per 1,000 people']
  else:arrays=[d.Development_PC1,d.Total_Population/1e6];labels=['Development-PC1','Log(population, million)']
  for i,(a,l) in enumerate(zip(arrays,labels)):
   ax=fig.add_axes([.075+i*.50,.925,.375,.065]);axis_style(ax);ax.grid(False)
   bins=np.geomspace(a.min(),a.max(),36) if fid=='Fig5' and i==1 else 35
   ax.hist(a,bins=bins,color=style['top_histogram_colors'][i],edgecolor='white',lw=.25)
   if fid=='Fig5' and i==1:ax.set_xscale('log')
   ax.set_xlabel(l,fontsize=6,labelpad=1);ax.set_ylabel('Country count',fontsize=6,labelpad=1);ax.tick_params(labelsize=6,pad=1);gid(ax,'Histograms_'+chr(97+i));gid(ax.text(-.14,1.02,chr(97+i),transform=ax.transAxes,fontsize=10,fontweight='bold',va='top'),'Panel_Label_'+chr(97+i))
 finish(fig,fid,dict(panels=meta,style=style,review_status='DRAFT_STYLE_AND_SCOPE_QA_PENDING'))
def extended2():
 d=read(O/'04_Gini/national_composite_gini_R05km.csv');a=read(O/'02_accessibility/settlement_accessibility_all_levels_R05km.csv');continents=['Africa','Asia','Europe','North America','South America','Oceania','Global'];fig,axes=plt.subplots(3,1,figsize=(349.7517642066623/72,477.6993553524932/72));fig.subplots_adjust(left=.13,right=.98,bottom=.09,top=.98,hspace=.40)
 # Exact Illustrator preview RGB colors extracted from native ED2 country dots.
 palette=['#326DB5','#EA5631','#5BB970']
 for k,metrics in enumerate([['composite_gini'],['H_gini','M_gini','L_gini']]):
  ax=axes[k];axis_style(ax);ax.grid(False)
  for j,m in enumerate(metrics):
   values=[d[m].to_numpy() if c=='Global' else d.loc[d.continent==c,m].to_numpy() for c in continents];pos=np.arange(7)+(j-(len(metrics)-1)/2)*.24
   pointcolor='#6456A3' if k==0 else palette[j]
   ax.boxplot(values,positions=pos,widths=.19 if len(metrics)>1 else .40,showfliers=False,patch_artist=True,boxprops=dict(facecolor=pointcolor,alpha=.35,linewidth=.6),medianprops=dict(color='#333',lw=.8),whiskerprops=dict(lw=.6),capprops=dict(lw=.6))
   for ix,v in enumerate(values):
    # Deterministic display jitter keyed by country order, no value mutation.
    jitter=np.array([int(hashlib.sha256(f'{m}-{ix}-{l}'.encode()).hexdigest()[:8],16)/0xffffffff-.5 for l in range(len(v))])*.13
    ax.scatter(np.full(len(v),pos[ix])+jitter,v,s=7,color=pointcolor,alpha=.65,edgecolors='none')
  ax.set_xticks(range(7),[c.replace(' ','\n') for c in continents]);ax.set_ylim(0,1);ax.set_ylabel('Composite spatial Gini' if k==0 else 'Spatial Gini');ax.text(-.12,1.03,chr(97+k),transform=ax.transAxes,fontweight='bold',fontsize=11)
 ax=axes[2];axis_style(ax);ax.grid(False)
 for j,intensity in enumerate('HML'):
  for z,sett in enumerate(['Urban','Suburban','Rural']):
   vals=[]
   for c in continents:
    rows=a[(a.level==('global' if c=='Global' else 'continent'))&(a.region==c)&(a.settlement==sett)&(a.metric==intensity)&(a.transformation=='raw')]
    if len(rows)!=1:raise ValueError(f'Expected one accessibility statistic {c}/{sett}/{intensity}')
    vals.append(rows.iloc[0]['mean'])
   x=np.arange(7)+(j-1)*.24+(z-1)*.07;ax.bar(x,vals,width=.065,color=palette[j],alpha=[1,.65,.3][z],label=intensity+' '+sett)
 ax.set_xticks(range(7),[c.replace(' ','\n') for c in continents]);ax.set_ylabel('SEOA (m² per person)');ax.text(-.12,1.03,'c',transform=ax.transAxes,fontweight='bold',fontsize=11);ax.legend(ncol=3,fontsize=6,loc='upper left')
 finish(fig,'ED2',{'country_count':len(d),'boxplot_scope':'all country-level observations, global pool across six continents; whiskers1.5IQR','settlement_scope':'saved population weighted means; no Unknown reassignment','style_status':'native ED2 style validation pending'})
def radius():
 a=read(S/'plot_data/population_coverage.csv');a=a[(a.continent=='Global')&a.intensity_coverage.isin(list('HML'))];g=read(S/'plot_data/shared_grid_population_weighted_spearman_matrix.csv');fig,axes=plt.subplots(2,2,figsize=(7.1,5.2));fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.96,wspace=.34,hspace=.40);colors=['#7a93c9','#e79259','#85c252'];coverage=[]
 for z,key in enumerate('HML'):
  t=a[a.intensity_coverage==key].sort_values('radius_m');x=t.radius_m.to_numpy()/1000;y=t.population_coverage_share.to_numpy()*100;coverage.append(t)
  axes[0,0].plot(x,y,'o-',color=colors[z],lw=1.2,ms=3,label=key)
  axes[0,1].plot(x[1:],np.diff(y)/np.diff(x),'o-',color=colors[z],lw=1.2,ms=3,label=key)
 axes[0,0].set(ylabel='Population with positive SEOA (%)',xlabel='Search radius (km)',ylim=(0,100));axes[0,0].legend(frameon=False,ncol=3,fontsize=7)
 axes[0,1].set(ylabel='Additional coverage (percentage points/km)',xlabel='Interval end radius (km)');axes[0,1].set_ylim(bottom=0)
 matrix=g.set_index(g.columns[0]).apply(pd.to_numeric).to_numpy();im=axes[1,0].imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu');axes[1,0].set_xticks(range(5),[1,3,5,7,10]);axes[1,0].set_yticks(range(5),[1,3,5,7,10]);axes[1,0].set(xlabel='Search radius (km)',ylabel='Search radius (km)')
 for i in range(5):
  for j in range(5):axes[1,0].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>.7 else 'black')
 fig.colorbar(im,ax=axes[1,0],fraction=.045,pad=.03,label='Population-weighted Spearman ρ')
 frames=[]
 for rad in [1,3,5,7,10]:
  p=S/'statistics'/('countries_baseline_5km.csv' if rad==5 else f'countries_shared_{rad}km.csv');d=read(p);frames.append(dict(radius_km=rad,**{m:float(d[m].mean()) for m in ['H_gini','M_gini','L_gini','composite_gini']}))
 z=pd.DataFrame(frames);z.to_csv(R/'plot_data/radius_gini_country_equal_mean.csv',index=False)
 for m,color in zip(['H_gini','M_gini','L_gini','composite_gini'],colors+['#444']):axes[1,1].plot(z.radius_km,z[m],'o-',color=color,lw=1.2,ms=3,label=m.replace('_gini','').replace('composite','Composite'))
 axes[1,1].set(xlabel='Search radius (km)',ylabel='Mean national spatial Gini',ylim=(0,1));axes[1,1].legend(frameon=False,ncol=2,fontsize=7)
 for i,ax in enumerate(axes.flat):
  axis_style(ax);ax.grid(False);ax.text(-.20,1.05,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=11)
  if i!=2:ax.axvline(5,color='#777',ls='--',lw=.6);ax.set_xticks([1,3,5,7,10])
 finish(fig,'Supp_radius_sensitivity',{'scheme':'common5km reference','input':'completed integration_v2 statistics; no new experiment','gini_aggregation':'equal national mean; not a global pooled Gini','coverage_increment':'difference in population coverage percentage divided by difference in radius km','numbering':'supplementary figure number pending final manuscript arrangement'})
def run():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--task',action='append');ap.add_argument('--force',action='store_true');args=ap.parse_args()
 old=R/'logs/statistical_state.json'
 if old.exists():STATE.update(json.loads(old.read_text()))
 tasks={'Fig4':lambda:association('Fig4'),'Fig5':lambda:association('Fig5'),'Supp3':lambda:association('Supp3',1),'Supp4':lambda:association('Supp4',2),'Supp5':lambda:association('Supp5',3),'ED2':extended2,'Supp_radius_sensitivity':radius}
 for key,fn in tasks.items():
  if args.task and key not in args.task:continue
  t=time.perf_counter();STATE[key]={'status':'RUNNING'};savej(R/'logs/statistical_state.json',STATE)
  try:
   if psutil.virtual_memory().available<128*1024**3:raise RuntimeError('RESOURCE_WAIT: available memory below128GiB')
   fn();STATE[key]={'status':'SUCCESS_RENDERED_QA_PENDING','seconds':time.perf_counter()-t,'peak_process_rss_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2}
  except Exception as e:STATE[key]={'status':'FAILED','error':str(e),'traceback':traceback.format_exc()};plt.close('all')
  savej(R/'logs/statistical_state.json',STATE)
 pd.DataFrame(SOURCES).drop_duplicates('file').to_csv(R/'00_manifest/figure_source_manifest.csv',index=False);savej(R/'logs/statistical_state.json',STATE)
if __name__=='__main__':run()
