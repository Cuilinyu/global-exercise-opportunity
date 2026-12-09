"""Render adjacent-radius changes from saved CSVs; no accessibility/model refit.

Portable entry point:
 python radius_sensitivity_adjacent.py --input-root INPUT --output-dir OUTPUT
Optional --font-dir makes local/server typography reproducible.
"""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):
    os.environ[_k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLBACKEND']='Agg'
import argparse,csv,hashlib,json,platform,time

RADII=(1,3,5,7,10)
METRICS=('H_gini','M_gini','L_gini','composite_gini')

def render(input_root,output_dir,font_dir=None):
    started=time.perf_counter()
    source=Path(input_root).resolve();out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(out/'cache/matplotlib'))
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib import font_manager
    if font_dir:
        for p in sorted(Path(font_dir).glob('*.ttf')):font_manager.fontManager.addfont(str(p))
    inputs=[]
    def read(relative):
        p=source/relative
        with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        inputs.append({'relative_path':relative,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(rows)})
        return rows
    coverage=read('plot_data/population_coverage.csv');curves={};audit=[]
    widths=np.diff(np.array(RADII,dtype=float));assert widths.tolist()==[2,2,2,3]
    for key in 'HML':
        rows=sorted([r for r in coverage if r['continent']=='Global' and r['intensity_coverage']==key],key=lambda r:float(r['radius_m']))
        assert len(rows)==5 and [float(r['radius_m'])/1000 for r in rows]==list(RADII)
        denominator=np.array([float(r['population_total']) for r in rows]);assert np.allclose(denominator,denominator[0],rtol=1e-12)
        y=np.array([float(r['population_coverage_share'])*100 for r in rows]);gain=np.diff(y)
        assert np.isfinite(y).all() and np.all((y>=0)&(y<=100)) and np.all(gain>=-1e-10)
        curves[key]={'levels':y.tolist(),'gain_pp':gain.tolist(),'gain_pp_per_km':(gain/widths).tolist()}
        for j in range(4):audit.append({'metric':'population_coverage','indicator':key+'SEOA','start_km':RADII[j],'end_km':RADII[j+1],'width_km':int(widths[j]),'previous_value':y[j],'next_value':y[j+1],'change':gain[j],'change_per_km':gain[j]/widths[j],'direction':'next_minus_previous','unit':'percentage points'})
    means=[];ids=None
    for radius in RADII:
        relative='statistics/'+('countries_baseline_5km.csv' if radius==5 else f'countries_shared_{radius}km.csv')
        rows=read(relative);current={r['country_id'] for r in rows}
        assert len(rows)==186 and len(current)==186
        if ids is None:ids=current
        assert current==ids
        values=np.array([[float(r[m]) for m in METRICS] for r in rows]);assert np.isfinite(values).all() and np.all((values>=0)&(values<=1))
        means.append(values.mean(axis=0))
    means=np.array(means);reduction=means[:-1]-means[1:]
    assert np.allclose(reduction.sum(axis=0),means[0]-means[-1],rtol=1e-12,atol=1e-14)
    for k,key in enumerate(METRICS):
        for j in range(4):audit.append({'metric':'equal_country_mean_spatial_gini','indicator':key,'start_km':RADII[j],'end_km':RADII[j+1],'width_km':int(widths[j]),'previous_value':means[j,k],'next_value':means[j+1,k],'change':reduction[j,k],'change_per_km':'','direction':'previous_minus_next','unit':'Gini coefficient'})
    rows=read('plot_data/shared_grid_population_weighted_spearman_matrix.csv')
    assert [int(r['radius_km']) for r in rows]==list(RADII)
    matrix=np.array([[float(r[f'{k}km']) for k in RADII] for r in rows])
    assert np.isfinite(matrix).all() and np.allclose(matrix,matrix.T) and np.allclose(np.diag(matrix),1)
    plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','font.size':7,'axes.labelsize':8,'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.unicode_minus':False,'svg.hashsalt':'adjacent_radius_v1','pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(7.5,5.6));fig.subplots_adjust(left=.12,right=.97,bottom=.10,top=.95,wspace=.40,hspace=.43)
    colors=['#7a93c9','#e79259','#85c252'];x=np.arange(4);labels=['1–3','3–5','5–7','7–10']
    for key,color in zip('HML',colors):
        axes[0,0].plot(x,curves[key]['gain_pp'],'o-',color=color,lw=1.2,ms=3,label=key+'SEOA')
        axes[0,1].plot(x,curves[key]['gain_pp_per_km'],'o-',color=color,lw=1.2,ms=3,label=key+'SEOA')
    axes[0,0].set_ylabel('Coverage gain (pp)');axes[0,1].set_ylabel('Coverage gain (pp/km)')
    axes[0,0].legend(frameon=False,ncol=3,fontsize=6.5,handlelength=1.5,columnspacing=1)
    for k,color in enumerate(colors+['#444']):axes[1,1].plot(x,reduction[:,k],'o-',color=color,lw=1.2,ms=3,label=['HSEOA','MSEOA','LSEOA','Composite'][k])
    axes[1,1].set_ylabel('Reduction in mean national\nspatial Gini');axes[1,1].legend(frameon=False,ncol=2,fontsize=6.5)
    for ax in [axes[0,0],axes[0,1],axes[1,1]]:
        ax.set_xticks(x,labels);ax.set_xlabel('Search-radius interval (km)');ax.set_xlim(-.16,3.16)
        ax.axvline(1,color='#888',ls='--',lw=.6,zorder=0)
        bottom,top=ax.get_ylim();ax.set_ylim(min(0,bottom),top*1.08)
    cmap=LinearSegmentedColormap.from_list('light_teal_blue',['#fff9ef','#e6f1df','#c9e4e3','#a5d1e0','#86b6d5'])
    im=axes[1,0].imshow(matrix,vmin=0,vmax=1,cmap=cmap)
    axes[1,0].set_xticks(range(5),RADII);axes[1,0].set_yticks(range(5),RADII);axes[1,0].set(xlabel='Search radius (km)',ylabel='Search radius (km)')
    for i in range(5):
        for j in range(5):axes[1,0].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=7,color='#253643')
    fig.colorbar(im,ax=axes[1,0],fraction=.045,pad=.03,label='Weighted Spearman ρ')
    for i,ax in enumerate(axes.flat):
        ax.spines[['top','right']].set_visible(False);ax.grid(False);ax.text(-.19,1.05,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=11)
    stem='Supplementary_Figure_4_radius_adjacent_changes'
    for ext in ('pdf','svg','png'):fig.savefig(out/(stem+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    with (out/'adjacent_radius_changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0]));writer.writeheader();writer.writerows(audit)
    numeric={'radii_km':RADII,'intervals_km':list(zip(RADII[:-1],RADII[1:])),'widths_km':widths.tolist(),'coverage':curves,'gini_order':METRICS,'gini_equal_country_means':means.tolist(),'gini_reductions':reduction.tolist(),'spearman_matrix':matrix.tolist()}
    (out/'plot_values.json').write_text(json.dumps(numeric,ensure_ascii=False,indent=2),encoding='utf8')
    receipt={'status':'SUCCESS_RENDERED','version':'20261126_adjacent_radius_v1','source_inputs':inputs,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python':platform.python_version(),'matplotlib':matplotlib.__version__,'numpy':np.__version__,'seconds':time.perf_counter()-started,'threads':1,'GPU':False,'new_accessibility_or_model_calculation':False,'n_countries':186,'valid_intervals_only':True,'definitions':{'a':'C(next)-C(previous), percentage points','b':'[C(next)-C(previous)]/[r(next)-r(previous)], percentage points/km','c':'unchanged shared-5km population-weighted grid Spearman matrix; colour limits 0–1','d':'mean country Gini(previous)-mean country Gini(next), equal country weights','dashed_lines':'3–5 km interval, whose upper endpoint is the 5-km reference'},'files':[p.name for p in sorted(out.glob('*')) if p.is_file()]}
    try:
        import psutil
        receipt['RSS_MiB_at_finish']=psutil.Process().memory_info().rss/1024**2
    except ImportError:pass
    (out/'render_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'status':receipt['status'],'output_dir':str(out),'seconds':receipt['seconds']},ensure_ascii=False))
    return numeric

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input-root',required=True,type=Path);ap.add_argument('--output-dir',required=True,type=Path);ap.add_argument('--font-dir',type=Path)
    args=ap.parse_args();render(args.input_root,args.output_dir,args.font_dir)
