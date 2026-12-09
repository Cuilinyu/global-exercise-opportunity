# -*- coding: utf-8 -*-
"""GDP-based North/South accessibility insets. Run with Python + numpy + matplotlib.
Default: unchanged *_plot columns, equal country weights; whiskers=min/max,
boxes=Q1/Q3, centre=median. N/S membership is read from the supplied CSV.
Outputs: four individual SVG/PDF/600-dpi PNG panels and one preview strip.
"""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import argparse,csv,json,os

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[2]
    parser.add_argument('--input',type=Path,default=root/'数据/可达性总图数据/ns_plotting_values.csv')
    parser.add_argument('--output-dir',type=Path,default=root/'数据/可达性总图数据/North_South/GDP2022_insets')
    parser.add_argument('--language',choices=['zh','en'],default='en')
    args=parser.parse_args()
    cache=root/"Codex工作区/2026-10-30_补充表3与南北小图/mplcache"
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(cache))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    args.output_dir.mkdir(parents=True,exist_ok=True)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((x for x in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','WenQuanYi Micro Hei'] if x in fonts),None)
    if args.language=='zh' and not font:raise RuntimeError('Chinese font not found. Install a CJK font or use --language en.')
    plt.rcParams.update({'font.family':font if args.language=='zh' else 'Arial','font.size':9,'axes.linewidth':1.0,'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
    with args.input.open(encoding='utf-8-sig',newline='') as handle:rows=list(csv.DictReader(handle))
    counts={z:sum(r['NS']==z for r in rows) for z in ['N','S']}
    if sum(counts.values())!=len(rows):raise ValueError('Unclassified records present; resolve membership before plotting.')
    metrics=[('CSEOA','Composite_plot'),('HSEOA','High_Intensity_Sports_plot'),('MSEOA','Medium_Intensity_Sports_plot'),('LSEOA','Low_Intensity_Sports_plot')]
    def panel(ax,col):
        values=[np.array([float(r[col]) for r in rows if r['NS']==z]) for z in ['N','S']]
        if not all(np.isfinite(a).all() for a in values):raise ValueError('Nonfinite plot values')
        artists=ax.boxplot(values,positions=[1,2],widths=.48,whis=(0,100),showfliers=False,patch_artist=True,
            boxprops={'edgecolor':'#222222','linewidth':1},medianprops={'color':'#222222','linewidth':1.1},
            whiskerprops={'color':'#222222','linewidth':1},capprops={'color':'#222222','linewidth':1})
        for box,color in zip(artists['boxes'],['#EB7547','#20A2CB']):box.set_facecolor(color)
        ax.set(xlim=(.5,2.5),ylim=(-.025,1.025),xticks=[1,2],yticks=[0,.5,1])
        ax.set_xticklabels(['北','南'] if args.language=='zh' else ['N','S'])
        ax.set_yticklabels(['0.0','0.5','1.0'])
        ax.set_ylabel('可达性' if args.language=='zh' else 'Accessibility',labelpad=1)
        ax.tick_params(axis='both',direction='out',length=2.5,pad=1.5)
        ax.set_facecolor('none');ax.grid(False)
    for label,col in metrics:
        fig,ax=plt.subplots(figsize=(1.12,1.35));fig.subplots_adjust(left=.40,right=.95,bottom=.20,top=.96);panel(ax,col)
        for ext in ['svg','pdf','png']:fig.savefig(args.output_dir/f'North_South_{label}.{ext}',dpi=600,transparent=True)
        plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(5.7,1.9));fig.subplots_adjust(left=.08,right=.98,bottom=.20,top=.80,wspace=.8)
    for ax,(label,col) in zip(axes,metrics):panel(ax,col);ax.set_title(label,fontsize=10)
    fig.savefig(args.output_dir/'North_South_four_insets_preview.png',dpi=240,facecolor='white');plt.close(fig)
    (args.output_dir/'plot_metadata.json').write_text(json.dumps({'input':str(args.input),'counts':counts,'columns':dict(metrics),'whiskers':'min/max','weighting':'equal country','scale':'unchanged archived *_plot scores in [0,1]','classification':'2022 GDP threshold USD13845 with documented supplementary classifications; see supplementary_classification_sources.csv'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved four insets to {args.output_dir}; counts={counts}')

if __name__=='__main__':main()

