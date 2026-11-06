# -*- coding: utf-8 -*-
"""
Horizontal SDI layouts (fixed user palette):
100% stacked SDI distribution bars + right-side mean SDI dot panel

Input:
    continent_settlement_sdi_statistics.csv

Output:
    Multiple SVG figures with different color palettes
    saved in OUTPUT_DIR (overwrite if same filename exists)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# =========================================================
# 1. Paths and parameters
# =========================================================
INPUT_CSV = r"D:\科研小组\数据\偏离指数总图数据\continent_settlement_sdi_statistics.csv"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sdi_horizontal_final")

# =========================================================
# 2. Adjustable parameters
# =========================================================
TARGET_METRIC = "Composite"   # High / Medium / Low / Composite

REGION_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
    "Global",
]

SETTLEMENT_ORDER = ["Urban", "Suburban", "Rural"]

# Use the existing texture scheme.
HATCHES = {
    "Urban": None,
    "Suburban": "///",
    "Rural": "xx",
}

# Marker for mean SDI in the right-hand panel.
MEAN_MARKER = "o"

# Output filename prefix.
FILE_PREFIX = "scheme1_sdi_distribution_mean"

# =========================================================
# 3. Compare five horizontal layouts with fixed colours
# Colour encodes SDI interval, not settlement type.
# =========================================================
# Use the same four colours in ascending SDI order across all layouts.
PALETTES = {"user_fixed": {
    "lt_0_5": "#C6C6FF", "0_5_to_1_0": "#EBBCDA",
    "1_0_to_1_2": "#FFD17D", "gt_1_2": "#FF9898", "mean_dot": "#333333",
}}
# Select a single layout, e.g. LAYOUT_VARIANTS = ["A_clean"].
LAYOUT_VARIANTS = ["A_clean", "B_light_texture", "C_original_texture", "D_compact", "E_point_labels"]

# =========================================================
# 4. Global plot style
# =========================================================
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 9
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["hatch.linewidth"] = 0.7

# Figure size
FIG_W = 9.2
FIG_H = 8.4

# =========================================================
# 5. Read and reshape data
# =========================================================
def load_data():
    df = pd.read_csv(INPUT_CSV)

    df = df[df["Metric"] == TARGET_METRIC].copy()
    df = df[df["Region"].isin(REGION_ORDER)]
    df = df[df["Settlement_type"].isin(SETTLEMENT_ORDER)]

    df["Region"] = pd.Categorical(df["Region"], categories=REGION_ORDER, ordered=True)
    df["Settlement_type"] = pd.Categorical(df["Settlement_type"], categories=SETTLEMENT_ORDER, ordered=True)

    df = df.sort_values(["Region", "Settlement_type"]).reset_index(drop=True)
    return df


def build_distribution(df):
    """Convert cumulative proportions into four mutually exclusive interval shares."""
    out = df.copy()

    lt05 = out["Population_share_SDI_lt_0.5_pct"].astype(float)
    lt10 = out["Population_share_SDI_lt_1.0_pct"].astype(float)
    gt12 = out["Population_share_SDI_gt_1.2_pct"].astype(float)

    seg1 = lt05
    seg2 = lt10 - lt05
    seg4 = gt12
    seg3 = 100.0 - seg1 - seg2 - seg4   # 1.0–1.2

    # Guard against floating-point error.
    seg1 = seg1.clip(lower=0)
    seg2 = seg2.clip(lower=0)
    seg3 = seg3.clip(lower=0)
    seg4 = seg4.clip(lower=0)

    out["share_lt_0_5"] = seg1
    out["share_0_5_to_1_0"] = seg2
    out["share_1_0_to_1_2"] = seg3
    out["share_gt_1_2"] = seg4

    return out


def create_layout_positions():
    """Create y positions for 21 rows (7 regions × 3 settlement types), with gaps between
    regions.
    """
    y_positions = []
    region_centers = {}
    settlement_labels = []
    region_for_row = []

    y = 0.0
    gap_within = 1.0
    gap_between = 0.65

    for region in REGION_ORDER:
        ys = []
        for s in SETTLEMENT_ORDER:
            y_positions.append(y)
            ys.append(y)
            settlement_labels.append(s)
            region_for_row.append(region)
            y += gap_within
        region_centers[region] = np.mean(ys)
        y += gap_between

    return np.array(y_positions), region_centers, settlement_labels, region_for_row


# =========================================================
# 6. Plotting functions
# =========================================================
def plot_one_palette(df_plot, palette_name, palette):
    """Plot four horizontal SDI interval shares and means in five layout/texture variants.
    Retain the three-argument interface and data fields. Requires OUTPUT_DIR,
    REGION_ORDER, SETTLEMENT_ORDER and TARGET_METRIC. Set LAYOUT_VARIANTS = ['A_clean']
    for one layout; the default exports all five. Draw diagonal textures as individual
    vector segments rather than SVG patterns or Matplotlib hatches.
    """
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    region_order = list(REGION_ORDER)
    settlement_order = list(SETTLEMENT_ORDER)
    keys = ['share_lt_0_5', 'share_0_5_to_1_0', 'share_1_0_to_1_2', 'share_gt_1_2']
    color_keys = ['lt_0_5', '0_5_to_1_0', '1_0_to_1_2', 'gt_1_2']
    colors = [palette[k] for k in color_keys]
    labels = ['SDI < 0.5', '0.5 ≤ SDI < 1.0', '1.0 ≤ SDI ≤ 1.2', 'SDI > 1.2']
    rows = []
    for region in region_order:
        for settlement in settlement_order:
            sub = df_plot[(df_plot.Region == region) & (df_plot.Settlement_type == settlement)]
            if len(sub) != 1:
                raise ValueError(f'Missing or duplicate group: {region} / {settlement}')
            rows.append(sub.iloc[0])
    ordered = pd.DataFrame(rows).reset_index(drop=True)
    shares = ordered[keys].to_numpy(float)
    means = ordered.Population_weighted_mean_SDI.to_numpy(float)
    if not np.isfinite(shares).all() or not np.isfinite(means).all():
        raise ValueError('Nonfinite values were not silently removed.')
    if (shares < -1e-6).any() or (means < 0).any() or not np.allclose(shares.sum(axis=1), 100, atol=1e-6, rtol=0):
        raise ValueError('Invalid class shares / mean SDI.')
    # Recheck raw cumulative fields to detect errors hidden by clipping.
    cumulative = ['Population_share_SDI_lt_0.5_pct', 'Population_share_SDI_lt_1.0_pct', 'Population_share_SDI_gt_1.2_pct']
    if all(k in ordered.columns for k in cumulative):
        a,b,c = ordered[cumulative].to_numpy(float).T
        raw = np.column_stack([a,b-a,100-b-c,c])
        if not np.isfinite(raw).all() or (raw < -1e-6).any():
            raise ValueError('Invalid cumulative percentages; clipping is not permitted.')
        np.testing.assert_allclose(shares, raw, atol=1e-6, rtol=0)

    variants = {
        'A_clean': dict(size=(90,82), texture='none', compact=False, facet=False),
        'B_light_texture': dict(size=(90,82), texture='light', compact=False, facet=False),
        'C_original_texture': dict(size=(90,82), texture='original', compact=False, facet=False),
        'D_compact': dict(size=(90,66), texture='none', compact=True, facet=False),
        'E_point_labels': dict(size=(90,82), texture='none', compact=False, facet=False, labels=True),
    }
    selected = globals().get('LAYOUT_VARIANTS', list(variants))
    if isinstance(selected, str):
        selected = [selected]
    unknown = set(selected)-set(variants)
    if unknown:
        raise ValueError(f'Unknown layouts: {unknown}')

    def style_axes(ax):
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#555555')
        ax.spines['bottom'].set_linewidth(.45)
        ax.tick_params(axis='x',length=2,width=.45,pad=2)
        ax.tick_params(axis='y',length=0,pad=3)
        ax.set_axisbelow(True)

    def legend(fig, facet=False):
        order=[0,2,1,3]  # Matplotlib fills legends by column; arrange display order by row from low to high.
        handles=[Patch(facecolor=colors[k],edgecolor='none',label=labels[k]) for k in order]
        fig.legend(handles=handles,ncol=2,loc='upper center',bbox_to_anchor=(.53,.995),
                   frameon=False,fontsize=5.8,handlelength=1.25,handleheight=.85,
                   columnspacing=1.1,handletextpad=.45,labelspacing=.35,borderaxespad=0)

    def vector_texture(ax, y, height, settlement, strength):
        if settlement == 'Urban' or strength == 'none':
            return
        # Retain line width, opacity, spacing and dx in the dense version; change texture only in the sparse version.
        if strength == 'original':
            spacing = 3.8 if settlement == 'Suburban' else 4.6
            linewidth = .24 if settlement == 'Suburban' else .22
            alpha = .72
        else:
            spacing = 8.0 if settlement == 'Suburban' else 9.5
            linewidth = .19
            alpha = .36
        dx=1.9
        for direction in ([1] if settlement == 'Suburban' else [1,-1]):
            for start in np.arange(-dx,100+spacing,spacing):
                left=max(0,start);right=min(100,start+dx)
                if right <= left:
                    continue
                t0=(left-start)/dx;t1=(right-start)/dx
                y0=y-height/2; y1=y+height/2
                aa=y0+t0*height if direction==1 else y1-t0*height
                bb=y0+t1*height if direction==1 else y1-t1*height
                ax.plot([left,right],[aa,bb],color='#777777',lw=linewidth,
                        alpha=alpha,solid_capstyle='butt',zorder=4)

    def draw_rows(ax, subset, yy, bar_height, texture):
        values=subset[keys].to_numpy(float)
        left=np.zeros(len(subset))
        for k,color in enumerate(colors):
            ax.barh(yy,values[:,k],left=left,height=bar_height,color=color,
                    edgecolor='none',linewidth=0,zorder=2)
            left+=values[:,k]
        for y,settlement in zip(yy,subset.Settlement_type):
            vector_texture(ax,y,bar_height,settlement,texture)
        ax.set_xlim(0,100)
        ax.set_xticks([0,50,100])
        style_axes(ax)

    def standard_figure(cfg):
        compact=cfg['compact']
        fig=plt.figure(figsize=np.array(cfg['size'])/25.4)
        legend(fig)
        # Use label, distribution and mean-marker columns without a separate numeric column.
        xbar=.235 if not compact else .195
        wbar=.475 if not compact else .515
        bottom=.090 if not compact else .125
        top=.862 if not compact else .835
        ax=fig.add_axes([xbar,bottom,wbar,top-bottom])
        am=fig.add_axes([.765,bottom,.215,top-bottom],sharey=ax)
        gap=.58 if not compact else .36
        ys=np.array([i*(3+gap)+j for i in range(len(region_order)) for j in range(3)])
        draw_rows(ax,ordered,ys,.73,cfg['texture'])
        ylim=(ys[-1]+.65,-.65)
        ax.set_ylim(*ylim)
        ax.set_yticks(ys)
        settlements=list(ordered.Settlement_type.astype(str))
        ax.set_yticklabels([s[0] for s in settlements] if compact else settlements,
                           fontsize=5.3 if compact else 5.6)
        xmax=max(1.04,float(means.max())*1.06)
        am.scatter(means,ys,s=7 if compact else 9,color='#333333',edgecolor='none',zorder=3)
        am.axvline(1,color='#999999',ls=(0,(2,2)),lw=.5,zorder=0)
        am.set_xlim(0,xmax)
        am.set_xticks([0,.5,1] if xmax < 1.5 else [0,1,round(xmax,1)])
        am.tick_params(axis='y',left=False,labelleft=False)
        style_axes(am)
        am.set_ylim(*ylim)
        if cfg.get('labels',False):
            for y,mean in zip(ys,means):
                # Place values beside their markers: usually left, but right for near-zero values.
                place_left = mean >= .25
                am.annotate(f'{mean:.2f}',xy=(mean,y),
                            xytext=(-3.3 if place_left else 3.3,0),textcoords='offset points',
                            ha='right' if place_left else 'left',va='center',fontsize=5.0,
                            color='#444444',annotation_clip=False)
        for i,region in enumerate(region_order):
            mid=ys[3*i+1]
            # Separate region and settlement labels into distinct columns.
            yfig=fig.transFigure.inverted().transform(ax.transData.transform((0,mid)))[1]
            fig.text(.018,yfig,region.replace('North America','North\nAmerica').replace('South America','South\nAmerica'),
                     va='center',ha='left',fontsize=5.6 if compact else 6.0,
                     fontweight='bold' if region=='Global' else 'normal')
            if i < len(region_order)-1:
                separator=(ys[3*i+2]+ys[3*i+3])/2
                for axes in [ax,am]:
                    axes.axhline(separator,color='#E7E7E7',lw=.4,zorder=0)
        # Use short separate headings and show units once below to avoid label overlap.
        ax.set_title('Population share (%)',fontsize=6.2,pad=5,loc='center')
        am.set_title('Mean SDI',fontsize=6.2,pad=5)
        if compact:
            fig.text(.54,.017,'U: Urban   S: Suburban   R: Rural',ha='center',fontsize=5.4)
        return fig

    paths=[]
    records=[]
    style={'font.family':'Arial','font.size':5.6,'axes.labelsize':6.2,
           'xtick.labelsize':5.4,'ytick.labelsize':5.6,'text.color':'#303030',
           'xtick.color':'#444444','ytick.color':'#444444','svg.fonttype':'none',
           'axes.linewidth':.45,'figure.facecolor':'white','savefig.facecolor':'white'}
    with plt.rc_context(style):
        for variant in selected:
            cfg=variants[variant]
            fig=standard_figure(cfg)
            np.testing.assert_array_equal(fig.axes[1].collections[0].get_offsets()[:,0],means)
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            outside=[]
            for text in fig.findobj(Text):
                if text.get_visible() and text.get_text():
                    box=text.get_window_extent(renderer)
                    if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
                        outside.append(text.get_text())
            if outside:
                raise RuntimeError(f'{variant}: text outside figure: {outside}')
            stem=f'SDI_{TARGET_METRIC}_{variant}'
            for extension in ['svg','png']:
                destination=out/f'{stem}.{extension}'
                fig.savefig(destination,dpi=450,format=extension,facecolor='white')
                paths.append(str(destination))
            plt.close(fig)
            records.append(dict(layout=variant,**cfg))
    ordered.to_csv(out/f'plotted_data_{TARGET_METRIC}.csv',index=False,encoding='utf-8-sig')
    audit={'metric':TARGET_METRIC,'palette_name':palette_name,'colors':colors,
           'groups':len(ordered),'max_share_sum_error':float(np.max(abs(shares.sum(axis=1)-100))),
           'layouts':records,'outputs':paths,'mean_values_unchanged':True,
           'note':'No separate numeric column. A-D show mean dots only; E attaches numbers to their own dots.'}
    (out/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n'.join(paths))
    return paths
# =========================================================
# 7. Main workflow
# =========================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data()
    df_plot = build_distribution(df)

    print("Preview:")
    print(df_plot[[
        "Region", "Settlement_type", "Metric",
        "Population_weighted_mean_SDI",
        "share_lt_0_5", "share_0_5_to_1_0",
        "share_1_0_to_1_2", "share_gt_1_2"
    ]].head(12))
    print()

    for palette_name, palette in PALETTES.items():
        plot_one_palette(df_plot, palette_name, palette)

    print("\nDone.")
    print(f"All SVG files are saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
