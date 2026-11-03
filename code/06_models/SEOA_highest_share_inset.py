# -*- coding: utf-8 -*-
"""Inset bar chart: share of countries where each SEOA intensity ranks highest.
Run: python SEOA_highest_share_inset.py
Input: manuscript counts (H=11, M=21, L=154; N=186), not country-level data.
SVG text remains editable. Transparent canvas for placement in Figure 2e.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent / 'SEOA_highest_share_inset'
LABELS = ('HSEOA', 'MSEOA', 'LSEOA')
COUNTS = np.array([11, 21, 154])
TOTAL = 186
PERCENT = COUNTS / TOTAL * 100
# Inset dimensions: 48 x 38 mm. Keep near native size to preserve text readability.
FIGSIZE = (48 / 25.4, 38 / 25.4)
SELECTED_PALETTE = 'map_muted'
# Colors in HSEOA, MSEOA, LSEOA order; stylistic options, not journal requirements.
PALETTES = {
    'map_muted': ('#5683B5', '#E8BC64', '#D97860'),
    'map_soft': ('#80A8C7', '#EACD91', '#DD9A86'),
    'blue_teal_coral': ('#527EA4', '#79ABA7', '#D67D68'),
    'lavender_rose_blue': ('#918CC3', '#CE91AC', '#5A88B6'),
    'unified_blue': ('#668FB7', '#668FB7', '#668FB7'),
    'unified_lavender': ('#9693CB', '#9693CB', '#9693CB'),
}
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7,
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'axes.unicode_minus': False,
})


def draw_inset(ax, colors):
    x = np.arange(3)
    ax.bar(x, PERCENT, width=.56, color=colors, edgecolor='none', zorder=3)
    for i, (pct, count) in enumerate(zip(PERCENT, COUNTS)):
        ax.text(i, pct + 2, f'{pct:.1f}%\n(n={count})',
                ha='center', va='bottom', fontsize=6.8, linespacing=1.12)
    ax.set_xticks(x, LABELS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 107)
    ax.set_xlim(-.6, 2.6)
    ax.set_ylabel('Countries (%)', fontsize=7, labelpad=2)
    ax.set_title('Highest SEOA (N=186)', fontsize=7.2, pad=4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='both', width=.6, length=2.5, pad=2, labelsize=6.5)
    ax.tick_params(axis='x', length=0)
    ax.grid(False)
    ax.set_facecolor('none')


def save_single(name, colors, stem=None):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=.23, right=.98, bottom=.17, top=.85)
    draw_inset(ax, colors)
    dest = OUTPUT_DIR / (stem or name)
    fig.savefig(dest.with_suffix('.svg'), transparent=True)
    fig.savefig(dest.with_suffix('.png'), dpi=400, facecolor='white')
    plt.close(fig)


def main():
    assert COUNTS.sum() == TOTAL
    assert np.allclose(np.round(PERCENT, 1), [5.9, 11.3, 82.8])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, colors in PALETTES.items():
        save_single(name, colors)
    save_single(SELECTED_PALETTE, PALETTES[SELECTED_PALETTE], 'selected_inset')
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.8))
    fig.subplots_adjust(left=.07, right=.98, bottom=.08, top=.88, wspace=.38, hspace=.58)
    for idx, (ax, (name, colors)) in enumerate(zip(axes.flat, PALETTES.items()), 1):
        draw_inset(ax, colors)
        ax.text(.5, 1.26, f'{idx:02d}  {name}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=9, color='#333333')
    fig.savefig(OUTPUT_DIR / 'palette_comparison.svg', facecolor='white')
    fig.savefig(OUTPUT_DIR / 'palette_comparison.png', dpi=220, facecolor='white')
    plt.close(fig)
    (OUTPUT_DIR / 'data.csv').write_text(
        'Highest_SEOA,Country_count,Country_share_percent\n' +
        '\n'.join(f'{label},{count},{pct:.1f}' for label, count, pct in zip(LABELS, COUNTS, PERCENT)) + '\n',
        encoding='utf-8')
    print(f'Exported 6 palettes, selected inset and comparison to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
