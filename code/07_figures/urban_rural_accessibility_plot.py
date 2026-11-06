import pandas as pd
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch, Rectangle

# =========================
# 1. Basic settings
# =========================
plt.rcParams['font.family'] = 'Arial'      # Fall back to available fonts if Arial is unavailable.
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 0.8

# Input path.
CSV_PATH = r"D:\科研小组\数据\偏离指数总图数据\region_accessibility_contribution_for_plot.csv"

# Output path.
OUTPUT_SVG = r"D:\科研小组\代码\画图\统一画图\urban_rural_accessibility\SEOA_mean_stacked_bars.svg"
OUTPUT_PNG = r"D:\科研小组\代码\画图\统一画图\urban_rural_accessibility\SEOA_mean_stacked_bars.png"

# Region order.
REGION_ORDER = [
    'Africa', 'Asia', 'Europe', 'North America',
    'Oceania', 'South America', 'Global'
]

# Horizontal-axis display labels.
REGION_LABELS = [
    'Africa', 'Asia', 'Europe', 'N America',
    'Oceania', 'S America', 'Global'
]

# Intensity order.
INTENSITY_ORDER = ['High', 'Medium', 'Low']

# Settlement-type order determines stacking order.
SETTLEMENT_ORDER = ['Urban', 'Suburban', 'Rural']

# Encode intensity by hue and settlement type by opaque colour lightness.
# Use dark, medium and light shades for urban, suburban and rural areas.
SETTLEMENT_COLORS = {
    'High': {
        'Urban': '#A93636', 'Suburban': '#D87575', 'Rural': '#F0BDBD'
    },
    'Medium': {
        'Urban': '#28734F', 'Suburban': '#65A883', 'Rural': '#B8DCC8'
    },
    'Low': {
        'Urban': '#285A8E', 'Suburban': '#699BC7', 'Rural': '#BED5EA'
    }
}

# Sample original ScientificColourMaps8 RGB values in urban/suburban/rural order.
# Use a monotonic-lightness segment rather than a full diverging map for ordered settlement types.
SCM_SCHEMES = {
    'A': {'High': ('berlin', [192, 224, 255]),
          'Medium': ('cork', [224, 192, 160]),
          'Low': ('oslo', [96, 152, 208])},
    'B': {'High': ('vik', [232, 200, 168]),
          'Medium': ('cork', [232, 200, 168]),
          'Low': ('vik', [40, 72, 104])},
    'C': {'High': ('berlin', [184, 220, 252]),
          'Medium': ('vanimo', [184, 216, 248]),
          'Low': ('berlin', [64, 32, 0])},
}
parser = argparse.ArgumentParser(description='城乡可达性绘图：实色深浅配色')
parser.add_argument('--palette', choices=['nature', 'A', 'B', 'C', 'previous'], default='C',
                    help='nature: 暗红/灰绿/钢蓝；A/B/C: SCM 对比方案；previous: 最初实色方案')
parser.add_argument('--outline', choices=['black', 'none'], default='black',
                    help='black 为 0.3 pt 黑色外框及城乡分界线')
args = parser.parse_args()
if args.palette == 'nature':
    # Use accessibility-oriented design principles; these are not journal-prescribed colours.
    # Retain the requested red/green/blue theme; H/M/L labels provide redundant non-colour encoding.
    # This custom palette is not an official Nature palette; red-green pairing does not follow its avoidance guidance.
    # Use fixed dark/medium/light shades to avoid unwanted hue shifts across colour-map segments.
    SETTLEMENT_COLORS = {
        'High': dict(zip(SETTLEMENT_ORDER, ['#984B53', '#BD8086', '#DEC0C3'])),
        'Medium': dict(zip(SETTLEMENT_ORDER, ['#356C58', '#79A08D', '#BED1C6'])),
        'Low': dict(zip(SETTLEMENT_ORDER, ['#3D607F', '#7F9AB2', '#C2D0DD'])),
    }
elif args.palette != 'previous':
    palette_root = Path(r'D:\科研小组\ScientificColourMaps8_TXT\palettes')
    SETTLEMENT_COLORS = {}
    for intensity, (name, indices) in SCM_SCHEMES[args.palette].items():
        rgb = np.loadtxt(palette_root / name / f'{name}.txt')
        colors = rgb[indices]
        # Check linear-RGB relative luminance: urban < suburban < rural.
        linear = np.where(colors <= 0.04045, colors / 12.92,
                          ((colors + 0.055) / 1.055) ** 2.4)
        luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
        if not np.all(np.diff(luminance) > 0):
            raise ValueError(f'{args.palette}/{intensity}: 明度顺序错误')
        SETTLEMENT_COLORS[intensity] = dict(zip(SETTLEMENT_ORDER, map(to_hex, colors)))

# Verify increasing luminance for all palettes using opaque RGB colours.
for intensity, shades in SETTLEMENT_COLORS.items():
    rgb = np.array([to_rgb(shades[s]) for s in SETTLEMENT_ORDER])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if not np.all(np.diff(linear @ np.array([0.2126, 0.7152, 0.0722])) > 0):
        raise ValueError(f'{intensity}: 城市、城郊、乡村必须由深至浅')

# Save each palette separately for comparison.
output_stem = f'SEOA_mean_palette_{args.palette}_{args.outline}_outline'
OUTPUT_SVG = str(Path(OUTPUT_SVG).with_stem(output_stem))
OUTPUT_PNG = str(Path(OUTPUT_PNG).with_stem(output_stem))

# Use dark hue samples for intensity legends and opaque greys for settlement lightness.
INTENSITY_COLORS = {
    intensity: colors['Urban']
    for intensity, colors in SETTLEMENT_COLORS.items()
}
SETTLEMENT_LEGEND_COLORS = {
    'Urban': '#505050',
    'Suburban': '#969696',
    'Rural': '#D0D0D0'
}


# =========================
# 2. Read data
# =========================
df = pd.read_csv(CSV_PATH)

# Retain High/Medium/Low only.
df = df[df['Metric'].isin(INTENSITY_ORDER)].copy()

# Settlement-specific means; Urban_mean is capitalized in the CSV.
# Each segment is a category mean; the stacked total is their sum, not the regional mean.
value_cols = {
    'Urban': 'Urban_mean',
    'Suburban': 'Suburban_mean',
    'Rural': 'Rural_mean'
}

# Apply a common sort order.
df['Region'] = pd.Categorical(df['Region'], categories=REGION_ORDER, ordered=True)
df['Metric'] = pd.Categorical(df['Metric'], categories=INTENSITY_ORDER, ordered=True)
df = df.sort_values(['Region', 'Metric']).copy()


# =========================
# 3. Build a lookup dictionary
# =========================
lookup = {}
for _, row in df.iterrows():
    region = row['Region']
    intensity = row['Metric']
    lookup[(region, intensity)] = {
        'Urban': float(row[value_cols['Urban']]),
        'Suburban': float(row[value_cols['Suburban']]),
        'Rural': float(row[value_cols['Rural']]),
    }


# =========================
# 4. Plot
# =========================
fig, ax = plt.subplots(figsize=(183 / 25.4, 82 / 25.4), dpi=300)

x_base = np.arange(len(REGION_ORDER), dtype=float)

# Offsets for the three intensity bars within each region.
bar_offsets = {
    'High': -0.23,
    'Medium': 0.00,
    'Low': 0.23
}

bar_width = 0.18

# Stacked bars.
for i, region in enumerate(REGION_ORDER):
    for intensity in INTENSITY_ORDER:
        if (region, intensity) not in lookup:
            continue

        x = x_base[i] + bar_offsets[intensity]

        bottom = 0.0
        for settlement in SETTLEMENT_ORDER:
            value = lookup[(region, intensity)][settlement]
            color = SETTLEMENT_COLORS[intensity][settlement]

            ax.bar(
                x, value,
                width=bar_width,
                bottom=bottom,
                color=color,
                edgecolor='none',
                linewidth=0,
                zorder=3
            )

            bottom += value
            if args.outline == 'black' and settlement != SETTLEMENT_ORDER[-1]:
                ax.hlines(bottom, x - bar_width / 2, x + bar_width / 2,
                          colors='black', linewidth=0.3, zorder=4)

        # Draw outer and internal borders once to avoid thick overlapping strokes.
        if args.outline == 'black':
            ax.add_patch(Rectangle(
                (x - bar_width / 2, 0), bar_width, bottom,
                facecolor='none', edgecolor='black', linewidth=0.3,
                joinstyle='miter', zorder=4
            ))


# =========================
# 5. Axes and styling
# =========================
ax.set_xticks(x_base)
ax.set_xticklabels(REGION_LABELS, fontsize=7)
ax.set_ylabel('Mean SEOA (stacked by settlement)', fontsize=7)
# Label intensity with text for greyscale and colour-independent interpretation.
for i in range(len(REGION_ORDER)):
    for intensity in INTENSITY_ORDER:
        ax.text(x_base[i] + bar_offsets[intensity], -0.027, intensity[0],
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=5.5, color='black', clip_on=False)

# Add headroom above the largest value.
max_total = 0
for region in REGION_ORDER:
    for intensity in INTENSITY_ORDER:
        if (region, intensity) in lookup:
            total_val = sum(lookup[(region, intensity)][s] for s in SETTLEMENT_ORDER)
            if total_val > max_total:
                max_total = total_val

ax.set_ylim(0, max_total * 1.10)
ax.set_xlim(-0.5, len(REGION_ORDER) - 0.5)

# Grid lines.
ax.grid(False)
ax.set_axisbelow(True)

# Spines.
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Ticks.
ax.tick_params(axis='x', labelsize=7, width=0.7, length=3, pad=15)
ax.tick_params(axis='y', labelsize=7, width=0.7, length=3)


# =========================
# 6. Legends
# =========================
# Legend 1: intensity (hue).
intensity_handles = [
    Patch(
        facecolor=INTENSITY_COLORS[k],
        edgecolor=INTENSITY_COLORS[k],
        label=f'{k} ({k[0]})'
    )
    for k in INTENSITY_ORDER
]

# Legend 2: settlement type (lightness).
settlement_handles = [
    Patch(
        facecolor=SETTLEMENT_LEGEND_COLORS[s],
        edgecolor=SETTLEMENT_LEGEND_COLORS[s],
        label=s
    )
    for s in SETTLEMENT_ORDER
]

leg1 = ax.legend(
    handles=intensity_handles,
    title=None,
    frameon=False,
    fontsize=7,
    loc='upper left',
    bbox_to_anchor=(0.00, 1.02),
    ncol=3,
    handlelength=1.0,
    handletextpad=0.4,
    columnspacing=1.1,
    borderaxespad=0
)
ax.add_artist(leg1)

ax.legend(
    handles=settlement_handles,
    title=None,
    frameon=False,
    fontsize=7,
    loc='upper left',
    bbox_to_anchor=(0.46, 1.02),
    ncol=3,
    handlelength=1.0,
    handletextpad=0.4,
    columnspacing=1.1,
    borderaxespad=0
)


# =========================
# 7. Save
# =========================
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=0.89)
plt.savefig(OUTPUT_SVG, format='svg')
plt.savefig(str(Path(OUTPUT_SVG).with_suffix('.pdf')), format='pdf')
plt.savefig(OUTPUT_PNG, format='png', dpi=450)
plt.close()

print(f"Saved SVG: {OUTPUT_SVG}")
print(f"Saved PNG: {OUTPUT_PNG}")
