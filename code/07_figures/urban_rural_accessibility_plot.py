import pandas as pd
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch, Rectangle

# =========================
# 1. 基础设置
# =========================
plt.rcParams['font.family'] = 'Arial'      # 如果系统没有 Arial，会自动回退
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 0.8

# 输入文件路径
CSV_PATH = r"D:\科研小组\数据\偏离指数总图数据\region_accessibility_contribution_for_plot.csv"

# 输出文件路径
OUTPUT_SVG = r"D:\科研小组\代码\画图\统一画图\urban_rural_accessibility\SEOA_mean_stacked_bars.svg"
OUTPUT_PNG = r"D:\科研小组\代码\画图\统一画图\urban_rural_accessibility\SEOA_mean_stacked_bars.png"

# 地区顺序
REGION_ORDER = [
    'Africa', 'Asia', 'Europe', 'North America',
    'Oceania', 'South America', 'Global'
]

# 横轴显示名称（可压缩一点）
REGION_LABELS = [
    'Africa', 'Asia', 'Europe', 'N America',
    'Oceania', 'S America', 'Global'
]

# 强度顺序
INTENSITY_ORDER = ['High', 'Medium', 'Low']

# 三个区域顺序（决定堆叠顺序）
SETTLEMENT_ORDER = ['Urban', 'Suburban', 'Rural']

# 强度用色系区分，城乡用实色深浅区分（不使用透明度）。
# 每个色系均为：城市深色、城郊中色、乡村浅色。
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

# ScientificColourMaps8 原始 RGB 取样；索引均按城市、城郊、乡村排列。
# 只截取单向明度区段，不将完整发散色图用作城乡顺序色图。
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
    # 按 Nature 的可访问性原则设计，并非期刊指定色表。
    # 按用户要求保留红绿蓝主题；H/M/L 标签提供不依赖色觉的冗余编码。
    # 此自定义色表不是 Nature 官方色表，也不声称红绿组合符合其避用建议。
    # 固定色系的深、中、浅实色，避免 SCM 跨区取样带来的粉紫、黄绿偏移。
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
        # 检查实际线性 RGB 相对亮度，确保城市 < 城郊 < 乡村。
        linear = np.where(colors <= 0.04045, colors / 12.92,
                          ((colors + 0.055) / 1.055) ** 2.4)
        luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
        if not np.all(np.diff(luminance) > 0):
            raise ValueError(f'{args.palette}/{intensity}: 明度顺序错误')
        SETTLEMENT_COLORS[intensity] = dict(zip(SETTLEMENT_ORDER, map(to_hex, colors)))

# 所有方案均检查明度递增，使用不透明的 RGB 色值。
for intensity, shades in SETTLEMENT_COLORS.items():
    rgb = np.array([to_rgb(shades[s]) for s in SETTLEMENT_ORDER])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if not np.all(np.diff(linear @ np.array([0.2126, 0.7152, 0.0722])) > 0):
        raise ValueError(f'{intensity}: 城市、城郊、乡村必须由深至浅')

# 分方案保存，方便并排比较。
output_stem = f'SEOA_mean_palette_{args.palette}_{args.outline}_outline'
OUTPUT_SVG = str(Path(OUTPUT_SVG).with_stem(output_stem))
OUTPUT_PNG = str(Path(OUTPUT_PNG).with_stem(output_stem))

# 图例使用各色系的深色，以及表示城乡明度顺序的实色灰阶。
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
# 2. 读取数据
# =========================
df = pd.read_csv(CSV_PATH)

# 只保留 High / Medium / Low
df = df[df['Metric'].isin(INTENSITY_ORDER)].copy()

# 各城乡类别的均值；CSV 中 Urban_mean 的 U 为大写。
# 保留堆叠形式：各段高度为均值，柱顶为三类均值之和，不是地区总体均值。
value_cols = {
    'Urban': 'Urban_mean',
    'Suburban': 'Suburban_mean',
    'Rural': 'Rural_mean'
}

# 统一排序
df['Region'] = pd.Categorical(df['Region'], categories=REGION_ORDER, ordered=True)
df['Metric'] = pd.Categorical(df['Metric'], categories=INTENSITY_ORDER, ordered=True)
df = df.sort_values(['Region', 'Metric']).copy()


# =========================
# 3. 整理成查找字典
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
# 4. 开始绘图
# =========================
fig, ax = plt.subplots(figsize=(183 / 25.4, 82 / 25.4), dpi=300)

x_base = np.arange(len(REGION_ORDER), dtype=float)

# 每个地区内部 3 根柱子的偏移
bar_offsets = {
    'High': -0.23,
    'Medium': 0.00,
    'Low': 0.23
}

bar_width = 0.18

# 堆叠柱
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

        # 外框与内部边界各描一次，避免重叠描边加粗。
        if args.outline == 'black':
            ax.add_patch(Rectangle(
                (x - bar_width / 2, 0), bar_width, bottom,
                facecolor='none', edgecolor='black', linewidth=0.3,
                joinstyle='miter', zorder=4
            ))


# =========================
# 5. 坐标轴与样式
# =========================
ax.set_xticks(x_base)
ax.set_xticklabels(REGION_LABELS, fontsize=7)
ax.set_ylabel('Mean SEOA (stacked by settlement)', fontsize=7)
# 强度同时用文字标识，灰度输出或色觉差异下也可读取。
for i in range(len(REGION_ORDER)):
    for intensity in INTENSITY_ORDER:
        ax.text(x_base[i] + bar_offsets[intensity], -0.027, intensity[0],
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=5.5, color='black', clip_on=False)

# 自动给一个稍微宽松的上界
max_total = 0
for region in REGION_ORDER:
    for intensity in INTENSITY_ORDER:
        if (region, intensity) in lookup:
            total_val = sum(lookup[(region, intensity)][s] for s in SETTLEMENT_ORDER)
            if total_val > max_total:
                max_total = total_val

ax.set_ylim(0, max_total * 1.10)
ax.set_xlim(-0.5, len(REGION_ORDER) - 0.5)

# 网格线
ax.grid(False)
ax.set_axisbelow(True)

# 边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 刻度
ax.tick_params(axis='x', labelsize=7, width=0.7, length=3, pad=15)
ax.tick_params(axis='y', labelsize=7, width=0.7, length=3)


# =========================
# 6. 图例
# =========================
# 图例1：强度（颜色）
intensity_handles = [
    Patch(
        facecolor=INTENSITY_COLORS[k],
        edgecolor=INTENSITY_COLORS[k],
        label=f'{k} ({k[0]})'
    )
    for k in INTENSITY_ORDER
]

# 图例2：区域（实色深浅）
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
# 7. 保存
# =========================
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=0.89)
plt.savefig(OUTPUT_SVG, format='svg')
plt.savefig(str(Path(OUTPUT_SVG).with_suffix('.pdf')), format='pdf')
plt.savefig(OUTPUT_PNG, format='png', dpi=450)
plt.close()

print(f"Saved SVG: {OUTPUT_SVG}")
print(f"Saved PNG: {OUTPUT_PNG}")
