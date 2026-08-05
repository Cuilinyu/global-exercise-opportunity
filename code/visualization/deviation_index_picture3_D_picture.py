import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==========================================
# 0. 路径配置
# ==========================================
CSV_FILE_PATH = "/home/storageSDA1/fyz_zrh/experience_new/result/UrbanRural_Deviation_Index_Global/FigD_National_Weighted_Deviation.csv"
OUTPUT_DIR = "/home/storageSDA1/fyz_zrh/experience_new/result/picutre3/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 现在只输出一张合并图
OUT_PATH_COMBINED_PNG = os.path.join(
    OUTPUT_DIR,
    "Figure_D_UrbanPeriRural_ThreeIntensity_BoxScatter_Combined.png"
)

OUT_PATH_COMBINED_PDF = os.path.join(
    OUTPUT_DIR,
    "Figure_D_UrbanPeriRural_ThreeIntensity_BoxScatter_Combined.pdf"
)

# ==========================================
# 1. 全局风格
# ==========================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

    "font.size": 11.5,
    "axes.labelsize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.0,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "figure.dpi": 300,
    "savefig.dpi": 600,

    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,

    "pdf.fonttype": 42,
    "ps.fonttype": 42
})
# ==========================================
# 2. 参数设置
# ==========================================
CATEGORIES = ["Urban", "Peri-urban", "Rural"]
X_LABELS = ["Urban", "Peri-\nurban", "Rural"]

# 强度顺序与颜色：High红、Medium绿、Low蓝
INTENSITIES = [
    ("High_Intensity_Sports", "High", "#D73027"),   # 红
    ("Medium_Intensity_Sports", "Medium", "#13CB84"),  # 绿
    ("Low_Intensity_Sports", "Low", "#2C7BB6")      # 蓝
]

# 每个大类中心位置
GROUP_CENTERS = [0.00, 1.00, 2.00]

# 每个类别中三种强度的左右偏移
INTENSITY_OFFSETS = {
    "High_Intensity_Sports": -0.22,
    "Medium_Intensity_Sports": 0.00,
    "Low_Intensity_Sports": 0.22
}

# 显示控制
SHOW_TITLE = False
SHOW_GRID = False
SHOW_N = False

# 图尺寸：单张略宽一些
FIGSIZE = (4.25, 2.75)

# 显示范围百分位
Y_UPPER_PERCENTILE = 98.5
Y_LOWER_DISPLAY = -0.03

# 箱型图与散点风格
BOX_WIDTH = 0.18
BOX_ALPHA = 0.42
SCATTER_SIZE = 4
SCATTER_ALPHA = 0.25
JITTER = 0.024

rng = np.random.default_rng(42)

# ==========================================
# 3. 读取数据
# ==========================================
df = pd.read_csv(CSV_FILE_PATH)

df.columns = df.columns.str.strip()

df["Intensity"] = df["Intensity"].astype(str).str.strip()
df["Spatial_Category"] = df["Spatial_Category"].astype(str).str.strip()
df["Deviation_Index"] = pd.to_numeric(df["Deviation_Index"], errors="coerce")

df = df.dropna(subset=["Intensity", "Spatial_Category", "Deviation_Index"]).copy()
df = df[df["Deviation_Index"] >= 0].copy()

df = df[
    df["Intensity"].isin([x[0] for x in INTENSITIES])
    & df["Spatial_Category"].isin(CATEGORIES)
].copy()

# ==========================================
# 4. 辅助函数
# ==========================================
def get_axis_range(y_data, upper_percentile=98.5):
    """
    每张图单独计算纵轴范围。
    使用百分位截取显示范围，避免极端值导致主体数据被压缩。
    注意：只影响显示范围，不影响箱型图统计。
    """
    y_data = np.asarray(y_data, dtype=float)
    y_data = y_data[np.isfinite(y_data)]

    if len(y_data) == 0:
        return Y_LOWER_DISPLAY, 1.0, [0, 0.5, 1.0]

    y_upper = np.nanpercentile(y_data, upper_percentile)
    y_max_display = y_upper + max(0.06, y_upper * 0.08)

    # 保证至少显示到主体范围
    y_max_display = max(y_max_display, 0.8)

    # 根据范围自动设置刻度
    if y_max_display <= 1.0:
        step = 0.2
    elif y_max_display <= 1.6:
        step = 0.4
    elif y_max_display <= 2.4:
        step = 0.6
    else:
        step = 0.8

    y_ticks = np.arange(
        0,
        np.ceil(y_max_display / step) * step + 0.001,
        step
    )

    return Y_LOWER_DISPLAY, y_max_display, y_ticks


def draw_box_scatter_group(ax, y_data, pos, color):
    """
    箱型图 + 散点图
    每个位置对应一个强度在一个空间类别中的分布。
    """
    y_data = np.asarray(y_data, dtype=float)
    y_data = y_data[np.isfinite(y_data)]

    if len(y_data) == 0:
        return

    # 箱型图
    ax.boxplot(
        y_data,
        positions=[pos],
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(
            color="black",
            linewidth=1.05
        ),
        boxprops=dict(
            facecolor=color,
            edgecolor="#444444",
            linewidth=0.85,
            alpha=BOX_ALPHA
        ),
        whiskerprops=dict(
            color="#555555",
            linewidth=0.82
        ),
        capprops=dict(
            color="#555555",
            linewidth=0.82
        ),
        zorder=1
    )

    # 散点
    x = rng.normal(pos, JITTER, size=len(y_data))

    ax.scatter(
        x,
        y_data,
        s=SCATTER_SIZE,
        color=color,
        alpha=SCATTER_ALPHA,
        edgecolor=color,
        linewidth=0.12,
        zorder=3
    )


def style_axis(ax, y_min, y_max, y_ticks):
    if SHOW_GRID:
        ax.grid(
            axis="y",
            linestyle="--",
            linewidth=0.5,
            alpha=0.30
        )
    else:
        ax.grid(False)

    ax.set_axisbelow(True)

    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(y_ticks)

    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


# ==========================================
# 5. 绘制合并统计图
# ==========================================
def plot_combined_panel(dataframe, out_png, out_pdf):
    """
    城市、城郊和农村三类区域中，高、中、低强度 SDI 的
    箱型图与散点图组合。

    字体按最终组合图缩小后的可读性进行补偿。
    """
    fig, ax = plt.subplots(
        figsize=FIGSIZE,
        dpi=300
    )

    local_values = (
        dataframe["Deviation_Index"]
        .dropna()
        .values
    )

    y_min, y_max, y_ticks = get_axis_range(
        local_values,
        upper_percentile=Y_UPPER_PERCENTILE
    )

    style_axis(
        ax,
        y_min,
        y_max,
        y_ticks
    )

    # --------------------------------------------------------
    # 绘制三类区域 × 三种强度
    # --------------------------------------------------------
    for center, cat in zip(
        GROUP_CENTERS,
        CATEGORIES
    ):
        for (
            intensity_code,
            intensity_label,
            color
        ) in INTENSITIES:

            pos = (
                center
                + INTENSITY_OFFSETS[intensity_code]
            )

            vals = dataframe.loc[
                (
                    dataframe["Spatial_Category"]
                    == cat
                )
                & (
                    dataframe["Intensity"]
                    == intensity_code
                ),
                "Deviation_Index"
            ].dropna().values

            draw_box_scatter_group(
                ax=ax,
                y_data=vals,
                pos=pos,
                color=color
            )

            if SHOW_N:
                ax.text(
                    pos,
                    y_max
                    - 0.04 * (y_max - y_min),
                    f"n={len(vals)}",
                    ha="center",
                    va="top",
                    fontsize=9.0,
                    color="#666666"
                )

    # 不设置图内标题
    ax.set_title("")

    # --------------------------------------------------------
    # 坐标轴
    # --------------------------------------------------------
    ax.set_xticks(
        GROUP_CENTERS
    )

    ax.set_xticklabels(
        X_LABELS,
        fontsize=10.5,
        linespacing=0.9
    )

    ax.set_ylabel(
        "Deviation index",
        fontsize=12.0,
        labelpad=6
    )

    ax.set_xlabel("")

    ax.tick_params(
        axis="x",
        labelsize=10.5,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=10.5,
        pad=3
    )

    # --------------------------------------------------------
    # 图例
    # --------------------------------------------------------
    legend_handles = [
        Patch(
            facecolor=color,
            edgecolor="#444444",
            alpha=BOX_ALPHA,
            label=label
        )
        for _, label, color in INTENSITIES
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        frameon=False,
        fontsize=10.0,
        ncol=3,
        handlelength=1.15,
        handleheight=0.8,
        columnspacing=0.85,
        handletextpad=0.35,
        borderaxespad=0.0
    )

    # --------------------------------------------------------
    # 边距
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.18,
        right=0.985,
        top=0.86,
        bottom=0.24
    )

    fig.savefig(
        out_png,
        format="png",
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        out_pdf,
        format="pdf",
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)


# ==========================================
# 6. 输出合并图
# ==========================================
plot_combined_panel(
    dataframe=df,
    out_png=OUT_PATH_COMBINED_PNG,
    out_pdf=OUT_PATH_COMBINED_PDF
)

print(f"Combined 图已保存至: {OUT_PATH_COMBINED_PNG}")
print(f"Combined PDF 已保存至: {OUT_PATH_COMBINED_PDF}")