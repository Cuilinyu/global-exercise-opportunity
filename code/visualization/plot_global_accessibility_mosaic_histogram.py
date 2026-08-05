#!/usr/bin/env python3
"""
Country composition across accessibility classes
Horizontal bar chart
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ==========================
# 路径
# ==========================

BASE_DIR = Path("/home/storageSDA1/fyz_zrh")

COUNTS_CSV = (
    BASE_DIR /
    "experience_new/result/accessibility_colour/"
    "global_national_accessibility_label_counts.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "experience_new/result/accessibility_colour/"
    "global_distribution_map/test"
)

OUTPUT_DIR.mkdir(
    exist_ok=True,
    parents=True
)

OUT_PNG = OUTPUT_DIR / "accessibility_class_composition.png"
OUT_PDF = OUTPUT_DIR / "accessibility_class_composition.pdf"



# ==========================
# 颜色
# 保持和国家分类地图一致
# ==========================

COLOR_MAP = {

    "H-H-H": "#ff0000",

    "H-H-M": "#d73027",
    "H-M-H": "#fc8d59",
    "H-M-M": "#fdae61",

    "M-M-M": "#fdb863",

    "M-M-L": "#91bfdb",
    "M-L-M": "#4575b4",
    "M-L-L": "#313695",

    "L-L-L": "#542788",
    "L-L-M": "#8073ac",
    "L-M-M": "#998ec3",
    "L-M-L": "#5e3c99",

}



# ==========================
# 读取数据
# ==========================

df = pd.read_csv(COUNTS_CSV)


# 只保留非0组合
df = df[df["count"] > 0].copy()


# 按数量排序
df = df.sort_values(
    "count",
    ascending=True
)


# ==========================
# 绘图
# ==========================

def plot_accessibility_class_composition(
    dataframe,
    out_png,
    out_pdf
):
    """
    绘制各可达性类别对应的国家数量水平柱状图。

    针对多面板组合图优化：
    - 增大文字相对于图面的比例；
    - 统一为前面统计图的输出尺寸；
    - 增大分类名称、横轴刻度和柱末数字；
    - 不设置图内标题；
    - 保留右侧数字显示空间。
    """
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.2,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    plot_df = dataframe.copy()

    plot_df = plot_df[
        plot_df["count"] > 0
    ].copy()

    plot_df = plot_df.sort_values(
        "count",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(4.25, 2.85),
        dpi=300
    )

    colors = [
        COLOR_MAP.get(
            label,
            "#999999"
        )
        for label in plot_df["country_label"]
    ]

    bars = ax.barh(
        plot_df["country_label"],
        plot_df["count"],
        color=colors,
        height=0.62,
        edgecolor="none"
    )

    max_count = plot_df["count"].max()

    # 柱末数字
    for bar, value in zip(
        bars,
        plot_df["count"]
    ):
        ax.text(
            value + max_count * 0.018,
            bar.get_y()
            + bar.get_height() / 2,
            str(int(value)),
            va="center",
            ha="left",
            fontsize=9.5,
            color="#222222"
        )

    # 横轴标题
    ax.set_xlabel(
        "Number of countries",
        fontsize=11.0,
        labelpad=6
    )

    ax.set_ylabel("")
    ax.set_title("")

    # 刻度字号
    ax.tick_params(
        axis="x",
        labelsize=9.5,
        length=3.2,
        width=0.9,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=9.5,
        length=0,
        width=0.9,
        pad=3
    )

    # 边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    # 给柱末数字留空间
    ax.set_xlim(
        0,
        max_count * 1.16
    )

    # 不显示网格
    ax.grid(False)

    # 统一边距
    fig.subplots_adjust(
        left=0.22,
        right=0.985,
        top=0.97,
        bottom=0.22
    )

    fig.savefig(
        out_png,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        out_pdf,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print("Saved:")
    print(out_png)
    print(out_pdf)

plot_accessibility_class_composition(
    dataframe=df,
    out_png=OUT_PNG,
    out_pdf=OUT_PDF
)