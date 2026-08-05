#!/usr/bin/env python3
"""绘制全球国家可达性标签图（椭球投影版本）"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

# ===================== 新增：Cartopy =====================
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ===================== 路径配置 =====================
BASE_DIR = Path("/home/storageSDA1/fyz_zrh")
BOUNDARY_GPKG = BASE_DIR / "experience_new/data/global_country_boundaries1.gpkg"
LABELS_CSV = BASE_DIR / "experience_new/result/accessibility_colour/global_national_accessibility_labels_by_country.csv"
COUNTS_CSV = BASE_DIR / "experience_new/result/accessibility_colour/global_national_accessibility_label_counts.csv"
OUTPUT_DIR = BASE_DIR / "experience_new/result/accessibility_colour/global_distribution_map/test"
OUTPUT_SVG = (
    OUTPUT_DIR
    / "global_accessibility_label_mosaic_map.svg"
)
# ===================== 标签顺序 =====================
LABEL_ORDER = [
    "H-H-H", "H-H-M", "H-H-L",
    "H-M-H", "H-M-M", "H-M-L",
    "H-L-H", "H-L-M", "H-L-L",
    "M-H-H", "M-H-M", "M-H-L",
    "M-M-H", "M-M-M", "M-M-L",
    "M-L-H", "M-L-M", "M-L-L",
    "L-H-H", "L-H-M", "L-H-L",
    "L-M-H", "L-M-M", "L-M-L",
    "L-L-H", "L-L-M", "L-L-L",
]

# ===================== 国家名清洗 =====================
COUNTRY_ALIASES = {
    "bosnia herzegovina": "bosnia and herzegovina",
    "comores": "comoros",
    "congo brazzaville":"congo",
    "congo democratic republic":"democratic republic of the congo",
    "east timor": "timor leste",
    "germany latest":"germany",
    "ireland and northern ireland": "ireland",
    "macedonia": "north macedonia",
    "micronesia":"micronesia federated states of",
    "moldova":"republic of moldova",
    "netherlands":"netherlands kingdom of the",
    "united states": "united states of america",
    "us": "united states of america",
    "usa": "united states of america",
    "russia": "russian federation",
    "iran": "iran islamic republic of",
    "bolivia": "bolivia plurinational state of",
    "venezuela": "venezuela bolivarian republic of",
    "syria": "syrian arab republic",
    "tanzania": "united republic of tanzania",
    "laos": "lao people s democratic republic",
    "brunei": "brunei darussalam",
    "north korea": "democratic people s republic of korea",
    "south korea": "republic of korea",
    "czech republic": "czechia",
    "ivory coast": "cote d ivoire",
    "eswatini": "swaziland",
    "cape verde": "cabo verde",
    "palestine": "palestine state of",
    "vietnam": "viet nam",
    "turkiye": "turkey",
    "uk": "united kingdom of great britain and northern ireland",
}

def normalize_name(value: str) -> str:
    text = str(value).strip().lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    for ch in [",", "(", ")", "-", "_", ".", "'", "/"]:
        text = text.replace(ch, " ")
    text = " ".join(text.split())
    return COUNTRY_ALIASES.get(text, text)

# ===================== label处理 =====================
def label_to_score(label: str) -> int:
    mapping = {"L": 0, "M": 1, "H": 2}
    return sum(mapping.get(x, 0) for x in label.split("-"))

def label_group(label: str) -> str:
    score = label_to_score(label)
    if score >= 5:
        return "Class I"
    elif score >= 3:
        return "Class II"
    else:
        return "Class III"

# ===================== 颜色映射（保持你原逻辑） =====================
def build_color_map():
    cmap_i = plt.get_cmap("RdPu")
    cmap_ii = plt.get_cmap("YlOrRd")
    cmap_iii = LinearSegmentedColormap.from_list(
        "purple_to_blue",
        ["#6b21a8", "#7c3aed", "#6366f1", "#3b82f6", "#93c5fd"],
    )

    def assign(labels, cmap, lo, hi):
        ranked = sorted(labels, key=label_to_score)
        n = len(ranked)
        return {
            lb: cmap(lo + (hi - lo) * (i / max(n - 1, 1)))
            for i, lb in enumerate(ranked)
        }

    class_i = [x for x in LABEL_ORDER if label_group(x) == "Class I"]
    class_ii = [x for x in LABEL_ORDER if label_group(x) == "Class II"]
    class_iii = [x for x in LABEL_ORDER if label_group(x) == "Class III"]

    mapping = {}
    mapping.update(assign(class_iii, cmap_iii.reversed(), 0.18, 0.96))
    mapping.update(assign(class_ii, cmap_ii, 0.18, 0.72))
    mapping.update(assign(class_i, cmap_i.reversed(), 0.35, 0.96))
    mapping["H-H-H"] = (1, 0, 0, 1)
    return mapping

def grouped_label_order():
    out = []
    for c in ["Class I", "Class II", "Class III"]:
        labels = [x for x in LABEL_ORDER if label_group(x) == c]
        labels = sorted(labels, key=lambda x: (-label_to_score(x), x))
        out.extend(labels)
    return out

# ===================== 数据读取 =====================
def load_and_merge():
    """
    读取国家边界与国家可达性组合标签，
    仅为地图绘制服务。
    """
    boundary = gpd.read_file(
        BOUNDARY_GPKG
    )

    labels = pd.read_csv(
        LABELS_CSV
    )

    boundary_name_col = next(
        column
        for column in boundary.columns
        if column in [
            "gaul0_name",
            "NAME",
            "ADMIN",
            "name"
        ]
    )

    boundary["key"] = (
        boundary[boundary_name_col]
        .map(normalize_name)
    )

    labels["key"] = (
        labels["country"]
        .map(normalize_name)
    )

    merged = boundary.merge(
        labels[
            [
                "key",
                "country_label"
            ]
        ],
        on="key",
        how="left"
    )

    return merged
# ===================== 主绘图（核心修改点） =====================
def plot():
    """
    绘制全球国家可达性组合分类地图。
    仅输出地图，不绘制右侧柱状图。
    """
    merged = load_and_merge()

    color_map = build_color_map()

    merged["color"] = (
        merged["country_label"]
        .map(color_map)
        .fillna("#eeeeee")
    )

    OUTPUT_DIR.mkdir(
        exist_ok=True,
        parents=True
    )

    # ========================================================
    # SVG文字与字体设置
    # ========================================================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans"
        ],
        "svg.fonttype": "none",
        "axes.unicode_minus": False
    })

    # ========================================================
    # 建立地图画布
    # 与前面全球地图保持180 mm宽
    # ========================================================
    fig = plt.figure(
        figsize=(7.087, 3.80),
        dpi=300,
        facecolor="white"
    )

    ax = fig.add_subplot(
        1,
        1,
        1,
        projection=ccrs.Robinson()
    )

    ax.set_global()

    # ========================================================
    # 底图颜色
    # ========================================================
    ocean_color = "#BFE3FF"
    land_color = "#E6E6E6"

    ax.set_facecolor(
        ocean_color
    )

    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor=ocean_color,
        edgecolor="none",
        zorder=0
    )

    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor=land_color,
        edgecolor="none",
        zorder=1
    )

    # ========================================================
    # 国家分类填色
    # ========================================================
    for _, row in merged.iterrows():
        geometry = row.geometry

        if (
            geometry is None
            or geometry.is_empty
        ):
            continue

        ax.add_geometries(
            [geometry],
            crs=ccrs.PlateCarree(),
            facecolor=row["color"],
            edgecolor="#FFFFFF",
            linewidth=0.20,
            zorder=2
        )

    # ========================================================
    # 海岸线
    # ========================================================
    ax.coastlines(
        resolution="110m",
        linewidth=0.35,
        color="#777777",
        zorder=3
    )

    # ========================================================
    # Robinson椭球外框
    # ========================================================
    try:
        ax.spines["geo"].set_edgecolor(
            "#777777"
        )
        ax.spines["geo"].set_linewidth(
            0.8
        )
    except KeyError:
        pass

    # 删除标题
    ax.set_title("")

    # 删除坐标刻度
    ax.set_xticks([])
    ax.set_yticks([])

    # ========================================================
    # 统一地图边距
    # ========================================================
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.015
    )

    # ========================================================
    # SVG输出
    # ========================================================
    fig.savefig(
        OUTPUT_SVG,
        format="svg",
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(
        f"已输出地图SVG：{OUTPUT_SVG}"
    )

if __name__ == "__main__":
    plot()