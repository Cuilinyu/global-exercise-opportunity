# ============================================================
# SDI urbanicity statistics:
# Fig.1 One-panel continent-level urbanicity slope plot
# Fig.2 Global urbanicity gradient line plot
#
# Input CSV columns:
# Continent, Country, Intensity, Spatial_Category,
# Deviation_Index, Zone_Population
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 0. 路径配置
# ============================================================

INPUT_CSV = (
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/"
    "FigD_National_Weighted_Deviation.csv"
)

OUTPUT_DIR = (
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/"
    "appendix_urbanicity_stats_v3"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUT_CONTINENT_PNG = os.path.join(
    OUTPUT_DIR,
    "Figure_E_Continent_Urbanicity_SDI_Slope_OnePanel.png"
)

OUT_CONTINENT_PDF = os.path.join(
    OUTPUT_DIR,
    "Figure_E_Continent_Urbanicity_SDI_Slope_OnePanel.pdf"
)

OUT_GLOBAL_LINE_PNG = os.path.join(
    OUTPUT_DIR,
    "Figure_F_Global_Urbanicity_SDI_Gradient.png"
)

OUT_GLOBAL_LINE_PDF = os.path.join(
    OUTPUT_DIR,
    "Figure_F_Global_Urbanicity_SDI_Gradient.pdf"
)

OUT_GLOBAL_SUMMARY_CSV = os.path.join(
    OUTPUT_DIR,
    "Global_SDI_urbanicity_weighted_summary.csv"
)

OUT_CONTINENT_SUMMARY_CSV = os.path.join(
    OUTPUT_DIR,
    "Continent_SDI_urbanicity_weighted_summary.csv"
)


# ============================================================
# 1. 全局参数
# ============================================================

INTENSITY_ORDER = [
    "High",
    "Medium",
    "Low"
]

URBANICITY_ORDER = [
    "Urban",
    "Peri-urban",
    "Rural"
]

# 图2：强度颜色
# Low = 蓝色, Medium = 绿色, High = 红色
INTENSITY_COLORS = {
    "High": "#D73027",
    "Medium": "#13CB84",
    "Low": "#2C7BB6"
}

INTENSITY_LABELS = {
    "High": "High",
    "Medium": "Medium",
    "Low": "Low"
}

# 图1：7个洲/区域颜色
CONTINENT_ORDER = [
    "North America",
    "Central America",
    "South America",
    "Europe",
    "Africa",
    "Asia",
    "Oceania"
]

CONTINENT_COLORS = {
    "North America": "#4E79A7",
    "Central America": "#F28E2B",
    "South America": "#59A14F",
    "Europe": "#E15759",
    "Africa": "#B07AA1",
    "Asia": "#76B7B2",
    "Oceania": "#EDC948"
}

FIG_DPI = 300


# ============================================================
# 2. 名称标准化
# ============================================================

def normalize_intensity(x):
    x = str(x).strip()

    mapping = {
        "High_Intensity_Sports": "High",
        "Medium_Intensity_Sports": "Medium",
        "Low_Intensity_Sports": "Low",
        "High": "High",
        "Medium": "Medium",
        "Middle": "Medium",
        "Low": "Low",
        "High intensity": "High",
        "Medium intensity": "Medium",
        "Middle intensity": "Medium",
        "Low intensity": "Low",
        "High-intensity": "High",
        "Medium-intensity": "Medium",
        "Middle-intensity": "Medium",
        "Low-intensity": "Low"
    }

    return mapping.get(x, x)


def normalize_urbanicity(x):
    x = str(x).strip()

    mapping = {
        "Urban": "Urban",
        "urban": "Urban",
        "Peri-urban": "Peri-urban",
        "Periurban": "Peri-urban",
        "peri-urban": "Peri-urban",
        "periurban": "Peri-urban",
        "Peri_urban": "Peri-urban",
        "peri_urban": "Peri-urban",
        "Peri urban": "Peri-urban",
        "Rural": "Rural",
        "rural": "Rural"
    }

    return mapping.get(x, x)


def normalize_continent(x):
    x = str(x).strip()

    mapping = {
        "North_America": "North America",
        "North America": "North America",
        "Central_America": "Central America",
        "Central America": "Central America",
        "South_America": "South America",
        "South America": "South America",
        "Europe": "Europe",
        "Africa": "Africa",
        "Asia": "Asia",
        "Oceania": "Oceania"
    }

    return mapping.get(x, x)


# ============================================================
# 3. 人口加权分位数
# ============================================================

def weighted_quantile(values, weights, q):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    values = values[valid]
    weights = weights[valid]

    if len(values) == 0:
        return np.nan

    order = np.argsort(values)
    values = values[order]
    weights = weights[order]

    cum_weights = np.cumsum(weights)
    cum_weights = cum_weights / cum_weights[-1]

    return np.interp(q, cum_weights, values)


# ============================================================
# 4. 读取数据
# ============================================================

def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = [
        "Continent",
        "Country",
        "Intensity",
        "Spatial_Category",
        "Deviation_Index",
        "Zone_Population"
    ]

    missing = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "CSV 缺少必要列：\n"
            f"{missing}\n\n"
            "当前 CSV 列名为：\n"
            f"{list(df.columns)}"
        )

    df = df.copy()

    df["Continent"] = df["Continent"].apply(normalize_continent)
    df["Intensity"] = df["Intensity"].apply(normalize_intensity)
    df["Urbanicity"] = df["Spatial_Category"].apply(normalize_urbanicity)

    df["SDI"] = pd.to_numeric(
        df["Deviation_Index"],
        errors="coerce"
    )

    df["Population"] = pd.to_numeric(
        df["Zone_Population"],
        errors="coerce"
    )

    df = df[
        np.isfinite(df["SDI"])
        & np.isfinite(df["Population"])
        & (df["Population"] > 0)
    ].copy()

    df = df[
        df["Intensity"].isin(INTENSITY_ORDER)
        & df["Urbanicity"].isin(URBANICITY_ORDER)
        & df["Continent"].isin(CONTINENT_ORDER)
    ].copy()

    df["Intensity"] = pd.Categorical(
        df["Intensity"],
        categories=INTENSITY_ORDER,
        ordered=True
    )

    df["Urbanicity"] = pd.Categorical(
        df["Urbanicity"],
        categories=URBANICITY_ORDER,
        ordered=True
    )

    df["Continent"] = pd.Categorical(
        df["Continent"],
        categories=CONTINENT_ORDER,
        ordered=True
    )

    print("\n读取完成")
    print(f"有效记录数：{len(df):,}")

    return df


# ============================================================
# 5. 汇总统计
# ============================================================

def summarize_global(df):
    rows = []

    for intensity in INTENSITY_ORDER:
        for urbanicity in URBANICITY_ORDER:
            sub = df[
                (df["Intensity"] == intensity)
                & (df["Urbanicity"] == urbanicity)
            ].copy()

            if sub.empty:
                continue

            values = sub["SDI"].values
            weights = sub["Population"].values

            rows.append({
                "Intensity": intensity,
                "Urbanicity": urbanicity,
                "n_country_zone": len(sub),
                "population_sum": np.sum(weights),
                "weighted_mean": np.average(values, weights=weights),
                "weighted_q25": weighted_quantile(values, weights, 0.25),
                "weighted_median": weighted_quantile(values, weights, 0.50),
                "weighted_q75": weighted_quantile(values, weights, 0.75),
                "unweighted_mean": np.mean(values),
                "unweighted_median": np.median(values)
            })

    summary = pd.DataFrame(rows)

    summary["Intensity"] = pd.Categorical(
        summary["Intensity"],
        categories=INTENSITY_ORDER,
        ordered=True
    )

    summary["Urbanicity"] = pd.Categorical(
        summary["Urbanicity"],
        categories=URBANICITY_ORDER,
        ordered=True
    )

    summary = summary.sort_values(
        ["Intensity", "Urbanicity"]
    ).reset_index(drop=True)

    summary.to_csv(
        OUT_GLOBAL_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n全球汇总表已保存：{OUT_GLOBAL_SUMMARY_CSV}")

    return summary


def summarize_continent(df):
    rows = []

    for continent in CONTINENT_ORDER:
        for intensity in INTENSITY_ORDER:
            for urbanicity in URBANICITY_ORDER:
                sub = df[
                    (df["Continent"] == continent)
                    & (df["Intensity"] == intensity)
                    & (df["Urbanicity"] == urbanicity)
                ].copy()

                if sub.empty:
                    rows.append({
                        "Continent": continent,
                        "Intensity": intensity,
                        "Urbanicity": urbanicity,
                        "n_country_zone": 0,
                        "population_sum": np.nan,
                        "weighted_mean": np.nan,
                        "weighted_q25": np.nan,
                        "weighted_median": np.nan,
                        "weighted_q75": np.nan,
                        "unweighted_median": np.nan
                    })
                    continue

                values = sub["SDI"].values
                weights = sub["Population"].values

                rows.append({
                    "Continent": continent,
                    "Intensity": intensity,
                    "Urbanicity": urbanicity,
                    "n_country_zone": len(sub),
                    "population_sum": np.sum(weights),
                    "weighted_mean": np.average(values, weights=weights),
                    "weighted_q25": weighted_quantile(values, weights, 0.25),
                    "weighted_median": weighted_quantile(values, weights, 0.50),
                    "weighted_q75": weighted_quantile(values, weights, 0.75),
                    "unweighted_median": np.median(values)
                })

    summary = pd.DataFrame(rows)

    summary["Continent"] = pd.Categorical(
        summary["Continent"],
        categories=CONTINENT_ORDER,
        ordered=True
    )

    summary["Intensity"] = pd.Categorical(
        summary["Intensity"],
        categories=INTENSITY_ORDER,
        ordered=True
    )

    summary["Urbanicity"] = pd.Categorical(
        summary["Urbanicity"],
        categories=URBANICITY_ORDER,
        ordered=True
    )

    summary = summary.sort_values(
        ["Continent", "Intensity", "Urbanicity"]
    ).reset_index(drop=True)

    summary.to_csv(
        OUT_CONTINENT_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"大洲汇总表已保存：{OUT_CONTINENT_SUMMARY_CSV}")

    return summary


# ============================================================
# 6. 图1：同一个图中，High/Medium/Low 三行，每行7条洲线
# ============================================================

def plot_continent_urbanicity_slope_onepanel(summary):
    """
    在一个面板中展示 High、Medium、Low 三种强度下，
    七个洲从 Rural 到 Peri-urban 再到 Urban 的
    人口加权中位 SDI 变化。

    本版本重点优化：
    1. 顶部大洲图例整体上移；
    2. 右下角城乡图例移到图外右侧，避免遮挡线；
    3. 增大同一强度内部各洲线的垂直间距；
    4. 同时增大三种强度组之间的间距，避免相邻组挤压。
    """
    fig, ax = plt.subplots(
        figsize=(5.35, 3.25),
        dpi=FIG_DPI
    )

    # --------------------------------------------------------
    # 三种强度的中心位置：拉开组间距
    # --------------------------------------------------------
    base_y = {
        "High": 2.8,
        "Medium": 1.4,
        "Low": 0.0
    }

    # 7 个洲在同一强度内部上下错开：增大间距
    offsets = np.linspace(
        0.45,
        -0.45,
        len(CONTINENT_ORDER)
    )

    continent_offset = {
        continent: offsets[i]
        for i, continent in enumerate(CONTINENT_ORDER)
    }

    all_x_values = []

    # --------------------------------------------------------
    # 绘制 Rural -> Peri-urban -> Urban
    # --------------------------------------------------------
    for intensity in INTENSITY_ORDER:
        for continent in CONTINENT_ORDER:
            sub = summary[
                (summary["Intensity"] == intensity)
                & (summary["Continent"] == continent)
            ].copy()

            values = {}

            for urbanicity in URBANICITY_ORDER:
                val = sub.loc[
                    sub["Urbanicity"] == urbanicity,
                    "weighted_median"
                ]

                values[urbanicity] = (
                    val.iloc[0]
                    if len(val) > 0
                    else np.nan
                )

            x_rural = values["Rural"]
            x_peri = values["Peri-urban"]
            x_urban = values["Urban"]

            if not np.all(
                np.isfinite([x_rural, x_peri, x_urban])
            ):
                continue

            all_x_values.extend([
                x_rural,
                x_peri,
                x_urban
            ])

            y = base_y[intensity] + continent_offset[continent]
            color = CONTINENT_COLORS[continent]

            # 连线
            ax.plot(
                [x_rural, x_peri, x_urban],
                [y, y, y],
                color=color,
                linewidth=1.35,
                alpha=0.88,
                zorder=2
            )

            # Rural：空心圆
            ax.scatter(
                x_rural,
                y,
                s=22,
                facecolor="white",
                edgecolor=color,
                linewidth=1.25,
                zorder=4
            )

            # Peri-urban：空心圆 + 中心点
            ax.scatter(
                x_peri,
                y,
                s=22,
                facecolor="white",
                edgecolor=color,
                linewidth=1.25,
                zorder=4
            )

            ax.scatter(
                x_peri,
                y,
                s=4.5,
                facecolor=color,
                edgecolor="none",
                zorder=5
            )

            # Urban：实心圆
            ax.scatter(
                x_urban,
                y,
                s=24,
                facecolor=color,
                edgecolor="white",
                linewidth=0.55,
                zorder=5
            )

    # --------------------------------------------------------
    # y 轴
    # --------------------------------------------------------
    ax.set_yticks([
        base_y["High"],
        base_y["Medium"],
        base_y["Low"]
    ])

    ax.set_yticklabels(
        ["High", "Medium", "Low"],
        fontsize=9.6
    )

    ax.set_xlabel(
        "Population-weighted median SDI",
        fontsize=10.0,
        labelpad=7
    )

    ax.set_title("")

    ax.tick_params(
        axis="x",
        labelsize=8.9,
        pad=3,
        width=0.85,
        length=3.2
    )

    ax.tick_params(
        axis="y",
        labelsize=9.6,
        pad=4,
        width=0.85,
        length=3.2
    )

    # --------------------------------------------------------
    # SDI = 1 参考线
    # --------------------------------------------------------
    ax.axvline(
        1.0,
        linestyle="--",
        linewidth=0.9,
        color="#777777",
        alpha=0.75,
        zorder=1
    )

    ax.text(
        1.0,
        3.22,
        "Ideal = 1",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#555555"
    )

    # --------------------------------------------------------
    # 网格和边框
    # --------------------------------------------------------
    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.45,
        alpha=0.22
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)

    # --------------------------------------------------------
    # x 范围
    # --------------------------------------------------------
    if all_x_values:
        xmin = min(min(all_x_values), 1.0)
        xmax = max(max(all_x_values), 1.0)
        xrange = xmax - xmin

        if xrange <= 0:
            xrange = 0.5

        ax.set_xlim(
            max(0, xmin - 0.08 * xrange),
            xmax + 0.12 * xrange
        )

    # y 范围：给顶部图例和拉大的组间距留空间
    ax.set_ylim(-0.70, 3.35)

    # --------------------------------------------------------
    # 图例 1：洲颜色（往上移动）
    # --------------------------------------------------------
    continent_handles = [
        Line2D(
            [0],
            [0],
            color=CONTINENT_COLORS[continent],
            marker="o",
            markersize=3.8,
            linewidth=1.35,
            label=continent
        )
        for continent in CONTINENT_ORDER
    ]

    leg1 = ax.legend(
        handles=continent_handles,
        frameon=False,
        fontsize=7.5,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.14),   # 往上移
        ncol=4,
        handlelength=1.25,
        columnspacing=0.65,
        handletextpad=0.25,
        labelspacing=0.35,
        borderaxespad=0.0
    )

    ax.add_artist(leg1)

    # --------------------------------------------------------
    # 图例 2：城乡类型（移到图外右侧，避免挡线）
    # --------------------------------------------------------
    rural_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=5.2,
        markerfacecolor="white",
        markeredgecolor="#666666",
        markeredgewidth=1.2,
        label="Rural"
    )

    peri_handle = Line2D(
        [0],
        [0],
        marker=r"$\odot$",
        linestyle="none",
        markersize=7.2,
        color="#666666",
        label="Peri-urban"
    )

    urban_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=5.2,
        markerfacecolor="#666666",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Urban"
    )

    ax.legend(
        handles=[
            rural_handle,
            peri_handle,
            urban_handle
        ],
        frameon=False,
        fontsize=8.0,
        loc="lower left",
        bbox_to_anchor=(0.95, 0.02),   # 放到图外右侧
        ncol=1,
        handletextpad=0.40,
        labelspacing=0.28,
        borderaxespad=0.0
    )

    # --------------------------------------------------------
    # 边距：顶部和右侧都要留更多空间
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.12,
        right=0.83,
        top=0.82,
        bottom=0.18
    )

    fig.savefig(
        OUT_CONTINENT_PNG,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        OUT_CONTINENT_PDF,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"图1已保存：{OUT_CONTINENT_PNG}")
    print(f"图1 PDF已保存：{OUT_CONTINENT_PDF}")
# ============================================================
# 7. 图2：全球城乡梯度折线图
# ============================================================

def plot_global_urbanicity_gradient(summary):
    """
    全球 High、Medium、Low 三种强度 SDI 在
    Urban、Peri-urban 和 Rural 三类区域中的变化。

    本版本重新协调字体、图例、点线尺寸和边距，
    保证进入多面板图后仍然可读，同时避免元素拥挤。
    """
    fig, ax = plt.subplots(
        figsize=(4.40, 2.90),
        dpi=FIG_DPI
    )

    x = np.arange(
        len(URBANICITY_ORDER)
    )

    # ========================================================
    # 绘制三种强度
    # ========================================================
    for intensity in INTENSITY_ORDER:
        sub = summary[
            summary["Intensity"] == intensity
        ].copy()

        sub = sub.sort_values(
            "Urbanicity"
        )

        y = (
            sub["weighted_median"]
            .to_numpy(dtype=float)
        )

        q25 = (
            sub["weighted_q25"]
            .to_numpy(dtype=float)
        )

        q75 = (
            sub["weighted_q75"]
            .to_numpy(dtype=float)
        )

        color = INTENSITY_COLORS[intensity]

        ax.plot(
            x,
            y,
            marker="o",
            markersize=5.2,
            linewidth=1.75,
            color=color,
            label=(
                f"{INTENSITY_LABELS[intensity]} intensity"
            ),
            zorder=3
        )

        yerr = np.vstack([
            y - q25,
            q75 - y
        ])

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2.5,
            capthick=0.9,
            alpha=0.72,
            zorder=2
        )

    # ========================================================
    # SDI = 1 参考线
    # ========================================================
    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=0.9,
        color="#777777",
        alpha=0.78,
        zorder=1
    )

    ax.text(
        1.98,
        1.005,
        "Ideal = 1",
        fontsize=8.5,
        va="bottom",
        ha="right",
        color="#555555"
    )

    # ========================================================
    # 坐标轴
    # ========================================================
    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            "Urban",
            "Peri-urban",
            "Rural"
        ],
        fontsize=9.4
    )

    # 不再手动换行，避免纵轴标题看起来过大
    ax.set_ylabel(
        "Population-weighted median SDI",
        fontsize=9.8,
        labelpad=8
    )

    ax.set_xlabel("")
    ax.set_title("")

    ax.tick_params(
        axis="x",
        labelsize=9.4,
        pad=4,
        width=0.8,
        length=3
    )

    ax.tick_params(
        axis="y",
        labelsize=9.0,
        pad=3,
        width=0.8,
        length=3
    )

    # ========================================================
    # 边框与网格
    # ========================================================
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.45,
        alpha=0.23
    )

    # ========================================================
    # 纵轴范围
    # ========================================================
    ymin = np.nanmin(
        summary["weighted_q25"].values
    )

    ymax = np.nanmax(
        summary["weighted_q75"].values
    )

    if (
        np.isfinite(ymin)
        and np.isfinite(ymax)
    ):
        yrange = ymax - ymin

        if yrange <= 0:
            yrange = 0.5

        ax.set_ylim(
            max(
                0,
                ymin - 0.12 * yrange
            ),
            ymax + 0.22 * yrange
        )

    # ========================================================
    # 图例
    # ========================================================
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        fontsize=8.4,
        loc="lower left",
        bbox_to_anchor=(0.015, 0.015),
        handlelength=1.35,
        handletextpad=0.38,
        labelspacing=0.28,
        borderaxespad=0.0,
        borderpad=0.25
    )

    # ========================================================
    # 边距
    # ========================================================
    fig.subplots_adjust(
        left=0.21,
        right=0.975,
        top=0.95,
        bottom=0.21
    )

    fig.savefig(
        OUT_GLOBAL_LINE_PNG,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        OUT_GLOBAL_LINE_PDF,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(
        f"图2已保存："
        f"{OUT_GLOBAL_LINE_PNG}"
    )

    print(
        f"图2 PDF已保存："
        f"{OUT_GLOBAL_LINE_PDF}"
    )
# ============================================================
# 8. 主程序
# ============================================================

def main():
    print("=" * 80)
    print("SDI urbanicity plots")
    print("=" * 80)

    df = load_and_prepare_data(INPUT_CSV)

    global_summary = summarize_global(df)
    continent_summary = summarize_continent(df)

    plot_continent_urbanicity_slope_onepanel(continent_summary)

    plot_global_urbanicity_gradient(global_summary)

    print("\n全部完成，输出目录：")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()