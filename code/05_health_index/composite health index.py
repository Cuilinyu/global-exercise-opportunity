# -*- coding: utf-8 -*-

"""Compare three composite health indices using life expectancy (higher is healthier),
insufficient physical activity and obesity (lower is healthier). The arithmetic mean
allows compensation across dimensions; the geometric mean penalizes low scores more
strongly. The distance-to-ideal index measures proximity to high life expectancy, low
inactivity and low obesity. All indices range from 0 (poorer) to 1 (better health).
Export normalized indicators, composite indices, correlations, country rankings,
descriptive statistics and comparison figures.
"""

# ============================================================
# 0. Configuration
# ============================================================

import os

# ------------------------------------------------------------
# Input files.
# ------------------------------------------------------------

LIFE_EXPECTANCY_FILE = r"D:\科研小组\数据\数据来源\hale_data.csv"

OBESITY_FILE = r"D:\科研小组\数据\数据来源\obesity_data.csv"

INACTIVITY_FILE = r"D:\科研小组\数据\数据来源\insufficient physical activity data.csv"


# ------------------------------------------------------------
# Output directory.
# ------------------------------------------------------------

OUTPUT_DIR = r"D:\科研小组\数据\数据来源\Composite_Health_Index"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Analysis year.
# ------------------------------------------------------------

YEAR = 2021


# ------------------------------------------------------------
# Clip extreme values before normalization.
#
# True：
# Use the 2.5th and 97.5th percentiles as min-max bounds.
# Limit the influence of extreme country values on normalization.
#
# False：
# Use the observed minimum and maximum.
#
# Use True for the primary analysis.
# Use False for the normalization sensitivity analysis.
# ------------------------------------------------------------

USE_ROBUST_BOUNDS = True

LOWER_QUANTILE = 0.025
UPPER_QUANTILE = 0.975


# ============================================================
# 1. Imports
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 2. Read life expectancy
# ============================================================

def load_life_expectancy(path, year):

    """Read World Bank WDI data, skipping four metadata rows before the header."""

    df = pd.read_csv(
        path,
        skiprows=4
    )

    year_col = str(year)

    if year_col not in df.columns:
        raise ValueError(
            f"Life expectancy文件中找不到{year}年数据。"
        )

    result = df[
        [
            "Country Name",
            "Country Code",
            year_col
        ]
    ].copy()

    result.columns = [
        "Country",
        "ISO3",
        "Life_expectancy"
    ]

    result["Life_expectancy"] = pd.to_numeric(
        result["Life_expectancy"],
        errors="coerce"
    )

    # Retain ISO3 country records.
    result = result[
        result["ISO3"].astype(str).str.len() == 3
    ].copy()

    return result


# ============================================================
# 3. Read WHO obesity data
# ============================================================

def load_obesity(path, year):

    df = pd.read_csv(path)

    result = df[
        (df["Location type"] == "Country") &
        (df["Period"] == year) &
        (df["Dim1"] == "Both sexes")
    ].copy()

    result = result[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    result.columns = [
        "Country_obesity",
        "ISO3",
        "Obesity"
    ]

    result["Obesity"] = pd.to_numeric(
        result["Obesity"],
        errors="coerce"
    )

    return result


# ============================================================
# 4. Read WHO physical inactivity data
# ============================================================

def load_inactivity(path, year):

    df = pd.read_csv(path)

    result = df[
        (df["Location type"] == "Country") &
        (df["Period"] == year) &
        (df["Dim1"] == "Both sexes")
    ].copy()

    result = result[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    result.columns = [
        "Country_inactivity",
        "ISO3",
        "Inactivity"
    ]

    result["Inactivity"] = pd.to_numeric(
        result["Inactivity"],
        errors="coerce"
    )

    return result


# ============================================================
# 5. Read and merge data
# ============================================================

print("=" * 70)
print("读取数据")
print("=" * 70)

life = load_life_expectancy(
    LIFE_EXPECTANCY_FILE,
    YEAR
)

obesity = load_obesity(
    OBESITY_FILE,
    YEAR
)

inactivity = load_inactivity(
    INACTIVITY_FILE,
    YEAR
)

df = life.merge(
    obesity,
    on="ISO3",
    how="inner"
)

df = df.merge(
    inactivity,
    on="ISO3",
    how="inner"
)

df = df.dropna(
    subset=[
        "Life_expectancy",
        "Obesity",
        "Inactivity"
    ]
).copy()

df = df[
    [
        "Country",
        "ISO3",
        "Life_expectancy",
        "Inactivity",
        "Obesity"
    ]
].copy()

df = df.sort_values(
    "Country"
).reset_index(drop=True)

print(f"共同完整国家数 N = {len(df)}")


# ============================================================
# 6. Define normalization functions
# ============================================================

def get_bounds(series):

    """Return normalization bounds."""

    if USE_ROBUST_BOUNDS:

        lower = series.quantile(
            LOWER_QUANTILE
        )

        upper = series.quantile(
            UPPER_QUANTILE
        )

    else:

        lower = series.min()
        upper = series.max()

    return lower, upper


def normalize_positive(series):

    """Normalize an indicator for which higher values indicate better health."""

    lower, upper = get_bounds(series)

    normalized = (
        series - lower
    ) / (
        upper - lower
    )

    return normalized.clip(
        0,
        1
    )


def normalize_negative(series):

    """Normalize an indicator for which lower values indicate better health."""

    lower, upper = get_bounds(series)

    normalized = (
        upper - series
    ) / (
        upper - lower
    )

    return normalized.clip(
        0,
        1
    )


# ============================================================
# 7. Normalize the three health indicators
# ============================================================

df["H_LE"] = normalize_positive(
    df["Life_expectancy"]
)

df["H_Inactivity"] = normalize_negative(
    df["Inactivity"]
)

df["H_Obesity"] = normalize_negative(
    df["Obesity"]
)


# ============================================================
# 8. Method 1: equal-weight arithmetic mean
# ============================================================

"""
三个指标权重相同。

优点：
非常透明。

缺点：
允许完全补偿。

例如：
1.0, 1.0, 0.1

仍然可能得到较高平均分。
"""

df["CHI_arithmetic"] = (
    df["H_LE"]
    + df["H_Inactivity"]
    + df["H_Obesity"]
) / 3


# ============================================================
# 9. Method 2: geometric mean
# ============================================================

"""
几何平均：

G = (x1*x2*x3)^(1/3)

问题：
如果某指标刚好为0，
整个指数会直接变成0。

因此加入一个极小值epsilon，
避免数学上的完全归零。
"""

EPSILON = 1e-6

df["CHI_geometric"] = (
    np.maximum(
        df["H_LE"],
        EPSILON
    )
    *
    np.maximum(
        df["H_Inactivity"],
        EPSILON
    )
    *
    np.maximum(
        df["H_Obesity"],
        EPSILON
    )
) ** (1 / 3)


# ============================================================
# 10. Method 3: distance to the ideal
# ============================================================

"""
理想健康状态：

H_LE = 1
H_Inactivity = 1
H_Obesity = 1

欧氏距离：

D = sqrt(
    (1-H_LE)^2
    +(1-H_Inactivity)^2
    +(1-H_Obesity)^2
)

理论最大距离：

sqrt(3)

转为0-1健康指数：

CHI = 1 - D/sqrt(3)

越接近1：
越接近理想健康状态。
"""

distance = np.sqrt(
    (1 - df["H_LE"]) ** 2
    +
    (1 - df["H_Inactivity"]) ** 2
    +
    (1 - df["H_Obesity"]) ** 2
)

df["CHI_distance"] = (
    1
    -
    distance / np.sqrt(3)
)


# ============================================================
# 11. Add 0-100 versions
# ============================================================

df["CHI_arithmetic_100"] = (
    df["CHI_arithmetic"] * 100
)

df["CHI_geometric_100"] = (
    df["CHI_geometric"] * 100
)

df["CHI_distance_100"] = (
    df["CHI_distance"] * 100
)


# ============================================================
# 12. Country rankings
# ============================================================

df["Rank_arithmetic"] = (
    df["CHI_arithmetic"]
    .rank(
        ascending=False,
        method="min"
    )
)

df["Rank_geometric"] = (
    df["CHI_geometric"]
    .rank(
        ascending=False,
        method="min"
    )
)

df["Rank_distance"] = (
    df["CHI_distance"]
    .rank(
        ascending=False,
        method="min"
    )
)


# ============================================================
# 13. Correlations between indices
# ============================================================

index_columns = [
    "CHI_arithmetic",
    "CHI_geometric",
    "CHI_distance"
]

index_corr_pearson = df[
    index_columns
].corr(
    method="pearson"
)

index_corr_spearman = df[
    index_columns
].corr(
    method="spearman"
)


# ============================================================
# 14. Correlations with the three health indicators
# ============================================================

health_columns = [
    "H_LE",
    "H_Inactivity",
    "H_Obesity"
]

correlation_rows = []

for index_name in index_columns:

    for health_name in health_columns:

        r_p, p_p = pearsonr(
            df[index_name],
            df[health_name]
        )

        r_s, p_s = spearmanr(
            df[index_name],
            df[health_name]
        )

        correlation_rows.append({
            "Composite_Index":
                index_name,

            "Health_Dimension":
                health_name,

            "Pearson_r":
                r_p,

            "Pearson_p":
                p_p,

            "Spearman_rho":
                r_s,

            "Spearman_p":
                p_s
        })


health_index_corr = pd.DataFrame(
    correlation_rows
)


# ============================================================
# 15. Descriptive statistics
# ============================================================

summary = df[
    [
        "Life_expectancy",
        "Inactivity",
        "Obesity",
        "H_LE",
        "H_Inactivity",
        "H_Obesity",
        "CHI_arithmetic",
        "CHI_geometric",
        "CHI_distance"
    ]
].describe().T


# ============================================================
# 16. Sensitivity to the lowest-scoring dimension
# ============================================================

"""
这里增加一个非常有用的指标：

Minimum Health Dimension

即三个健康维度中最低的一项。

如果一个综合指数真的强调“全面健康”，
它应该与最差健康维度有较强关系。
"""

df["Minimum_health_dimension"] = df[
    health_columns
].min(
    axis=1
)

shortfall_rows = []

for index_name in index_columns:

    pearson_r, pearson_p = pearsonr(
        df[index_name],
        df["Minimum_health_dimension"]
    )

    spearman_r, spearman_p = spearmanr(
        df[index_name],
        df["Minimum_health_dimension"]
    )

    shortfall_rows.append({
        "Composite_Index":
            index_name,

        "Pearson_with_min_dimension":
            pearson_r,

        "Pearson_p":
            pearson_p,

        "Spearman_with_min_dimension":
            spearman_r,

        "Spearman_p":
            spearman_p
    })


shortfall_df = pd.DataFrame(
    shortfall_rows
)


# ============================================================
# 17. Ranking differences across methods
# ============================================================

df["Rank_range"] = (
    df[
        [
            "Rank_arithmetic",
            "Rank_geometric",
            "Rank_distance"
        ]
    ].max(axis=1)
    -
    df[
        [
            "Rank_arithmetic",
            "Rank_geometric",
            "Rank_distance"
        ]
    ].min(axis=1)
)

rank_difference = df.sort_values(
    "Rank_range",
    ascending=False
)[
    [
        "Country",
        "ISO3",
        "Life_expectancy",
        "Inactivity",
        "Obesity",
        "CHI_arithmetic",
        "CHI_geometric",
        "CHI_distance",
        "Rank_arithmetic",
        "Rank_geometric",
        "Rank_distance",
        "Rank_range"
    ]
]


# ============================================================
# 18. Export CSV files
# ============================================================

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "01_composite_health_indices_by_country.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

index_corr_pearson.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "02_index_Pearson_correlation.csv"
    ),
    encoding="utf-8-sig"
)

index_corr_spearman.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "03_index_Spearman_correlation.csv"
    ),
    encoding="utf-8-sig"
)

health_index_corr.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "04_composite_vs_health_dimensions.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "05_descriptive_statistics.csv"
    ),
    encoding="utf-8-sig"
)

shortfall_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "06_shortfall_sensitivity.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

rank_difference.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "07_country_rank_differences.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 19. Figure 1: compare the three composite health indices
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.scatter(
    df["CHI_arithmetic"],
    df["CHI_geometric"],
    s=25,
    alpha=0.7,
    label="Arithmetic vs geometric"
)

ax.set_xlabel(
    "Arithmetic health index"
)

ax.set_ylabel(
    "Geometric health index"
)

ax.set_title(
    "Comparison of composite health indices"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "08_arithmetic_vs_geometric.svg"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. Figure 2: arithmetic mean versus distance to the ideal
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.scatter(
    df["CHI_arithmetic"],
    df["CHI_distance"],
    s=25,
    alpha=0.7
)

ax.set_xlabel(
    "Arithmetic health index"
)

ax.set_ylabel(
    "Distance-to-ideal health index"
)

ax.set_title(
    "Arithmetic vs distance-to-ideal index"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "09_arithmetic_vs_distance.svg"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. Figure 3: geometric mean versus distance to the ideal
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.scatter(
    df["CHI_geometric"],
    df["CHI_distance"],
    s=25,
    alpha=0.7
)

ax.set_xlabel(
    "Geometric health index"
)

ax.set_ylabel(
    "Distance-to-ideal health index"
)

ax.set_title(
    "Geometric vs distance-to-ideal index"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "10_geometric_vs_distance.svg"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. Figure 4: countries with the largest rank changes
# ============================================================

top_rank_change = rank_difference.head(
    20
).copy()

x = np.arange(
    len(top_rank_change)
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.plot(
    x,
    top_rank_change["Rank_arithmetic"],
    marker="o",
    label="Arithmetic"
)

ax.plot(
    x,
    top_rank_change["Rank_geometric"],
    marker="o",
    label="Geometric"
)

ax.plot(
    x,
    top_rank_change["Rank_distance"],
    marker="o",
    label="Distance"
)

ax.set_xticks(x)

ax.set_xticklabels(
    top_rank_change["ISO3"],
    rotation=45
)

ax.invert_yaxis()

ax.set_ylabel(
    "Country rank"
)

ax.set_xlabel(
    "Country"
)

ax.set_title(
    "Countries most sensitive to aggregation method"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "11_rank_method_sensitivity.svg"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 23. Figure 5: indices versus the lowest-scoring health dimension
# ============================================================

for index_name in index_columns:

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ax.scatter(
        df["Minimum_health_dimension"],
        df[index_name],
        s=25,
        alpha=0.7
    )

    r = pearsonr(
        df["Minimum_health_dimension"],
        df[index_name]
    )[0]

    ax.set_xlabel(
        "Worst-performing health dimension"
    )

    ax.set_ylabel(
        index_name
    )

    ax.set_title(
        f"{index_name}\nr = {r:.3f}"
    )

    fig.tight_layout()

    safe_name = index_name.replace(
        "CHI_",
        ""
    )

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"12_shortfall_{safe_name}.svg"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 24. Generate summary
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "13_composite_health_index_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "三个健康指标综合方法比较\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"分析年份：{YEAR}\n"
    )

    f.write(
        f"共同完整国家数：{len(df)}\n\n"
    )

    f.write(
        "三个指标统一方向：\n"
    )

    f.write(
        "Life expectancy：高 = 健康\n"
    )

    f.write(
        "Inactivity：低 = 健康\n"
    )

    f.write(
        "Obesity：低 = 健康\n\n"
    )

    f.write(
        "--------------------------------------------------\n"
    )

    f.write(
        "1. 三种综合指数相关性（Pearson）\n"
    )

    f.write(
        index_corr_pearson.round(4).to_string()
    )

    f.write(
        "\n\n"
    )

    f.write(
        "--------------------------------------------------\n"
    )

    f.write(
        "2. 三种综合指数与原始健康维度相关性\n"
    )

    f.write(
        health_index_corr.round(4).to_string(
            index=False
        )
    )

    f.write(
        "\n\n"
    )

    f.write(
        "--------------------------------------------------\n"
    )

    f.write(
        "3. 与最差健康维度的相关性\n"
    )

    f.write(
        shortfall_df.round(4).to_string(
            index=False
        )
    )

    f.write(
        "\n\n"
    )

    f.write(
        "解释：\n"
    )

    f.write(
        "Arithmetic：允许较强补偿。\n"
    )

    f.write(
        "Geometric：更强调三个维度均衡，"
        "某个维度较差会显著拉低总体指数。\n"
    )

    f.write(
        "Distance-to-ideal：表示国家距离"
        "“高寿命、低活动不足、低肥胖”"
        "理想健康状态的接近程度。\n\n"
    )

    f.write(
        "建议优先比较Geometric与"
        "Distance-to-ideal方法的稳定性，"
        "Arithmetic作为敏感性参照。\n"
    )


# ============================================================
# 25. Print results
# ============================================================

print()
print("=" * 70)
print("分析完成")
print("=" * 70)

print(
    "\n三种指数Pearson相关性："
)

print(
    index_corr_pearson.round(3)
)

print(
    "\n综合指数与三个健康维度相关性："
)

print(
    health_index_corr[
        [
            "Composite_Index",
            "Health_Dimension",
            "Pearson_r"
        ]
    ].round(3)
)

print(
    "\n与最差健康维度的关系："
)

print(
    shortfall_df[
        [
            "Composite_Index",
            "Pearson_with_min_dimension"
        ]
    ].round(3)
)

print(
    f"\n所有结果已保存到：\n{OUTPUT_DIR}"
)