# -*- coding: utf-8 -*-

"""Validate CPHI based on life expectancy at birth, insufficient physical activity and
obesity. Compare arithmetic, geometric and distance-to-ideal aggregation. Assess
external validity against HALE at birth and premature NCD mortality (ages 30-70). Test
normalization, leave-one-indicator-out and weight sensitivity. Higher CPHI and HALE
indicate better health; higher premature NCD mortality indicates poorer health.
"""

# ============================================================
# 0. Configuration
# ============================================================

import os

# Three source health indicators.
LIFE_EXPECTANCY_FILE = r"D:\科研小组\数据\数据来源\hale_data.csv"

OBESITY_FILE = r"D:\科研小组\数据\数据来源\obesity_data.csv"

INACTIVITY_FILE = r"D:\科研小组\数据\数据来源\insufficient physical activity data.csv"


# External validation data.
HALE_VALIDATION_FILE = r"D:\科研小组\数据\数据来源\Healthy life expectancy (HALE) data.csv"

NCD_MORTALITY_FILE = r"D:\科研小组\数据\数据来源\Dying between the exact ages 30 and 70 years from cardiovascular diseases, cancer, diabetes, or chronic respiratory diseases, probability data.csv"


# Output directory.
OUTPUT_DIR = r"D:\科研小组\数据\数据来源\CPHI_validation"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Analysis year.
YEAR = 2021


# Normalization for the primary analysis.
# True: use the 2.5th-97.5th percentiles as bounds.
# False: use observed min-max bounds.
USE_ROBUST_BOUNDS = True

LOWER_QUANTILE = 0.025
UPPER_QUANTILE = 0.975


# Avoid zeros in the geometric mean.
EPSILON = 1e-6


# ============================================================
# 1. Imports
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 2. Data readers
# ============================================================

def load_life_expectancy(path, year):

    df = pd.read_csv(
        path,
        skiprows=4
    )

    year_col = str(year)

    if year_col not in df.columns:
        raise ValueError(
            f"Life expectancy文件中没有{year}年。"
        )

    df = df[
        [
            "Country Name",
            "Country Code",
            year_col
        ]
    ].copy()

    df.columns = [
        "Country",
        "ISO3",
        "Life_expectancy"
    ]

    df["Life_expectancy"] = pd.to_numeric(
        df["Life_expectancy"],
        errors="coerce"
    )

    df = df[
        df["ISO3"].astype(str).str.len() == 3
    ]

    return df


def load_obesity(path, year):

    df = pd.read_csv(path)

    df = df[
        (df["Location type"] == "Country")
        &
        (df["Period"] == year)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    df = df[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    df.columns = [
        "Country_obesity",
        "ISO3",
        "Obesity"
    ]

    df["Obesity"] = pd.to_numeric(
        df["Obesity"],
        errors="coerce"
    )

    return df


def load_inactivity(path, year):

    df = pd.read_csv(path)

    df = df[
        (df["Location type"] == "Country")
        &
        (df["Period"] == year)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    df = df[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    df.columns = [
        "Country_inactivity",
        "ISO3",
        "Inactivity"
    ]

    df["Inactivity"] = pd.to_numeric(
        df["Inactivity"],
        errors="coerce"
    )

    return df


def load_hale_validation(path, year):

    df = pd.read_csv(path)

    # Select the required HALE measure explicitly.
    # The file contains HALE at birth and HALE at age 60.
    df = df[
        (df["IndicatorCode"] == "WHOSIS_000002")
        &
        (df["Indicator"] ==
         "Healthy life expectancy (HALE) at birth (years)")
        &
        (df["Location type"] == "Country")
        &
        (df["Period"] == year)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    df = df[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    df.columns = [
        "Country_HALE",
        "ISO3",
        "HALE"
    ]

    df["HALE"] = pd.to_numeric(
        df["HALE"],
        errors="coerce"
    )

    return df


def load_ncd_mortality(path, year):

    df = pd.read_csv(path)

    df = df[
        (df["IndicatorCode"] == "NCDMORT3070")
        &
        (df["Location type"] == "Country")
        &
        (df["Period"] == year)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    df = df[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ]

    df.columns = [
        "Country_NCD",
        "ISO3",
        "Premature_NCD_mortality"
    ]

    df["Premature_NCD_mortality"] = pd.to_numeric(
        df["Premature_NCD_mortality"],
        errors="coerce"
    )

    return df


# ============================================================
# 3. Read data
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

hale = load_hale_validation(
    HALE_VALIDATION_FILE,
    YEAR
)

ncd = load_ncd_mortality(
    NCD_MORTALITY_FILE,
    YEAR
)


# ============================================================
# 4. Merge the three CPHI components
# ============================================================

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
]

print(
    f"CPHI共同完整国家数 N = {len(df)}"
)


# ============================================================
# 5. Normalization functions
# ============================================================

def normalize_positive(
    series,
    robust=True
):

    if robust:

        lower = series.quantile(
            LOWER_QUANTILE
        )

        upper = series.quantile(
            UPPER_QUANTILE
        )

    else:

        lower = series.min()
        upper = series.max()

    x = (
        series - lower
    ) / (
        upper - lower
    )

    return x.clip(
        0,
        1
    )


def normalize_negative(
    series,
    robust=True
):

    if robust:

        lower = series.quantile(
            LOWER_QUANTILE
        )

        upper = series.quantile(
            UPPER_QUANTILE
        )

    else:

        lower = series.min()
        upper = series.max()

    x = (
        upper - series
    ) / (
        upper - lower
    )

    return x.clip(
        0,
        1
    )


# ============================================================
# 6. Orient indicators towards better health
# ============================================================

df["H_LE"] = normalize_positive(
    df["Life_expectancy"],
    USE_ROBUST_BOUNDS
)

df["H_Inactivity"] = normalize_negative(
    df["Inactivity"],
    USE_ROBUST_BOUNDS
)

df["H_Obesity"] = normalize_negative(
    df["Obesity"],
    USE_ROBUST_BOUNDS
)


# ============================================================
# 7. Composite index functions
# ============================================================

def arithmetic_index(
    data,
    cols,
    weights=None
):

    if weights is None:

        weights = np.ones(
            len(cols)
        ) / len(cols)

    values = data[cols].values

    return np.average(
        values,
        axis=1,
        weights=weights
    )


def geometric_index(
    data,
    cols,
    weights=None
):

    if weights is None:

        weights = np.ones(
            len(cols)
        ) / len(cols)

    values = np.maximum(
        data[cols].values,
        EPSILON
    )

    log_score = np.sum(
        weights
        *
        np.log(values),
        axis=1
    )

    return np.exp(
        log_score
    )


def distance_index(
    data,
    cols,
    weights=None
):

    if weights is None:

        weights = np.ones(
            len(cols)
        ) / len(cols)

    values = data[cols].values

    weights = np.array(
        weights
    )

    numerator = np.sqrt(
        np.sum(
            (
                weights
                *
                (1 - values)
            ) ** 2,
            axis=1
        )
    )

    denominator = np.sqrt(
        np.sum(
            weights ** 2
        )
    )

    return (
        1
        -
        numerator / denominator
    )


# ============================================================
# 8. Primary CPHI
# ============================================================

HEALTH_COLS = [
    "H_LE",
    "H_Inactivity",
    "H_Obesity"
]

EQUAL_WEIGHTS = [
    1/3,
    1/3,
    1/3
]

df["CPHI_arithmetic"] = arithmetic_index(
    df,
    HEALTH_COLS,
    EQUAL_WEIGHTS
)

df["CPHI_geometric"] = geometric_index(
    df,
    HEALTH_COLS,
    EQUAL_WEIGHTS
)

df["CPHI_distance"] = distance_index(
    df,
    HEALTH_COLS,
    EQUAL_WEIGHTS
)


# ============================================================
# 9. Merge external validation indicators
# ============================================================

validation = df.merge(
    hale,
    on="ISO3",
    how="left"
)

validation = validation.merge(
    ncd,
    on="ISO3",
    how="left"
)

print(
    "HALE可匹配国家数 =",
    validation["HALE"].notna().sum()
)

print(
    "NCD mortality可匹配国家数 =",
    validation[
        "Premature_NCD_mortality"
    ].notna().sum()
)


# ============================================================
# 10. External validity
# ============================================================

CPHI_COLS = [
    "CPHI_arithmetic",
    "CPHI_geometric",
    "CPHI_distance"
]

external_rows = []

for cphi in CPHI_COLS:

    # HALE
    tmp = validation[
        [
            cphi,
            "HALE"
        ]
    ].dropna()

    r, p = pearsonr(
        tmp[cphi],
        tmp["HALE"]
    )

    rho, sp = spearmanr(
        tmp[cphi],
        tmp["HALE"]
    )

    external_rows.append({
        "CPHI":
            cphi,

        "External_indicator":
            "HALE",

        "N":
            len(tmp),

        "Expected_direction":
            "Positive",

        "Pearson_r":
            r,

        "Pearson_p":
            p,

        "Spearman_rho":
            rho,

        "Spearman_p":
            sp
    })


    # NCD mortality
    tmp = validation[
        [
            cphi,
            "Premature_NCD_mortality"
        ]
    ].dropna()

    r, p = pearsonr(
        tmp[cphi],
        tmp[
            "Premature_NCD_mortality"
        ]
    )

    rho, sp = spearmanr(
        tmp[cphi],
        tmp[
            "Premature_NCD_mortality"
        ]
    )

    external_rows.append({
        "CPHI":
            cphi,

        "External_indicator":
            "Premature_NCD_mortality",

        "N":
            len(tmp),

        "Expected_direction":
            "Negative",

        "Pearson_r":
            r,

        "Pearson_p":
            p,

        "Spearman_rho":
            rho,

        "Spearman_p":
            sp
    })


external_validity = pd.DataFrame(
    external_rows
)


# ============================================================
# 11. Normalization sensitivity
# ============================================================

df_sensitivity = df[
    [
        "Country",
        "ISO3",
        "Life_expectancy",
        "Inactivity",
        "Obesity"
    ]
].copy()


# Observed min-max version.
df_sensitivity[
    "H_LE_minmax"
] = normalize_positive(
    df_sensitivity[
        "Life_expectancy"
    ],
    robust=False
)

df_sensitivity[
    "H_Inactivity_minmax"
] = normalize_negative(
    df_sensitivity[
        "Inactivity"
    ],
    robust=False
)

df_sensitivity[
    "H_Obesity_minmax"
] = normalize_negative(
    df_sensitivity[
        "Obesity"
    ],
    robust=False
)

MINMAX_COLS = [
    "H_LE_minmax",
    "H_Inactivity_minmax",
    "H_Obesity_minmax"
]

df_sensitivity[
    "CPHI_distance_minmax"
] = distance_index(
    df_sensitivity,
    MINMAX_COLS,
    EQUAL_WEIGHTS
)


tmp = df[
    [
        "ISO3",
        "CPHI_distance"
    ]
].merge(
    df_sensitivity[
        [
            "ISO3",
            "CPHI_distance_minmax"
        ]
    ],
    on="ISO3"
)

normalization_pearson = pearsonr(
    tmp["CPHI_distance"],
    tmp["CPHI_distance_minmax"]
)

normalization_spearman = spearmanr(
    tmp["CPHI_distance"],
    tmp["CPHI_distance_minmax"]
)


# ============================================================
# 12. Leave-one-indicator-out
# ============================================================

leave_out_configs = {

    "Without_LE":
        [
            "H_Inactivity",
            "H_Obesity"
        ],

    "Without_Inactivity":
        [
            "H_LE",
            "H_Obesity"
        ],

    "Without_Obesity":
        [
            "H_LE",
            "H_Inactivity"
        ]
}

leave_out_rows = []

for name, cols in leave_out_configs.items():

    score = distance_index(
        df,
        cols
    )

    rho, p = spearmanr(
        df["CPHI_distance"],
        score
    )

    r, pp = pearsonr(
        df["CPHI_distance"],
        score
    )

    leave_out_rows.append({
        "Model":
            name,

        "Pearson_r_with_full_CPHI":
            r,

        "Pearson_p":
            pp,

        "Spearman_rho_with_full_CPHI":
            rho,

        "Spearman_p":
            p
    })

leave_out_df = pd.DataFrame(
    leave_out_rows
)


# ============================================================
# 13. Weight sensitivity
# ============================================================

weight_configs = {

    "Equal_1_3_1_3_1_3":
        [
            1/3,
            1/3,
            1/3
        ],

    "LE_0.50":
        [
            0.50,
            0.25,
            0.25
        ],

    "Inactivity_0.50":
        [
            0.25,
            0.50,
            0.25
        ],

    "Obesity_0.50":
        [
            0.25,
            0.25,
            0.50
        ]
}

weight_rows = []

for name, weights in weight_configs.items():

    score = distance_index(
        df,
        HEALTH_COLS,
        weights
    )

    r, pp = pearsonr(
        df["CPHI_distance"],
        score
    )

    rho, sp = spearmanr(
        df["CPHI_distance"],
        score
    )

    weight_rows.append({
        "Weighting_scheme":
            name,

        "LE_weight":
            weights[0],

        "Inactivity_weight":
            weights[1],

        "Obesity_weight":
            weights[2],

        "Pearson_r_with_equal_weight":
            r,

        "Pearson_p":
            pp,

        "Spearman_rho_with_equal_weight":
            rho,

        "Spearman_p":
            sp
    })

weight_sensitivity = pd.DataFrame(
    weight_rows
)


# ============================================================
# 14. Rankings
# ============================================================

validation[
    "CPHI_distance_rank"
] = validation[
    "CPHI_distance"
].rank(
    ascending=False,
    method="min"
)


# ============================================================
# 15. Export CSV files
# ============================================================

validation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "01_CPHI_country_data_with_validation.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

external_validity.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "02_external_validity.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

leave_out_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "03_leave_one_indicator_out.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

weight_sensitivity.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "04_weight_sensitivity.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

df_sensitivity.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "05_normalization_sensitivity_country_data.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 16. External validation figures
# ============================================================

plot_configs = [

    (
        "HALE",
        "Healthy life expectancy (years)"
    ),

    (
        "Premature_NCD_mortality",
        "Premature NCD mortality probability (%)"
    )
]

for external_col, ylabel in plot_configs:

    for cphi in CPHI_COLS:

        tmp = validation[
            [
                cphi,
                external_col
            ]
        ].dropna()

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ax.scatter(
            tmp[cphi],
            tmp[external_col],
            s=24,
            alpha=0.7
        )

        r, p = pearsonr(
            tmp[cphi],
            tmp[external_col]
        )

        ax.set_xlabel(
            cphi.replace(
                "_",
                " "
            )
        )

        ax.set_ylabel(
            ylabel
        )

        ax.text(
            0.04,
            0.96,
            f"r = {r:.3f}\nN = {len(tmp)}",
            transform=ax.transAxes,
            va="top"
        )

        fig.tight_layout()

        filename = (
            f"06_{cphi}_{external_col}.svg"
        )

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                filename
            ),
            bbox_inches="tight"
        )

        plt.close(fig)


# ============================================================
# 17. Validation report
# ============================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "07_CPHI_validation_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "CPHI 完整验证报告\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"分析年份：{YEAR}\n"
    )

    f.write(
        f"CPHI共同完整国家：{len(df)}\n"
    )

    f.write(
        "HALE匹配国家："
        f"{validation['HALE'].notna().sum()}\n"
    )

    f.write(
        "NCD mortality匹配国家："
        f"{validation['Premature_NCD_mortality'].notna().sum()}\n\n"
    )


    f.write(
        "1. 外部效度\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    f.write(
        external_validity.round(
            4
        ).to_string(
            index=False
        )
    )

    f.write(
        "\n\n"
    )


    f.write(
        "2. Normalization sensitivity\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    f.write(
        "Robust percentile normalization vs actual min-max\n"
    )

    f.write(
        f"Pearson r = {normalization_pearson.statistic:.4f}, "
        f"p = {normalization_pearson.pvalue:.4g}\n"
    )

    f.write(
        f"Spearman rho = {normalization_spearman.statistic:.4f}, "
        f"p = {normalization_spearman.pvalue:.4g}\n\n"
    )


    f.write(
        "3. Leave-one-indicator-out\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    f.write(
        leave_out_df.round(
            4
        ).to_string(
            index=False
        )
    )

    f.write(
        "\n\n"
    )


    f.write(
        "4. Weight sensitivity\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    f.write(
        weight_sensitivity.round(
            4
        ).to_string(
            index=False
        )
    )

    f.write(
        "\n\n"
    )


    f.write(
        "解释原则：\n"
    )

    f.write(
        "HALE：CPHI越高，HALE理论上应越高。\n"
    )

    f.write(
        "Premature NCD mortality：CPHI越高，"
        "过早NCD死亡概率理论上应越低。\n"
    )

    f.write(
        "Normalization sensitivity："
        "不同归一化策略下Spearman相关越接近1，"
        "国家排序越稳定。\n"
    )

    f.write(
        "Leave-one-out："
        "删除任一组成指标后仍与完整指数高度一致，"
        "说明CPHI不是完全由单一变量决定。\n"
    )

    f.write(
        "Weight sensitivity："
        "改变单一指标权重后结果仍高度一致，"
        "说明等权假设不是结果的唯一来源。\n"
    )


# ============================================================
# 18. Print results
# ============================================================

print()
print("=" * 70)
print("外部效度")
print("=" * 70)

print(
    external_validity.round(3).to_string(
        index=False
    )
)


print()
print("=" * 70)
print("Normalization sensitivity")
print("=" * 70)

print(
    "Pearson:",
    round(
        normalization_pearson.statistic,
        3
    )
)

print(
    "Spearman:",
    round(
        normalization_spearman.statistic,
        3
    )
)


print()
print("=" * 70)
print("Leave-one-indicator-out")
print("=" * 70)

print(
    leave_out_df.round(3).to_string(
        index=False
    )
)


print()
print("=" * 70)
print("Weight sensitivity")
print("=" * 70)

print(
    weight_sensitivity.round(3).to_string(
        index=False
    )
)


print()
print(
    "全部结果已保存至："
)

print(
    OUTPUT_DIR
)