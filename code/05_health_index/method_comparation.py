# -*- coding: utf-8 -*-

"""
Compare alternative Composite Population Health Index (CPHI) methods

Methods:
1. Arithmetic mean
2. Generalized mean p=0.75
3. Generalized mean p=0.50
4. Generalized mean p=0.25
5. Geometric mean
6. Distance-to-ideal

Evaluation:
- External validity with HALE
- External validity with premature NCD mortality
- GAM R² / 5-fold CV-R²
- Normalization robustness
- Leave-one-out robustness
- Overall comparison table

Higher CPHI = better health
"""

# ============================================================
# 0. PATHS
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from pygam import LinearGAM, s


PATH_HEALTH = (
    r"D:\科研小组\数据\数据来源\Composite_Health_Index"
    r"\01_composite_health_indices_by_country.csv"
)

PATH_HALE = (
    r"D:\科研小组\数据\数据来源"
    r"\Healthy life expectancy (HALE) data.csv"
)

PATH_NCD = (
    r"D:\科研小组\数据\数据来源"
    r"\Dying between the exact ages 30 and 70 years from cardiovascular diseases, "
    r"cancer, diabetes, or chronic respiratory diseases, probability data.csv"
)

PATH_ACCESS = (
    r"D:\科研小组\数据\数据来源"
    r"\global_national_accessibility_combined(no grass).csv"
)

PATH_GDP = (
    r"D:\科研小组\数据\数据来源"
    r"\GDP 数据(OSM).csv"
)

PATH_URBAN = (
    r"D:\科研小组\数据\数据来源"
    r"\2022年城市化率.csv"
)

PATH_MOTOR = (
    r"D:\科研小组\数据\数据来源"
    r"\2022年人均机动车拥有量.csv"
)

OUTPUT_DIR = (
    r"D:\科研小组\数据\数据来源"
    r"\CPHI_method_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

YEAR = 2021
DEV_YEAR = 2022
CV_FOLDS = 5
RANDOM_STATE = 42
EPS = 1e-6

ACCESS_WEIGHTS = {
    "High_Intensity_Sports": 0.337002,
    "Medium_Intensity_Sports": 0.333600,
    "Low_Intensity_Sports": 0.329398
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
    "font.size": 10
})


# ============================================================
# 1. HELPERS
# ============================================================

NAME_MAP = {
    "Bahamas, The": "Bahamas",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Czech Republic": "Czechia",
    "Iran, Islamic Rep.": "Iran",
    "Korea, Rep.": "Republic of Korea",
    "Lao PDR": "Lao People's Democratic Republic",
    "Russian Federation": "Russia",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "United States of America": "United States",
    "Viet Nam": "Vietnam"
}


def read_csv(path, **kwargs):
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path, **kwargs)


def country(x):
    if pd.isna(x):
        return np.nan
    x = re.sub(r"\s+", " ", str(x).strip().replace("_", " "))
    return NAME_MAP.get(x, x)


def numeric(x):
    return pd.to_numeric(
        x.astype(str)
         .str.replace(",", "", regex=False)
         .str.replace("%", "", regex=False)
         .str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce"
    )


def find_col(df, words):
    for c in df.columns:
        t = str(c).lower()
        if any(w.lower() in t for w in words):
            return c
    return None


# ============================================================
# 2. NORMALIZATION
# ============================================================

def norm_pos(x, robust=True):
    x = pd.Series(x).astype(float)

    if robust:
        lo, hi = x.quantile([0.025, 0.975])
    else:
        lo, hi = x.min(), x.max()

    return ((x - lo) / (hi - lo)).clip(0, 1)


def norm_neg(x, robust=True):
    x = pd.Series(x).astype(float)

    if robust:
        lo, hi = x.quantile([0.025, 0.975])
    else:
        lo, hi = x.min(), x.max()

    return ((hi - x) / (hi - lo)).clip(0, 1)


# ============================================================
# 3. COMPOSITE METHODS
# ============================================================

def arithmetic(H):
    return H.mean(axis=1)


def generalized_mean(H, p):
    H = np.maximum(H, EPS)

    if abs(p) < 1e-10:
        return np.exp(np.mean(np.log(H), axis=1))

    return (
        np.mean(H ** p, axis=1)
    ) ** (1 / p)


def geometric(H):
    H = np.maximum(H, EPS)
    return np.exp(np.mean(np.log(H), axis=1))


def distance_to_ideal(H):
    return 1 - np.sqrt(
        np.mean((1 - H) ** 2, axis=1)
    )


METHODS = {
    "Arithmetic": lambda H: arithmetic(H),
    "GM_p075": lambda H: generalized_mean(H, 0.75),
    "GM_p050": lambda H: generalized_mean(H, 0.50),
    "GM_p025": lambda H: generalized_mean(H, 0.25),
    "Geometric": lambda H: geometric(H),
    "Distance": lambda H: distance_to_ideal(H)
}


# ============================================================
# 4. LOAD HEALTH DATA
# ============================================================

def load_health():

    df = read_csv(PATH_HEALTH)

    needed = [
        "Country",
        "ISO3",
        "Life_expectancy",
        "Inactivity",
        "Obesity"
    ]

    df = df[needed].copy()

    df["Country"] = df["Country"].apply(country)

    for c in [
        "Life_expectancy",
        "Inactivity",
        "Obesity"
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(
        subset=[
            "Life_expectancy",
            "Inactivity",
            "Obesity"
        ]
    )

    return df


# ============================================================
# 5. CREATE ALL CPHIs
# ============================================================

def create_indices(df, robust=True):

    out = df.copy()

    out["H_LE"] = norm_pos(
        out["Life_expectancy"],
        robust=robust
    )

    out["H_Inactivity"] = norm_neg(
        out["Inactivity"],
        robust=robust
    )

    out["H_Obesity"] = norm_neg(
        out["Obesity"],
        robust=robust
    )

    H = out[
        ["H_LE", "H_Inactivity", "H_Obesity"]
    ].to_numpy(float)

    for name, func in METHODS.items():
        out[name] = func(H) * 100

    return out


# ============================================================
# 6. EXTERNAL VALIDATION DATA
# ============================================================

def load_hale():

    df = read_csv(PATH_HALE)

    df = df[
        (df["Indicator"] ==
         "Healthy life expectancy (HALE) at birth (years)")
        &
        (df["Location type"] == "Country")
        &
        (df["Period"] == YEAR)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    out = df[
        ["SpatialDimValueCode", "FactValueNumeric"]
    ]

    out.columns = ["ISO3", "HALE"]

    out["HALE"] = pd.to_numeric(
        out["HALE"],
        errors="coerce"
    )

    return out


def load_ncd():

    df = read_csv(PATH_NCD)

    df = df[
        (df["Location type"] == "Country")
        &
        (df["Period"] == YEAR)
        &
        (df["Dim1"] == "Both sexes")
    ].copy()

    out = df[
        ["SpatialDimValueCode", "FactValueNumeric"]
    ]

    out.columns = [
        "ISO3",
        "Premature_NCD_mortality"
    ]

    out[
        "Premature_NCD_mortality"
    ] = pd.to_numeric(
        out["Premature_NCD_mortality"],
        errors="coerce"
    )

    return out


# ============================================================
# 7. ACCESSIBILITY
# ============================================================

def load_access():

    df = read_csv(PATH_ACCESS)

    country_col = find_col(df, ["country"])
    type_col = find_col(df, ["facility_type", "type"])
    value_col = find_col(
        df,
        ["national_weighted_access", "value"]
    )

    x = df[
        [country_col, type_col, value_col]
    ].copy()

    x.columns = ["Country", "Type", "Value"]

    x["Country"] = x["Country"].apply(country)

    x["Value"] = pd.to_numeric(
        x["Value"],
        errors="coerce"
    )

    mapping = {
        "Formal Sports Facilities":
            "High_Intensity_Sports",

        "Sports Grounds & Fields":
            "Medium_Intensity_Sports",

        "Public Open Exercise Space":
            "Low_Intensity_Sports",

        "High_Intensity_Sports_accessibility":
            "High_Intensity_Sports",

        "Medium_Intensity_Sports_accessibility":
            "Medium_Intensity_Sports",

        "Low_Intensity_Sports_accessibility":
            "Low_Intensity_Sports"
    }

    x["Type"] = x["Type"].replace(mapping)

    wide = x.pivot_table(
        index="Country",
        columns="Type",
        values="Value",
        aggfunc="mean"
    ).reset_index()

    wide.columns.name = None

    for col in ACCESS_WEIGHTS:

        z = np.log1p(
            pd.to_numeric(
                wide[col],
                errors="coerce"
            )
        )

        wide[col + "_Z"] = (
            z - z.mean()
        ) / z.std(ddof=0)

    wide["Composite_Accessibility"] = sum(
        w * wide[c + "_Z"]
        for c, w in ACCESS_WEIGHTS.items()
    )

    return wide[
        ["Country", "Composite_Accessibility"]
    ]


# ============================================================
# 8. DEVELOPMENT-PC1
# ============================================================

def load_development():

    # GDP
    gdp = read_csv(PATH_GDP, skiprows=4)

    gdp = gdp[
        ["Country Name", "Country Code", str(DEV_YEAR)]
    ].copy()

    gdp.columns = [
        "Country",
        "ISO3",
        "GDP"
    ]

    gdp["Country"] = gdp["Country"].apply(country)
    gdp["GDP"] = pd.to_numeric(
        gdp["GDP"],
        errors="coerce"
    )

    # Urban
    u = read_csv(PATH_URBAN)

    uc = find_col(
        u,
        ["country", "location", "area", "entity"]
    ) or u.columns[0]

    uv = find_col(
        u,
        ["urban", "rate", "value", "percent"]
    )

    u = u[[uc, uv]].copy()
    u.columns = ["Country", "Urbanization"]

    u["Country"] = u["Country"].apply(country)
    u["Urbanization"] = numeric(
        u["Urbanization"]
    )

    # Motor
    m = read_csv(PATH_MOTOR)

    mc = (
        "Country_EN"
        if "Country_EN" in m.columns
        else m.columns[0]
    )

    mv = (
        "Vehicles per 1,000 people"
        if "Vehicles per 1,000 people" in m.columns
        else find_col(m, ["vehicle", "motor"])
    )

    m = m[[mc, mv]].copy()
    m.columns = ["Country", "Motorization"]

    m["Country"] = m["Country"].apply(country)
    m["Motorization"] = numeric(
        m["Motorization"]
    )

    dev = gdp.merge(
        u,
        on="Country",
        how="left"
    ).merge(
        m,
        on="Country",
        how="left"
    )

    dev["Log_GDP"] = np.log(
        dev["GDP"].where(
            dev["GDP"] > 0
        )
    )

    vars_ = [
        "Log_GDP",
        "Urbanization",
        "Motorization"
    ]

    ok = dev[vars_].notna().all(axis=1)

    Z = StandardScaler().fit_transform(
        dev.loc[ok, vars_]
    )

    pca = PCA().fit(Z)

    scores = pca.transform(Z)[:, 0]
    loadings = pca.components_[0].copy()

    if loadings[0] < 0:
        scores *= -1
        loadings *= -1

    dev["Development_PC1"] = np.nan

    dev.loc[
        ok,
        "Development_PC1"
    ] = scores

    return dev[
        [
            "Country",
            "ISO3",
            "Development_PC1"
        ]
    ]


# ============================================================
# 9. GAM
# ============================================================

def fit_gam(x, d, y):

    X = np.column_stack([x, d])

    return LinearGAM(
        s(0, n_splines=8)
        +
        s(1, n_splines=8),
        lam=5,
        max_iter=300
    ).fit(X, y)


def gam_stats(data, outcome):

    tmp = data[
        [
            outcome,
            "Composite_Accessibility",
            "Development_PC1"
        ]
    ].dropna()

    y = tmp[outcome].to_numpy(float)

    x = tmp[
        "Composite_Accessibility"
    ].to_numpy(float)

    d = tmp[
        "Development_PC1"
    ].to_numpy(float)

    X = np.column_stack([x, d])

    gam = fit_gam(x, d, y)

    pred = gam.predict(X)

    r2 = r2_score(y, pred)

    cv_pred = np.full(
        len(y),
        np.nan
    )

    kf = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for tr, te in kf.split(X):

        g = fit_gam(
            x[tr],
            d[tr],
            y[tr]
        )

        cv_pred[te] = g.predict(
            X[te]
        )

    cv_r2 = r2_score(
        y,
        cv_pred
    )

    return len(y), r2, cv_r2


# ============================================================
# 10. EXTERNAL VALIDITY
# ============================================================

def external_validity(data, method):

    rows = []

    for external, expected in [
        ("HALE", "positive"),
        ("Premature_NCD_mortality", "negative")
    ]:

        tmp = data[
            [method, external]
        ].dropna()

        pr = pearsonr(
            tmp[method],
            tmp[external]
        )

        sp = spearmanr(
            tmp[method],
            tmp[external]
        )

        rows.append({
            "Method": method,
            "External": external,
            "N": len(tmp),
            "Expected": expected,
            "Pearson_r": pr.statistic,
            "Pearson_p": pr.pvalue,
            "Spearman_rho": sp.statistic,
            "Spearman_p": sp.pvalue
        })

    return rows


# ============================================================
# 11. NORMALIZATION SENSITIVITY
# ============================================================

def normalization_sensitivity(
    robust_df,
    minmax_df,
    method
):

    tmp = robust_df[
        ["ISO3", method]
    ].merge(
        minmax_df[
            ["ISO3", method]
        ],
        on="ISO3",
        suffixes=("_robust", "_minmax")
    )

    rho = spearmanr(
        tmp[method + "_robust"],
        tmp[method + "_minmax"]
    ).statistic

    return rho


# ============================================================
# 12. LEAVE-ONE-OUT
# ============================================================

def leave_one_out(df, method):

    full = df[method].to_numpy(float)

    configs = {
        "Without_LE": [
            "H_Inactivity",
            "H_Obesity"
        ],
        "Without_Inactivity": [
            "H_LE",
            "H_Obesity"
        ],
        "Without_Obesity": [
            "H_LE",
            "H_Inactivity"
        ]
    }

    values = []

    for name, cols in configs.items():

        H = df[cols].to_numpy(float)

        if method == "Arithmetic":
            score = arithmetic(H)

        elif method == "GM_p075":
            score = generalized_mean(H, 0.75)

        elif method == "GM_p050":
            score = generalized_mean(H, 0.50)

        elif method == "GM_p025":
            score = generalized_mean(H, 0.25)

        elif method == "Geometric":
            score = geometric(H)

        elif method == "Distance":
            score = distance_to_ideal(H)

        rho = spearmanr(
            full,
            score * 100
        ).statistic

        values.append(rho)

    return (
        np.mean(values),
        np.min(values)
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CPHI METHOD COMPARISON")
    print("=" * 70)

    raw = load_health()

    robust = create_indices(
        raw,
        robust=True
    )

    minmax = create_indices(
        raw,
        robust=False
    )

    hale = load_hale()
    ncd = load_ncd()
    access = load_access()
    dev = load_development()

    data = (
        robust
        .merge(hale, on="ISO3", how="left")
        .merge(ncd, on="ISO3", how="left")
        .merge(access, on="Country", how="left")
        .merge(
            dev[
                ["ISO3", "Development_PC1"]
            ],
            on="ISO3",
            how="left"
        )
    )
    print("\n===== SANITY CHECK =====")

    check_cols = [
        "Life_expectancy",
        "Inactivity",
        "Obesity",
        "Arithmetic",
        "Distance",
        "HALE",
        "Premature_NCD_mortality"
    ]

    print(
        data[check_cols]
        .corr(method="spearman")
        .round(3)
    )
    # ------------------------------------
    # External validity
    # ------------------------------------

    external_rows = []

    for method in METHODS:
        external_rows += external_validity(
            data,
            method
        )

    external_df = pd.DataFrame(
        external_rows
    )

    external_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "01_external_validity.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------
    # GAM + robustness
    # ------------------------------------

    rows = []

    for method in METHODS:

        N, r2, cv_r2 = gam_stats(
            data,
            method
        )

        norm_rho = (
            normalization_sensitivity(
                robust,
                minmax,
                method
            )
        )

        loo_mean, loo_min = (
            leave_one_out(
                robust,
                method
            )
        )

        ev = external_df[
            external_df["Method"] == method
        ]

        hale_row = ev[
            ev["External"] == "HALE"
        ].iloc[0]

        ncd_row = ev[
            ev["External"] ==
            "Premature_NCD_mortality"
        ].iloc[0]

        rows.append({
            "Method": method,

            "N_GAM": N,

            "HALE_Pearson":
                hale_row["Pearson_r"],

            "HALE_Spearman":
                hale_row["Spearman_rho"],

            "NCD_Pearson":
                ncd_row["Pearson_r"],

            "NCD_Spearman":
                ncd_row["Spearman_rho"],

            "GAM_R2":
                r2,

            "GAM_CV_R2":
                cv_r2,

            "Normalization_rho":
                norm_rho,

            "LOO_mean_rho":
                loo_mean,

            "LOO_min_rho":
                loo_min
        })

    result = pd.DataFrame(rows)

    # ------------------------------------
    # Overall balanced score
    # NOT used as sole scientific criterion
    # ------------------------------------

    def scale01(x):
        x = np.asarray(x, float)

        if np.nanmax(x) == np.nanmin(x):
            return np.ones_like(x)

        return (
            x - np.nanmin(x)
        ) / (
            np.nanmax(x)
            -
            np.nanmin(x)
        )

    result["Validity_score"] = np.mean(
        np.column_stack([
            scale01(
                result["HALE_Spearman"]
            ),

            scale01(
                -result["NCD_Spearman"]
            )
        ]),
        axis=1
    )

    result["Robustness_score"] = np.mean(
        np.column_stack([
            scale01(
                result["Normalization_rho"]
            ),

            scale01(
                result["LOO_mean_rho"]
            ),

            scale01(
                result["LOO_min_rho"]
            )
        ]),
        axis=1
    )

    result["Predictive_score"] = scale01(
        result["GAM_CV_R2"]
    )

    # balanced, not R²-dominated
    result["Overall_score"] = (
        0.40 * result["Validity_score"]
        +
        0.35 * result["Robustness_score"]
        +
        0.25 * result["Predictive_score"]
    )

    result = result.sort_values(
        "Overall_score",
        ascending=False
    )

    result.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "02_CPHI_method_comparison.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------
    # Save all country indices
    # ------------------------------------

    keep = [
        "Country",
        "ISO3",
        "Life_expectancy",
        "Inactivity",
        "Obesity"
    ] + list(METHODS.keys())

    robust[keep].to_csv(
        os.path.join(
            OUTPUT_DIR,
            "03_all_CPHI_methods_by_country.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------
    # SVG 1: External validity
    # ------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.1, 4.5)
    )

    x = np.arange(len(result))

    w = 0.34

    ax.bar(
        x - w/2,
        result["HALE_Spearman"],
        width=w,
        label="HALE"
    )

    ax.bar(
        x + w/2,
        -result["NCD_Spearman"],
        width=w,
        label="Premature NCD mortality (reversed)"
    )

    ax.set_xticks(
        x,
        result["Method"],
        rotation=25,
        ha="right"
    )

    ax.set_ylabel(
        "External validity (Spearman)"
    )

    ax.legend(
        frameon=False
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "04_external_validity.svg"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)

    # ------------------------------------
    # SVG 2: GAM performance
    # ------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.1, 4.5)
    )

    x = np.arange(len(result))

    ax.bar(
        x - w/2,
        result["GAM_R2"],
        width=w,
        label="R²"
    )

    ax.bar(
        x + w/2,
        result["GAM_CV_R2"],
        width=w,
        label="CV R²"
    )

    ax.axhline(
        0,
        lw=0.8
    )

    ax.set_xticks(
        x,
        result["Method"],
        rotation=25,
        ha="right"
    )

    ax.set_ylabel(
        "GAM explanatory performance"
    )

    ax.legend(
        frameon=False
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "05_GAM_performance.svg"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)

    # ------------------------------------
    # SVG 3: Robustness
    # ------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.1, 4.5)
    )

    ax.plot(
        result["Method"],
        result["Normalization_rho"],
        marker="o",
        label="Normalization"
    )

    ax.plot(
        result["Method"],
        result["LOO_mean_rho"],
        marker="o",
        label="Leave-one-out mean"
    )

    ax.plot(
        result["Method"],
        result["LOO_min_rho"],
        marker="o",
        label="Leave-one-out minimum"
    )

    ax.set_ylim(
        0,
        1.05
    )

    ax.set_ylabel(
        "Spearman rho"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.legend(
        frameon=False
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "06_robustness.svg"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)

    # ------------------------------------
    # SVG 4: Overall comparison
    # ------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.1, 4.5)
    )

    ax.bar(
        result["Method"],
        result["Overall_score"]
    )

    ax.set_ylabel(
        "Balanced comparison score"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "07_overall_comparison.svg"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)

    # ------------------------------------
    # Text report
    # ------------------------------------

    best = result.iloc[0]

    with open(
        os.path.join(
            OUTPUT_DIR,
            "08_CPHI_method_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "CPHI METHOD COMPARISON\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(
            result.round(4).to_string(
                index=False
            )
        )

        f.write("\n\n")

        f.write(
            "Balanced ranking uses:\n"
        )

        f.write(
            "40% external validity\n"
        )

        f.write(
            "35% robustness\n"
        )

        f.write(
            "25% GAM cross-validated explanatory performance\n\n"
        )

        f.write(
            f"Highest balanced score: "
            f"{best['Method']}\n"
        )

        f.write(
            "\nIMPORTANT:\n"
        )

        f.write(
            "The highest Overall_score should not be used mechanically. "
            "The preferred CPHI should also have a clear health interpretation, "
            "correct external-validity directions, acceptable robustness, "
            "and non-negative / stable CV-R2.\n"
        )

    print("\n")
    print(
        result.round(4).to_string(
            index=False
        )
    )

    print(
        "\nResults saved to:"
    )

    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()