#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze obesity-accessibility associations. Model: log(Obesity rate) = s(Accessibility)
+ s(Development-PC1), where Development-PC1 = PCA[log(GDP per capita), Urbanization
rate, log(Vehicle ownership + 1)] and Log_Vehicle_Ownership =
log1p(Motor_Vehicles_Per_1000). Marker area represents vehicle ownership for display.
Use the common CVD layout. Export all-country and GDP-group figures,
Figure_Summary.csv/.png, Independent_Contribution_Table.csv/.png,
Collinearity_Check.csv, Collinearity_Pairwise_Table.png, Collinearity_VIF_Table.svg,
Development_PC1_Loadings.csv, Model_Data.csv and Analysis_Summary.csv. See the plotting
function for the current panel arrangement.
"""

import os
import re
import warnings
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from pygam import LinearGAM, s, l

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Input/output paths and key parameters
# =============================================================================

# Input files.
PATH_OBESITY = "D:\\科研小组\\数据\\数据来源\\obesity_data.csv"
PATH_ACCESS = (
    "D:\\科研小组\\数据\\数据来源\\global_national_accessibility_combined(no grass).csv"
)
PATH_CSEOA = r"D:\科研小组\数据\数据来源\national_accessibility_with_CSEOA.xlsx"
PATH_GDP = (
    "D:\\科研小组\\数据\\数据来源\\GDP 数据(OSM).csv"
)
PATH_URBAN = (
    "D:\\科研小组\\数据\\数据来源\\2022年城市化率.csv"
)
PATH_VEHICLE = (
    "D:\\科研小组\\数据\\数据来源\\2022年人均机动车拥有量.csv"
)
# Nutrition is a sensitivity covariate only; exclude it from the primary Development-PC1.
PATH_UNDERNOURISHMENT = (
    "D:\\科研小组\\数据\\数据来源\\2022年营养不足率.csv"
)

# Output directory.
OUTPUT_DIR = (
    "D:\\科研小组\\代码\\画图\\统一画图\\obesity_unified_PC1_nutrition_sensitivity"
)
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
for directory in [OUTPUT_DIR, FIG_DIR, TABLE_DIR]:
    os.makedirs(directory, exist_ok=True)

# Years, groups and statistical parameters.
TARGET_YEAR = 2022
TARGET_GENDER = "Both sexes"
MIN_SAMPLE_SIZE_OVERALL = 30
MIN_SAMPLE_SIZE_SUBGROUP = 18
CV_FOLDS = 5
CV_RANDOM_STATE = 42
BOOTSTRAP_TURNING_POINT_N = 100
BOOTSTRAP_RANDOM_STATE = 42
RESIDUAL_TOP_N = 12
GDP_THRESHOLDS = [4466, 13845]

DEVELOPMENT_PC1_VARIABLES = [
    "Log_GDP",
    "Urbanization_Rate",
    "Log_Vehicle_Ownership",
]

ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}


FACILITY_MAPPING = {
    "Formal Sports Facilities": "High_Intensity_Sports_accessibility",
    "Sports Grounds & Fields": "Medium_Intensity_Sports_accessibility",
    "Public Open Exercise Space": "Low_Intensity_Sports_accessibility",
    "High_Intensity_Sports": "High_Intensity_Sports_accessibility",
    "Medium_Intensity_Sports": "Medium_Intensity_Sports_accessibility",
    "Low_Intensity_Sports": "Low_Intensity_Sports_accessibility",
}

ACCESS_NAME_MAP = {
    "Composite_Accessibility": "Composite Sports Accessibility",
    "High_Intensity_Sports_accessibility": "High-Intensity Sports Accessibility",
    "Medium_Intensity_Sports_accessibility": "Medium-Intensity Sports Accessibility",
    "Low_Intensity_Sports_accessibility": "Low-Intensity Sports Accessibility",
}

ACCESS_SHORT_NAME = {
    "Composite_Accessibility": "Composite",
    "High_Intensity_Sports_accessibility": "High",
    "Medium_Intensity_Sports_accessibility": "Medium",
    "Low_Intensity_Sports_accessibility": "Low",
}

CONTINENT_COLORS = {
    "Europe": "#e74c3c",
    "Africa": "#1f77b4",
    "Asia": "#2ca02c",
    "North America": "#ff7f0e",
    "South America": "#9467bd",
    "Oceania": "#8c564b",
    "Central America": "#17becf",
    "Unknown": "#444444",
}

COUNTRY_MAPPING = {
    "Bahamas, The": "Bahamas",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Bosnia_Herzegovina": "Bosnia and Herzegovina",
    "Brunei Darussalam": "Brunei",
    "Burkina_Faso": "Burkina Faso",
    "Cape_Verde": "Cabo Verde",
    "Central_African_Republic": "Central African Republic",
    "China, Hong Kong SAR": "Hong Kong",
    "China, Macao SAR": "Macao",
    "Congo, Dem. Rep.": "Democratic Republic of the Congo",
    "Congo, Rep.": "Republic of the Congo",
    "Congo_Brazzaville": "Republic of the Congo",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo",
    "Costa_Rica": "Costa Rica",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Czech Republic": "Czechia",
    "Czech_Republic": "Czechia",
    "East_Timor": "Timor Leste",
    "Egypt, Arab Rep.": "Egypt",
    "El_Salvador": "El Salvador",
    "Equatorial_Guinea": "Equatorial Guinea",
    "Eswatini": "Eswatini",
    "Gambia, The": "Gambia",
    "Germany_Latest": "Germany",
    "Guinea_Bissau": "Guinea-Bissau",
    "Hong Kong SAR, China": "Hong Kong",
    "Iran (Islamic Republic of)": "Iran",
    "Iran, Islamic Rep.": "Iran",
    "Ireland_And_Northern_Ireland": "Ireland",
    "Ivory_Coast": "Cote d'Ivoire",
    "Korea, Dem. People's Rep.": "Democratic People's Republic of Korea",
    "Korea, Rep.": "Republic of Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao PDR": "Lao People's Democratic Republic",
    "Macao SAR, China": "Macao",
    "Marshall_Islands": "Marshall Islands",
    "Micronesia, Fed. Sts.": "Micronesia (Federated States of)",
    "New_Zealand": "New Zealand",
    "North Macedonia": "North Macedonia",
    "Republic of Moldova": "Moldova",
    "Russian Federation": "Russia",
    "Sao_Tome_And_Principe": "Sao Tome and Principe",
    "Sierra_Leone": "Sierra Leone",
    "Slovak Republic": "Slovakia",
    "Solomon_Islands": "Solomon Islands",
    "Somalia, Fed. Rep.": "Somalia",
    "South_Africa": "South Africa",
    "South_Korea": "Republic of Korea",
    "South_Sudan": "South Sudan",
    "Sri_Lanka": "Sri Lanka",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "State of Palestine": "Palestine",
    "Syrian Arab Republic": "Syria",
    "Timor-Leste": "Timor Leste",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United Republic of Tanzania": "Tanzania",
    "United States of America": "United States",
    "United_Kingdom": "United Kingdom",
    "Us": "United States",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Venezuela, RB": "Venezuela",
    "Viet Nam": "Vietnam",
    "Yemen, Rep.": "Yemen",
}

REGION_KEYWORDS = [
    "africa", "asia", "europe", "america", "income", "oecd",
    "world", "union", "region", "caribbean", "pacific",
    "middle east", "north africa", "sub-saharan",
    "small states", "least developed", "landlocked",
    "euro area", "ida", "ibrd", "not classified",
]


# SVG and layout settings shared with panels c/d/e/f.
SVG_FIGSIZE = (7.087, 5.20)
TOP_H = 1.00
MAIN_H = 4.25
MAIN_W = 5.60
RHIST_W = 1.00
SVG_DPI = 300
HIST_BINS = 35
FONT_FAMILY = "Arial"

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "axes.unicode_minus": False,
    "font.size": 10,
    "svg.fonttype": "none",
})

# =============================================================================
# 3. Shared utilities
# =============================================================================

def flatten_svg_groups(svg_path):
    """Remove redundant SVG groups while retaining text, clipping and transforms."""
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    q = f"{{{ns}}}"
    tree = ET.parse(svg_path)
    root = tree.getroot()

    def has_text(node):
        return any(ch.tag in (q + "text", q + "tspan") for ch in node.iter())

    def walk(parent):
        for child in list(parent):
            walk(child)
            if child.tag != q + "g" or has_text(child):
                continue
            if any(k in child.attrib for k in ("transform", "clip-path", "mask", "filter")):
                continue
            idx = list(parent).index(child)
            parent.remove(child)
            for gchild in list(child):
                parent.insert(idx, gchild)
                idx += 1

    walk(root)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)


def save_clean_svg(fig, path):
    fig.savefig(path, format="svg", dpi=SVG_DPI, bbox_inches="tight")
    plt.close(fig)
    flatten_svg_groups(path)


def robust_read_csv(path, **kwargs):
    last_error = None
    for encoding in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"无法读取文件：{path}\n{last_error}")


def clean_country(name):
    if pd.isna(name):
        return None
    return re.sub(r"\s+", " ", str(name).strip().replace("_", " "))


def standard_country(name):
    if pd.isna(name):
        return None

    original = clean_country(name)

    if original in COUNTRY_MAPPING:
        return COUNTRY_MAPPING[original]

    best_match = None
    best_ratio = 0.90

    for key, value in COUNTRY_MAPPING.items():
        ratio = SequenceMatcher(None, original.lower(), key.lower()).ratio()
        if ratio > best_ratio:
            best_match = value
            best_ratio = ratio

    return best_match or original


def is_region(name):
    if pd.isna(name):
        return True
    lower = str(name).lower()
    return any(keyword in lower for keyword in REGION_KEYWORDS)


def parse_numeric(series):
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce",
    )


def find_column(df, keywords, exclude=()):
    for col in df.columns:
        text = str(col).lower()
        if any(key in text for key in keywords) and not any(key in text for key in exclude):
            return col
    return None


# =============================================================================
# 4. Read data
# =============================================================================

def load_obesity():
    df = robust_read_csv(PATH_OBESITY)

    if "Period" not in df.columns or "Dim1" not in df.columns or "Location" not in df.columns:
        raise ValueError("肥胖率文件必须包含 Period、Dim1、Location。")

    df["Period"] = df["Period"].astype(str)

    target = df[
        (df["Period"] == str(TARGET_YEAR))
        & (df["Dim1"].astype(str).str.strip() == TARGET_GENDER)
    ].copy()

    value_col = "FactValueNumeric" if "FactValueNumeric" in target.columns else target.columns[-1]

    out = target[["Location", value_col]].copy()
    out.columns = ["Standard_Country", "Obesity_Rate"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Obesity_Rate"] = pd.to_numeric(out["Obesity_Rate"], errors="coerce")
    out = out[out["Obesity_Rate"].between(0, 100, inclusive="neither")]

    return (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Obesity_Rate"]
        .mean()
    )


def load_world_bank(path, value_name):
    year = str(TARGET_YEAR)
    last_columns = None

    for skip in [4, 3, 0]:
        try:
            df = robust_read_csv(path, skiprows=skip)
        except Exception:
            continue

        rename = {}
        for col in df.columns:
            text = str(col).strip()
            if re.fullmatch(r"\d{4}\.0", text):
                rename[col] = text[:-2]
            else:
                rename[col] = text
        df = df.rename(columns=rename)
        last_columns = list(df.columns)

        country_col = None
        for candidate in ["Country Name", "Country", "Entity", "Location"]:
            if candidate in df.columns:
                country_col = candidate
                break

        if country_col is not None and year in df.columns:
            out = df[[country_col, year]].copy()
            out.columns = ["Standard_Country", value_name]
            out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
            out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
            out = out[(~out["Standard_Country"].apply(is_region)) & out[value_name].notna()]
            print(f"读取 {os.path.basename(path)}: skiprows={skip}, year={year}, N={len(out)}")
            return out.groupby("Standard_Country", as_index=False)[value_name].mean()

    raise ValueError(
        f"{path} 中找不到 Country Name 和 {year} 列。\n"
        f"最后一次读取到的列名示例：{last_columns[:12] if last_columns else 'None'}"
    )


def load_gdp():
    out = load_world_bank(PATH_GDP, "GDP_per_capita_USD")
    return out[out["GDP_per_capita_USD"] > 0]


def load_undernourishment():
    df = robust_read_csv(PATH_UNDERNOURISHMENT)

    if {"Area", "Year", "Value"}.issubset(df.columns):
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
        target = df[df["Year"] == TARGET_YEAR].copy()

        if target.empty:
            latest_year = int(df.loc[df["Year"] <= TARGET_YEAR, "Year"].dropna().max())
            target = df[df["Year"] == latest_year].copy()
            print(f"营养不足率缺少 {TARGET_YEAR}，自动使用 {latest_year}。")

        if "Item Code (SDG)" in target.columns:
            mask = target["Item Code (SDG)"].astype(str).eq("SN_ITK_DEFC")
            if mask.any():
                target = target[mask].copy()

        out = target[["Area", "Value"]].copy()
        out.columns = ["Standard_Country", "Undernourishment_Rate"]
    else:
        country_col = find_column(
            df,
            ["country", "area", "entity", "location", "nation"],
        ) or df.columns[0]

        value_col = find_column(
            df,
            ["undernour", "nutrition", "value", "rate", "percent"],
            exclude=["country", "code", "year"],
        )

        if value_col is None:
            value_col = [col for col in df.columns if col != country_col][0]

        out = df[[country_col, value_col]].copy()
        out.columns = ["Standard_Country", "Undernourishment_Rate"]

    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Undernourishment_Rate"] = parse_numeric(out["Undernourishment_Rate"])
    out = out[out["Undernourishment_Rate"].between(0, 100, inclusive="both")]

    return (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Undernourishment_Rate"]
        .mean()
    )


def load_vehicle():
    df = robust_read_csv(PATH_VEHICLE)

    country_col = find_column(
        df,
        ["country", "nation", "area", "location", "entity"],
    ) or df.columns[0]

    value_col = find_column(
        df,
        ["vehicle", "motor", "value", "rate", "ownership", "per"],
        exclude=["country", "code", "year"],
    )

    if value_col is None:
        candidates = [col for col in df.columns if col != country_col]
        value_col = candidates[0]

    out = df[[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "Motor_Vehicles_Per_1000"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Motor_Vehicles_Per_1000"] = parse_numeric(out["Motor_Vehicles_Per_1000"])
    out = out[out["Motor_Vehicles_Per_1000"].between(0, 2000, inclusive="both")]

    return (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Motor_Vehicles_Per_1000"]
        .mean()
    )


def load_urbanization():
    df = robust_read_csv(PATH_URBAN)

    country_col = find_column(
        df,
        ["country", "nation", "area", "location", "entity"],
    ) or df.columns[0]

    value_col = find_column(
        df,
        ["urban", "rate", "value", "percent", "ratio"],
        exclude=["country", "code", "year"],
    )

    if value_col is None:
        value_col = [col for col in df.columns if col != country_col][0]

    out = df[[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "Urbanization_Rate"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Urbanization_Rate"] = parse_numeric(out["Urbanization_Rate"])
    out = out[out["Urbanization_Rate"].between(0, 100, inclusive="both")]

    return (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Urbanization_Rate"]
        .mean()
    )


def load_cseoa_from_table(countries):
    """Read national CSEOA directly; retain its original scale, including negatives."""
    table = pd.read_excel(PATH_CSEOA)
    cols = {str(c).lower().strip(): c for c in table.columns}
    country_col = cols.get("country")
    type_col = cols.get("facility_type", cols.get("type"))
    value_col = cols.get("national_weighted_access", cols.get("value"))
    if not all([country_col, type_col, value_col]):
        raise ValueError("CSEOA 表缺少国家、类型或数值列。")
    selected = table.loc[
        table[type_col].astype(str).str.strip().eq("Composite_Accessibility"),
        [country_col, value_col],
    ].copy()
    if selected.empty:
        raise ValueError("CSEOA 表没有 Composite_Accessibility 记录。")
    selected.columns = ["Standard_Country", "Composite_Accessibility"]
    selected["Standard_Country"] = selected["Standard_Country"].apply(standard_country)
    selected["Composite_Accessibility"] = pd.to_numeric(
        selected["Composite_Accessibility"], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)
    selected = selected.dropna(subset=["Standard_Country"]).drop_duplicates()
    if selected["Standard_Country"].duplicated().any():
        raise ValueError("CSEOA 表同一国家存在不同数值，请先检查重复记录。")
    values = countries.map(selected.set_index("Standard_Country")["Composite_Accessibility"])
    print(f"直接读取表格 CSEOA：{values.notna().sum()}/{len(values)} 个有效国家")
    return values


def load_accessibility():
    df = robust_read_csv(PATH_ACCESS)
    cols = {str(col).lower().strip(): col for col in df.columns}

    country_col = cols.get("country")
    type_col = cols.get("facility_type", cols.get("type"))
    value_col = cols.get("national_weighted_access", cols.get("value"))
    continent_col = cols.get("continent")

    if not all([country_col, type_col, value_col]):
        raise ValueError("无法识别可达性文件中的国家、设施类型或数值列。")

    selected = [country_col, type_col, value_col]
    names = ["Standard_Country", "Facility_Type", "Access_Value"]

    if continent_col:
        selected.append(continent_col)
        names.append("Continent")

    acc = df[selected].copy()
    acc.columns = names

    if "Continent" not in acc.columns:
        acc["Continent"] = "Unknown"

    acc["Standard_Country"] = acc["Standard_Country"].apply(standard_country)
    acc["Facility_Type"] = acc["Facility_Type"].astype(str).str.strip().replace(FACILITY_MAPPING)
    acc["Access_Value"] = pd.to_numeric(acc["Access_Value"], errors="coerce")
    acc = acc[acc["Access_Value"].ge(0)].dropna(subset=["Standard_Country", "Access_Value"])

    info = acc.groupby("Standard_Country", as_index=False)["Continent"].first()

    wide = (
        acc.pivot_table(
            index="Standard_Country",
            columns="Facility_Type",
            values="Access_Value",
            aggfunc="mean",
        )
        .reset_index()
        .merge(info, on="Standard_Country", how="left")
    )

    wide.columns.name = None
    wide["Continent"] = wide["Continent"].fillna("Unknown")

    # Read CSEOA from country-level population-weighted results rather than recomputing it.
    wide["Composite_Accessibility"] = load_cseoa_from_table(wide["Standard_Country"])

    return wide[
        [
            "Standard_Country",
            "Continent",
            "Composite_Accessibility",
            "High_Intensity_Sports_accessibility",
            "Medium_Intensity_Sports_accessibility",
            "Low_Intensity_Sports_accessibility",
        ]
    ]


# =============================================================================
# 5. PCA and data integration
# =============================================================================

def create_development_pc1(df):
    """Development-PC1 = PCA[log(GDP), Urbanization, log(Vehicle+1)].
    Undernourishment/Nutrition is used only in obesity sensitivity analyses.
    """
    out = df.copy()
    out["Log_GDP"] = np.where(
        out["GDP_per_capita_USD"] > 0,
        np.log(out["GDP_per_capita_USD"]),
        np.nan,
    )
    out["Log_Vehicle_Ownership"] = np.where(
        out["Motor_Vehicles_Per_1000"].ge(0),
        np.log1p(out["Motor_Vehicles_Per_1000"]),
        np.nan,
    )
    pca_columns = DEVELOPMENT_PC1_VARIABLES
    complete = out[pca_columns].notna().all(axis=1)
    if complete.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(f"Development-PC1 样本不足：N={complete.sum()}")

    z = StandardScaler().fit_transform(out.loc[complete, pca_columns])
    pca = PCA(n_components=1)
    scores = pca.fit_transform(z).ravel()
    loadings = pca.components_[0].copy()
    if loadings[pca_columns.index("Log_GDP")] < 0:
        scores *= -1
        loadings *= -1
    out["Development_PC1"] = np.nan
    out.loc[complete, "Development_PC1"] = scores

    rows = [{
        "Section": "PCA",
        "Item": "Development_PC1_Explained_Variance",
        "Value": pca.explained_variance_ratio_[0],
        "N": int(complete.sum()),
        "Inputs": "; ".join(pca_columns),
        "Sensitivity": "Undernourishment excluded from PC1 and tested separately",
    }]
    for variable, loading in zip(pca_columns, loadings):
        rows.append({
            "Section": "PCA_Loading", "Item": variable,
            "Value": loading, "N": int(complete.sum()),
            "Inputs": "; ".join(pca_columns),
            "Sensitivity": "Undernourishment excluded from PC1 and tested separately",
        })
    print("\nDevelopment-PC1:")
    print(f"  PC1 explained variance = {pca.explained_variance_ratio_[0]:.2%}")
    print("  Inputs: GDP + Urbanization + Vehicle ownership")
    for variable, loading in zip(pca_columns, loadings):
        print(f"  {variable}: loading = {loading:.4f}")
    return out, pca, loadings, pca_columns, rows

def load_and_prepare():
    obesity = load_obesity()
    access = load_accessibility()
    gdp = load_gdp()
    undernourishment = load_undernourishment()
    vehicle = load_vehicle()
    urban = load_urbanization()

    datasets = [obesity, gdp, undernourishment, vehicle, urban]
    dataset_names = ["Obesity", "GDP", "Undernourishment", "Vehicle ownership", "Urbanization"]

    merged = access.copy()
    access_set = set(access["Standard_Country"])
    summary_rows = []

    for name, dataset in zip(dataset_names, datasets):
        data_set = set(dataset["Standard_Country"])
        summary_rows.append(
            {
                "Section": "Matching",
                "Item": name,
                "Value": len(access_set & data_set) / len(access_set),
                "N": len(access_set & data_set),
                "Missing_Countries": "; ".join(sorted(access_set - data_set)),
            }
        )
        merged = merged.merge(dataset, on="Standard_Country", how="left")

    merged, pca, loadings, pca_columns, pca_rows = create_development_pc1(merged)
    summary_rows.extend(pca_rows)

    low_threshold, high_threshold = GDP_THRESHOLDS
    merged["GDP_Group"] = np.select(
        [
            merged["GDP_per_capita_USD"] >= high_threshold,
            merged["GDP_per_capita_USD"] >= low_threshold,
        ],
        ["High_GDP", "Medium_GDP"],
        default="Low_GDP",
    )
    merged.loc[merged["GDP_per_capita_USD"].isna(), "GDP_Group"] = np.nan

    merged["Target_Y"] = np.where(
        merged["Obesity_Rate"] > 0,
        np.log(merged["Obesity_Rate"]),
        np.nan,
    )

    required = [
        "Target_Y",
        "Development_PC1",
        "Log_Vehicle_Ownership",
        "Motor_Vehicles_Per_1000",
        "Continent",
        "GDP_Group",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    merged = merged.dropna(subset=required).copy()
    print(f"\n最终共同样本数：N={len(merged)}")

    if len(merged) < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(f"共同样本量不足：N={len(merged)}")

    summary_rows.append(
        {
            "Section": "Sample",
            "Item": "Final_Common_Country_Sample",
            "Value": len(merged),
            "N": len(merged),
        }
    )

    return merged, summary_rows, pca, loadings, pca_columns


# =============================================================================
# 6. Modelling utilities
# =============================================================================

def raw_access_vector(df, access_col):
    if access_col == "Composite_Accessibility":
        return pd.to_numeric(df[access_col], errors="coerce").to_numpy()

    raw = pd.to_numeric(df[access_col], errors="coerce")
    return np.where(raw >= 0, np.log1p(raw), np.nan)


def gam_terms(n_predictors, n_splines=8):
    expr = s(0, n_splines=n_splines)
    for i in range(1, n_predictors):
        expr += s(i, n_splines=n_splines)
    return expr


def fit_gam_matrix(X, y):
    n_splines = 8 if len(y) >= 50 else 6
    return LinearGAM(
        gam_terms(X.shape[1], n_splines=n_splines),
        lam=5.0,
        max_iter=300,
    ).fit(X, y)


def cv_predictions(X, y):
    n = len(y)
    n_splits = min(CV_FOLDS, n)

    if n_splits < 3:
        return np.full(n, np.nan)

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )

    pred_all = np.full(n, np.nan)

    for train_idx, test_idx in kfold.split(X):
        gam = fit_gam_matrix(X[train_idx], y[train_idx])
        pred_all[test_idx] = gam.predict(X[test_idx])

    return pred_all


def cross_validated_metrics(X, y):
    pred_all = cv_predictions(X, y)
    return {
        "CV_R2": r2_score(y, pred_all),
        "CV_RMSE": np.sqrt(mean_squared_error(y, pred_all)),
        "CV_MAE": mean_absolute_error(y, pred_all),
    }


def partial_curve(gam, term, y):
    grid = gam.generate_X_grid(term=term, n=200)
    effect, confidence = gam.partial_dependence(
        term=term,
        X=grid,
        width=0.95,
    )
    center = effect.mean()
    return (
        grid[:, term],
        effect - center + y.mean(),
        confidence[:, 0] - center + y.mean(),
        confidence[:, 1] - center + y.mean(),
    )


# =============================================================================
# 7. Export additional diagnostic tables
# =============================================================================

def safe_float(value):
    try:
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            arr = np.asarray(value, dtype=float).ravel()
            return float(arr[0]) if arr.size else np.nan
        return float(value)
    except Exception:
        return np.nan


def subset_min_n(subset_name):
    return MIN_SAMPLE_SIZE_OVERALL if subset_name == "All_Countries" else MIN_SAMPLE_SIZE_SUBGROUP


def build_model_arrays(df, access_col):
    """Construct model data consistent with plot_mega_panel()."""
    required = [
        "Target_Y",
        access_col,
        "Development_PC1",
        "Log_Vehicle_Ownership",
        "Motor_Vehicles_Per_1000",
        "Continent",
        "GDP_Group",
        "Standard_Country",
        "Obesity_Rate",
    ]

    data = df.dropna(subset=required).copy()

    x_access = raw_access_vector(data, access_col)
    development = data["Development_PC1"].to_numpy(dtype=float)
    vehicle_log = data["Log_Vehicle_Ownership"].to_numpy(dtype=float)
    vehicle_raw = data["Motor_Vehicles_Per_1000"].to_numpy(dtype=float)
    y = data["Target_Y"].to_numpy(dtype=float)

    X = np.column_stack([x_access, development])
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    data = data.loc[valid].copy()
    X = X[valid]
    y = y[valid]
    x_access = x_access[valid]
    development = development[valid]
    vehicle_log = vehicle_log[valid]
    vehicle_raw = vehicle_raw[valid]

    return data, X, y, x_access, development, vehicle_log, vehicle_raw


def sklearn_cv_predictions(model_factory, X, y):
    n = len(y)
    n_splits = min(CV_FOLDS, n)

    if n_splits < 3:
        return np.full(n, np.nan)

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )

    pred_all = np.full(n, np.nan)
    for train_idx, test_idx in kfold.split(X):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        pred_all[test_idx] = model.predict(X[test_idx])

    return pred_all


def metric_dict(y, pred, prefix=""):
    return {
        f"{prefix}R2": r2_score(y, pred),
        f"{prefix}RMSE": np.sqrt(mean_squared_error(y, pred)),
        f"{prefix}MAE": mean_absolute_error(y, pred),
    }


def linear_aic(y, pred, n_params):
    n = len(y)
    rss = float(np.sum((y - pred) ** 2))
    if n <= 0 or rss <= 0:
        return np.nan
    return n * np.log(rss / n) + 2 * n_params


def get_gam_stat(gam, key):
    return safe_float(gam.statistics_.get(key, np.nan))


def get_gam_p_value(gam, term_idx):
    values = gam.statistics_.get("p_values", [])
    try:
        return float(values[term_idx])
    except Exception:
        return np.nan


def get_term_coef_indices(gam, term_idx):
    """Get coefficient indices for a pyGAM term using TermList.get_coef_indices(term_idx);
    if unavailable, accumulate term n_coefs. This supports EDF extraction across pyGAM
    versions.
    """
    try:
        return list(gam.terms.get_coef_indices(term_idx))
    except Exception:
        pass

    try:
        start = 0
        for i, term in enumerate(gam.terms):
            n_coef = getattr(term, "n_coefs", None)
            if n_coef is None:
                try:
                    n_coef = len(term.get_coef_indices())
                except Exception:
                    n_coef = 0
            if i == term_idx:
                return list(range(start, start + int(n_coef)))
            start += int(n_coef)
    except Exception:
        pass

    return []


def get_gam_term_edf(gam, term_idx):
    try:
        edof_per_coef = np.asarray(gam.statistics_.get("edof_per_coef", []), dtype=float)
        indices = np.asarray(get_term_coef_indices(gam, term_idx), dtype=int)
        indices = indices[(indices >= 0) & (indices < len(edof_per_coef))]
        if indices.size == 0:
            return np.nan
        return float(np.nansum(edof_per_coef[indices]))
    except Exception:
        return np.nan


def get_gam_term_lambda(gam, term_idx):
    try:
        lam = np.asarray(gam.lam, dtype=float).ravel()
        if term_idx < len(lam):
            return float(lam[term_idx])
        if len(lam) > 0:
            return float(lam[0])
    except Exception:
        pass
    return np.nan


def get_gam_pseudo_r2(gam):
    try:
        pseudo = gam.statistics_.get("pseudo_r2", {})
        if isinstance(pseudo, dict):
            return safe_float(pseudo.get("explained_deviance", np.nan))
        return safe_float(pseudo)
    except Exception:
        return np.nan


def effect_range_for_term(gam, term_idx, y):
    try:
        curve_x, curve_y, lower, upper = partial_curve(gam, term_idx, y)
        return float(np.nanmax(curve_y) - np.nanmin(curve_y))
    except Exception:
        return np.nan


def smooth_term_diagnostics(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, *_ = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return rows

    try:
        gam = fit_gam_matrix(X, y)
    except Exception as exc:
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Term": "Model_Failed",
            "Error": str(exc),
        })
        return rows

    term_names = [ACCESS_NAME_MAP[access_col], "Development-PC1"]

    for term_idx, term_name in enumerate(term_names):
        edf = get_gam_term_edf(gam, term_idx)
        p_value = get_gam_p_value(gam, term_idx)
        effect_range = effect_range_for_term(gam, term_idx, y)
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Term": term_name,
            "EDF": edf,
            "p_value": p_value,
            "Lambda": get_gam_term_lambda(gam, term_idx),
            "Term_Range_Effect_lnObesity": effect_range,
            "Is_Nonlinear_EDF_gt_1_5": bool(edf > 1.5) if np.isfinite(edf) else np.nan,
            "Is_Nonlinear_EDF_gt_2": bool(edf > 2.0) if np.isfinite(edf) else np.nan,
            "GAM_AIC": get_gam_stat(gam, "AIC"),
            "GAM_GCV": get_gam_stat(gam, "GCV"),
            "GAM_Explained_Deviance": get_gam_pseudo_r2(gam),
        })

    return rows


def sorted_partial_curve(gam, term, y):
    curve_x, curve_y, lower, upper = partial_curve(gam, term, y)
    order = np.argsort(curve_x)
    return curve_x[order], curve_y[order], lower[order], upper[order]


def finite_difference_derivative(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.nanmax(x) <= np.nanmin(x):
        return np.full_like(x, np.nan, dtype=float)
    return np.gradient(y, x)


def curve_shape_from_derivative(x, y_curve):
    x = np.asarray(x, dtype=float)
    y_curve = np.asarray(y_curve, dtype=float)
    derivative = finite_difference_derivative(x, y_curve)

    effect_range = float(np.nanmax(y_curve) - np.nanmin(y_curve)) if len(y_curve) else np.nan
    x_range = float(np.nanmax(x) - np.nanmin(x)) if len(x) else np.nan

    if not np.isfinite(effect_range) or not np.isfinite(x_range) or x_range <= 0:
        return "unknown", np.nan, np.nan, np.nan

    # Treat negligible curve variation as approximately flat rather than interpreting it as a threshold.
    if effect_range < 0.05:
        left_slope = float(np.nanmean(derivative[: max(3, len(derivative) // 4)]))
        right_slope = float(np.nanmean(derivative[-max(3, len(derivative) // 4):]))
        return "flat", left_slope, right_slope, np.nan

    slope_eps = max(0.01 * effect_range / x_range, 1e-4)
    peak_idx = int(np.nanargmax(y_curve))
    trough_idx = int(np.nanargmin(y_curve))

    left_slope_peak = float(np.nanmean(derivative[: max(peak_idx, 3)])) if peak_idx > 2 else np.nan
    right_slope_peak = float(np.nanmean(derivative[min(peak_idx + 1, len(derivative) - 1):])) if peak_idx < len(derivative) - 3 else np.nan
    left_slope_trough = float(np.nanmean(derivative[: max(trough_idx, 3)])) if trough_idx > 2 else np.nan
    right_slope_trough = float(np.nanmean(derivative[min(trough_idx + 1, len(derivative) - 1):])) if trough_idx < len(derivative) - 3 else np.nan

    if np.isfinite(left_slope_peak) and np.isfinite(right_slope_peak):
        if left_slope_peak > slope_eps and right_slope_peak < -slope_eps and 0.05 < peak_idx / len(x) < 0.95:
            return "inverted-U", left_slope_peak, right_slope_peak, x[peak_idx]

    if np.isfinite(left_slope_trough) and np.isfinite(right_slope_trough):
        if left_slope_trough < -slope_eps and right_slope_trough > slope_eps and 0.05 < trough_idx / len(x) < 0.95:
            return "U-shaped", left_slope_trough, right_slope_trough, x[trough_idx]

    mean_slope = float(np.nanmean(derivative))
    if mean_slope > slope_eps:
        return "mostly increasing", float(np.nanmean(derivative[: len(derivative)//2])), float(np.nanmean(derivative[len(derivative)//2:])), np.nan
    if mean_slope < -slope_eps:
        return "mostly decreasing", float(np.nanmean(derivative[: len(derivative)//2])), float(np.nanmean(derivative[len(derivative)//2:])), np.nan
    return "weak/non-monotonic", float(np.nanmean(derivative[: len(derivative)//2])), float(np.nanmean(derivative[len(derivative)//2:])), np.nan


def first_slope_change_point(x, derivative, from_sign=1, to_sign=-1):
    if len(x) < 3:
        return np.nan
    sign = np.sign(derivative)
    for i in range(1, len(sign)):
        if sign[i - 1] == from_sign and sign[i] == to_sign:
            return float(x[i])
    return np.nan


def turning_point_row(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, x_access, *_ = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return rows

    gam = fit_gam_matrix(X, y)
    curve_x, curve_y, lower, upper = sorted_partial_curve(gam, 0, y)
    derivative = finite_difference_derivative(curve_x, curve_y)
    shape, left_slope, right_slope, change_x = curve_shape_from_derivative(curve_x, curve_y)

    if shape == "inverted-U":
        idx = int(np.nanargmax(curve_y))
    elif shape == "U-shaped":
        idx = int(np.nanargmin(curve_y))
    else:
        # Save the maximum even when the curve is not clearly U-shaped or inverted-U-shaped.
        idx = int(np.nanargmax(curve_y))

    tp_x = float(curve_x[idx])
    tp_y = float(curve_y[idx])
    x_percentile = float((np.sum(x_access <= tp_x) / len(x_access)) * 100)

    rows.append({
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "N": len(y),
        "Curve_Shape": shape,
        "Turning_Point_X": tp_x,
        "Turning_Point_Y_lnObesity": tp_y,
        "Turning_Point_Obesity_Rate": float(np.exp(tp_y)),
        "Turning_Point_X_Percentile": x_percentile,
        "Countries_Left_or_Equal": int(np.sum(x_access <= tp_x)),
        "Countries_Right": int(np.sum(x_access > tp_x)),
        "Left_Slope_Mean": left_slope,
        "Right_Slope_Mean": right_slope,
        "Slope_Change_Point_X": change_x,
        "Curve_Effect_Range_lnObesity": float(np.nanmax(curve_y) - np.nanmin(curve_y)),
        "Curve_Y_Min_lnObesity": float(np.nanmin(curve_y)),
        "Curve_Y_Max_lnObesity": float(np.nanmax(curve_y)),
        "X_Min": float(np.nanmin(x_access)),
        "X_Max": float(np.nanmax(x_access)),
        "X_P05": float(np.nanpercentile(x_access, 5)),
        "X_P50": float(np.nanpercentile(x_access, 50)),
        "X_P95": float(np.nanpercentile(x_access, 95)),
    })

    return rows


def contiguous_ranges(x, mask):
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    ranges = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if (not flag or i == len(mask) - 1) and start is not None:
            end = i if flag and i == len(mask) - 1 else i - 1
            if end >= start:
                ranges.append(f"{x[start]:.3f} to {x[end]:.3f}")
            start = None
    return "; ".join(ranges)


def derivative_test_row(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, *_ = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return rows

    gam = fit_gam_matrix(X, y)
    curve_x, curve_y, lower, upper = sorted_partial_curve(gam, 0, y)
    derivative = finite_difference_derivative(curve_x, curve_y)

    effect_range = float(np.nanmax(curve_y) - np.nanmin(curve_y))
    x_range = float(np.nanmax(curve_x) - np.nanmin(curve_x))
    slope_eps = max(0.01 * effect_range / x_range, 1e-4) if x_range > 0 else 1e-4

    positive_mask = derivative > slope_eps
    negative_mask = derivative < -slope_eps

    shape, left_slope, right_slope, change_x = curve_shape_from_derivative(curve_x, curve_y)

    if shape == "inverted-U":
        evidence = "moderate"
        if positive_mask.mean() > 0.20 and negative_mask.mean() > 0.20 and effect_range >= 0.10:
            evidence = "strong"
        elif effect_range < 0.08:
            evidence = "weak"
    elif shape in ["weak/non-monotonic", "flat"]:
        evidence = "weak" if effect_range >= 0.05 else "none"
    else:
        evidence = "none"

    rows.append({
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "N": len(y),
        "Curve_Shape": shape,
        "Evidence_for_Inverted_U": evidence,
        "Slope_Epsilon": slope_eps,
        "Max_Slope": float(np.nanmax(derivative)),
        "Min_Slope": float(np.nanmin(derivative)),
        "Mean_Left_Slope": left_slope,
        "Mean_Right_Slope": right_slope,
        "Slope_Change_Point_X": change_x,
        "Positive_Slope_Grid_Share_pct": float(positive_mask.mean() * 100),
        "Negative_Slope_Grid_Share_pct": float(negative_mask.mean() * 100),
        "Positive_Slope_Range_X": contiguous_ranges(curve_x, positive_mask),
        "Negative_Slope_Range_X": contiguous_ranges(curve_x, negative_mask),
        "Curve_Effect_Range_lnObesity": effect_range,
    })

    return rows


def model_comparison_rows(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, x_access, development, vehicle_log, *_ = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return rows

    model_specs = []
    model_specs.append(("Linear_full", "linear", np.column_stack([x_access, development])))
    model_specs.append(("Quadratic_access_full", "linear", np.column_stack([x_access, x_access ** 2, development, vehicle_log])))
    model_specs.append(("GAM_full", "gam", np.column_stack([x_access, development])))
    model_specs.append(("GAM_no_vehicle", "gam", np.column_stack([x_access, development])))
    model_specs.append(("GAM_no_development", "gam", np.column_stack([x_access, vehicle_log])))
    model_specs.append(("GAM_access_only", "gam", np.column_stack([x_access])))

    linear_cv_r2 = np.nan
    for model_name, model_type, X_model in model_specs:
        try:
            if model_type == "linear":
                model = LinearRegression().fit(X_model, y)
                pred = model.predict(X_model)
                cv_pred = sklearn_cv_predictions(lambda: LinearRegression(), X_model, y)
                aic = linear_aic(y, pred, n_params=X_model.shape[1] + 1)
                gcv = np.nan
                edf_total = X_model.shape[1]
            else:
                model = fit_gam_matrix(X_model, y)
                pred = model.predict(X_model)
                cv_pred = cv_predictions(X_model, y)
                aic = get_gam_stat(model, "AIC")
                gcv = get_gam_stat(model, "GCV")
                edf_total = get_gam_stat(model, "edof")

            sample_metrics = metric_dict(y, pred, prefix="")
            cv_metrics = metric_dict(y, cv_pred, prefix="CV_")
            if model_name == "Linear_full":
                linear_cv_r2 = cv_metrics["CV_R2"]

            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Model": model_name,
                "N": len(y),
                "R2": sample_metrics["R2"],
                "RMSE": sample_metrics["RMSE"],
                "MAE": sample_metrics["MAE"],
                "CV_R2": cv_metrics["CV_R2"],
                "CV_RMSE": cv_metrics["CV_RMSE"],
                "CV_MAE": cv_metrics["CV_MAE"],
                "AIC": aic,
                "GCV": gcv,
                "EDF_or_NumPredictors": edf_total,
                "Delta_CV_R2_vs_Linear_full": cv_metrics["CV_R2"] - linear_cv_r2 if np.isfinite(linear_cv_r2) else np.nan,
            })
        except Exception as exc:
            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Model": model_name,
                "N": len(y),
                "Error": str(exc),
            })

    return rows


def residual_rows(data, access_col, subset_name):
    diagnostic_rows = []
    country_rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, x_access, development, vehicle_log, vehicle_raw = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return diagnostic_rows, country_rows

    gam = fit_gam_matrix(X, y)
    pred = gam.predict(X)
    residual = y - pred

    def corr_safe(a, b):
        if len(a) < 3 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
            return np.nan
        return float(pd.Series(a).corr(pd.Series(b)))

    sorted_idx = np.argsort(residual)
    top_n = min(RESIDUAL_TOP_N, len(data2))
    top_negative = data2.iloc[sorted_idx[:top_n]]["Standard_Country"].tolist()
    top_positive = data2.iloc[sorted_idx[-top_n:][::-1]]["Standard_Country"].tolist()

    mean_res = float(np.nanmean(residual))
    sd_res = float(np.nanstd(residual, ddof=1))
    z_res = (residual - mean_res) / sd_res if sd_res > 0 else np.full_like(residual, np.nan)

    diagnostic_rows.append({
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "N": len(y),
        "Residual_Top_N": int(top_n),
        "Mean_Residual": mean_res,
        "Residual_SD": sd_res,
        "Residual_Skewness": float(pd.Series(residual).skew()),
        "Residual_Kurtosis": float(pd.Series(residual).kurt()),
        "Residual_RMSE": float(np.sqrt(np.nanmean(residual ** 2))),
        "Residual_MAE": float(np.nanmean(np.abs(residual))),
        "Corr_Residual_Accessibility": corr_safe(residual, x_access),
        "Corr_Residual_Development_PC1": corr_safe(residual, development),
        "Corr_Residual_LogVehicle": corr_safe(residual, vehicle_log),
        "Top_Positive_Residual_Countries": "; ".join(top_positive),
        "Top_Negative_Residual_Countries": "; ".join(top_negative),
    })

    for i, (_, row) in enumerate(data2.reset_index(drop=True).iterrows()):
        country_rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "Country": row["Standard_Country"],
            "Continent": row.get("Continent", ""),
            "GDP_Group": row.get("GDP_Group", ""),
            "Observed_lnObesity": float(y[i]),
            "Observed_Obesity_Rate": float(row["Obesity_Rate"]),
            "Predicted_lnObesity": float(pred[i]),
            "Predicted_Obesity_Rate": float(np.exp(pred[i])),
            "Residual_lnObesity": float(residual[i]),
            "Abs_Residual_lnObesity": float(abs(residual[i])),
            "Std_Residual": float(z_res[i]) if np.isfinite(z_res[i]) else np.nan,
            "Accessibility_X": float(x_access[i]),
            "Development_PC1": float(development[i]),
            "Log_Vehicle_Ownership": float(vehicle_log[i]),
            "Motor_Vehicles_Per_1000": float(vehicle_raw[i]),
        })

    return diagnostic_rows, country_rows


def bootstrap_turning_point_rows(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    if BOOTSTRAP_TURNING_POINT_N <= 0:
        return rows

    data2, X, y, *_ = build_model_arrays(data, access_col)
    if len(y) < min_n:
        return rows

    rng = np.random.default_rng(BOOTSTRAP_RANDOM_STATE)
    tp_values = []
    shape_values = []
    failures = 0

    for _ in range(BOOTSTRAP_TURNING_POINT_N):
        try:
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(idx)) < max(8, min_n // 2):
                failures += 1
                continue
            gam_b = fit_gam_matrix(X[idx], y[idx])
            curve_x, curve_y, _, _ = sorted_partial_curve(gam_b, 0, y[idx])
            shape, _, _, _ = curve_shape_from_derivative(curve_x, curve_y)
            if shape == "inverted-U":
                tp_x = float(curve_x[int(np.nanargmax(curve_y))])
            elif shape == "U-shaped":
                tp_x = float(curve_x[int(np.nanargmin(curve_y))])
            else:
                tp_x = float(curve_x[int(np.nanargmax(curve_y))])
            tp_values.append(tp_x)
            shape_values.append(shape)
        except Exception:
            failures += 1

    if len(tp_values) == 0:
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Bootstrap_N_Requested": BOOTSTRAP_TURNING_POINT_N,
            "Bootstrap_N_Valid": 0,
            "Bootstrap_Failures": failures,
        })
        return rows

    tp_values = np.asarray(tp_values, dtype=float)
    shape_series = pd.Series(shape_values)
    rows.append({
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "N": len(y),
        "Bootstrap_N_Requested": BOOTSTRAP_TURNING_POINT_N,
        "Bootstrap_N_Valid": int(len(tp_values)),
        "Bootstrap_Failures": int(failures),
        "Turning_Point_X_Bootstrap_Median": float(np.nanmedian(tp_values)),
        "Turning_Point_X_Bootstrap_P025": float(np.nanpercentile(tp_values, 2.5)),
        "Turning_Point_X_Bootstrap_P975": float(np.nanpercentile(tp_values, 97.5)),
        "Turning_Point_X_Bootstrap_SD": float(np.nanstd(tp_values, ddof=1)),
        "Shape_Mode": str(shape_series.mode().iloc[0]) if len(shape_series.mode()) else "",
        "Shape_Inverted_U_Share_pct": float((shape_series == "inverted-U").mean() * 100),
        "Shape_U_Shaped_Share_pct": float((shape_series == "U-shaped").mean() * 100),
        "Shape_Flat_or_Weak_Share_pct": float(shape_series.isin(["flat", "weak/non-monotonic"]).mean() * 100),
    })

    return rows



def mixed_gam_terms(n_predictors, n_smooth=2, n_splines=8):
    """Use smooth terms for the first n_smooth variables and linear terms for subsequent
    dummy variables.
    """
    expr = s(0, n_splines=n_splines)
    for i in range(1, min(n_smooth, n_predictors)):
        expr += s(i, n_splines=n_splines)
    for i in range(n_smooth, n_predictors):
        expr += l(i)
    return expr


def fit_gam_matrix_mixed(X, y, n_smooth=2):
    n_splines = 8 if len(y) >= 50 else 6
    return LinearGAM(
        mixed_gam_terms(X.shape[1], n_smooth=n_smooth, n_splines=n_splines),
        lam=5.0,
        max_iter=300,
    ).fit(X, y)


def cv_predictions_mixed(X, y, n_smooth=2):
    n = len(y)
    n_splits = min(CV_FOLDS, n)
    if n_splits < 3:
        return np.full(n, np.nan)

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    pred_all = np.full(n, np.nan)

    for train_idx, test_idx in kfold.split(X):
        gam = fit_gam_matrix_mixed(X[train_idx], y[train_idx], n_smooth=n_smooth)
        pred_all[test_idx] = gam.predict(X[test_idx])

    return pred_all


def curve_summary_for_model(gam, y, x_access, term=0):
    curve_x, curve_y, _, _ = sorted_partial_curve(gam, term, y)
    shape, left_slope, right_slope, change_x = curve_shape_from_derivative(curve_x, curve_y)
    if len(curve_x) == 0:
        return {
            "Curve_Shape": "unknown",
            "Turning_Point_X": np.nan,
            "Turning_Point_X_Percentile": np.nan,
            "Left_Slope_Mean": np.nan,
            "Right_Slope_Mean": np.nan,
            "Slope_Change_Point_X": np.nan,
            "Curve_Effect_Range_lnObesity": np.nan,
        }
    if shape == "inverted-U":
        idx = int(np.nanargmax(curve_y))
    elif shape == "U-shaped":
        idx = int(np.nanargmin(curve_y))
    else:
        idx = int(np.nanargmax(curve_y))
    tp_x = float(curve_x[idx])
    return {
        "Curve_Shape": shape,
        "Turning_Point_X": tp_x,
        "Turning_Point_X_Percentile": float((np.sum(x_access <= tp_x) / len(x_access)) * 100),
        "Left_Slope_Mean": left_slope,
        "Right_Slope_Mean": right_slope,
        "Slope_Change_Point_X": change_x,
        "Curve_Effect_Range_lnObesity": float(np.nanmax(curve_y) - np.nanmin(curve_y)),
    }


def regional_fe_robustness_rows(data, access_col, subset_name):
    """Compare the baseline s(Accessibility)+s(Development-PC1) model with a model adding
    linear continent dummy terms; export robustness tables.
    """
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, x_access, *_ = build_model_arrays(data, access_col)

    if len(y) < min_n:
        return rows

    dummies = pd.get_dummies(
        data2["Continent"].fillna("Unknown"),
        prefix="Continent",
        drop_first=True,
        dtype=float,
    )

    if dummies.shape[1] == 0:
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Status": "Skipped: only one continent category",
        })
        return rows

    X_fe = np.column_stack([X, dummies.to_numpy(dtype=float)])

    try:
        base_gam = fit_gam_matrix(X, y)
        base_pred = base_gam.predict(X)
        base_cv_pred = cv_predictions(X, y)
        base_metrics = metric_dict(y, base_pred, prefix="")
        base_cv_metrics = metric_dict(y, base_cv_pred, prefix="CV_")
        base_curve = curve_summary_for_model(base_gam, y, x_access, term=0)

        fe_gam = fit_gam_matrix_mixed(X_fe, y, n_smooth=2)
        fe_pred = fe_gam.predict(X_fe)
        fe_cv_pred = cv_predictions_mixed(X_fe, y, n_smooth=2)
        fe_metrics = metric_dict(y, fe_pred, prefix="")
        fe_cv_metrics = metric_dict(y, fe_cv_pred, prefix="CV_")
        fe_curve = curve_summary_for_model(fe_gam, y, x_access, term=0)

        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Continent_Dummy_Count": int(dummies.shape[1]),
            "Continent_Dummies": "; ".join(dummies.columns.tolist()),
            "Baseline_R2": base_metrics["R2"],
            "Baseline_CV_R2": base_cv_metrics["CV_R2"],
            "Continent_FE_R2": fe_metrics["R2"],
            "Continent_FE_CV_R2": fe_cv_metrics["CV_R2"],
            "Delta_CV_R2_FE_minus_Baseline": fe_cv_metrics["CV_R2"] - base_cv_metrics["CV_R2"],
            "Baseline_AIC": get_gam_stat(base_gam, "AIC"),
            "Continent_FE_AIC": get_gam_stat(fe_gam, "AIC"),
            "Baseline_GCV": get_gam_stat(base_gam, "GCV"),
            "Continent_FE_GCV": get_gam_stat(fe_gam, "GCV"),
            "Baseline_Curve_Shape": base_curve["Curve_Shape"],
            "Continent_FE_Curve_Shape": fe_curve["Curve_Shape"],
            "Curve_Shape_Consistent": base_curve["Curve_Shape"] == fe_curve["Curve_Shape"],
            "Baseline_Turning_Point_X": base_curve["Turning_Point_X"],
            "Continent_FE_Turning_Point_X": fe_curve["Turning_Point_X"],
            "Baseline_Turning_Point_X_Percentile": base_curve["Turning_Point_X_Percentile"],
            "Continent_FE_Turning_Point_X_Percentile": fe_curve["Turning_Point_X_Percentile"],
            "Baseline_Left_Slope_Mean": base_curve["Left_Slope_Mean"],
            "Baseline_Right_Slope_Mean": base_curve["Right_Slope_Mean"],
            "Continent_FE_Left_Slope_Mean": fe_curve["Left_Slope_Mean"],
            "Continent_FE_Right_Slope_Mean": fe_curve["Right_Slope_Mean"],
            "Baseline_Effect_Range_lnObesity": base_curve["Curve_Effect_Range_lnObesity"],
            "Continent_FE_Effect_Range_lnObesity": fe_curve["Curve_Effect_Range_lnObesity"],
            "Status": "OK",
        })
    except Exception as exc:
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Status": "Failed",
            "Error": str(exc),
        })

    return rows

def compute_extended_diagnostics(df, all_access_cols, gdp_groups):
    gam_term_rows = []
    turning_rows = []
    derivative_rows = []
    model_comparison_all_rows = []
    residual_diagnostic_rows = []
    country_residual_all_rows = []
    bootstrap_rows = []
    regional_fe_rows = []

    subset_specs = [("All_Countries", df)]
    for group in gdp_groups:
        subset_specs.append((group, df[df["GDP_Group"] == group].copy()))

    for access_col in all_access_cols:
        for subset_name, subset_df in subset_specs:
            try:
                data2, X, y, *_ = build_model_arrays(subset_df, access_col)
                if len(y) < subset_min_n(subset_name):
                    continue

                gam_term_rows.extend(smooth_term_diagnostics(subset_df, access_col, subset_name))
                turning_rows.extend(turning_point_row(subset_df, access_col, subset_name))
                derivative_rows.extend(derivative_test_row(subset_df, access_col, subset_name))
                model_comparison_all_rows.extend(model_comparison_rows(subset_df, access_col, subset_name))
                residual_rows_tmp, country_rows_tmp = residual_rows(subset_df, access_col, subset_name)
                residual_diagnostic_rows.extend(residual_rows_tmp)
                country_residual_all_rows.extend(country_rows_tmp)
                bootstrap_rows.extend(bootstrap_turning_point_rows(subset_df, access_col, subset_name))
                regional_fe_rows.extend(regional_fe_robustness_rows(subset_df, access_col, subset_name))
            except Exception as exc:
                # Diagnostic failures do not interrupt figure or summary-table output.
                gam_term_rows.append({
                    "Access_Type": ACCESS_SHORT_NAME.get(access_col, access_col),
                    "Subset": subset_name,
                    "Term": "Extended_Diagnostics_Failed",
                    "Error": str(exc),
                })

    return {
        "GAM_Term_Diagnostics": pd.DataFrame(gam_term_rows),
        "Turning_Point_Table": pd.DataFrame(turning_rows),
        "Derivative_Test_Table": pd.DataFrame(derivative_rows),
        "Model_Comparison_Table": pd.DataFrame(model_comparison_all_rows),
        "Residual_Diagnostics": pd.DataFrame(residual_diagnostic_rows),
        "Country_Residuals": pd.DataFrame(country_residual_all_rows),
        "Turning_Point_Bootstrap_Table": pd.DataFrame(bootstrap_rows),
        "Regional_FE_Robustness_Table": pd.DataFrame(regional_fe_rows),
    }


def save_extended_diagnostics(diagnostics):
    for name, df in diagnostics.items():
        out_csv = os.path.join(TABLE_DIR, f"{name}.csv")
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"Saved: {out_csv}")


# =============================================================================
# 8. Independent contributions and collinearity
# =============================================================================

def independent_contribution_rows(data, access_col, subset_name):
    x_access = raw_access_vector(data, access_col)
    development = data["Development_PC1"].to_numpy()
    vehicle = data["Log_Vehicle_Ownership"].to_numpy()
    y = data["Target_Y"].to_numpy()

    full_X = np.column_stack([x_access, development])
    valid = np.isfinite(full_X).all(axis=1) & np.isfinite(y)

    full_X = full_X[valid]
    y = y[valid]

    if len(y) < 3:
        return []

    full_cv = cross_validated_metrics(full_X, y)
    full_gam = fit_gam_matrix(full_X, y)
    full_r2 = r2_score(y, full_gam.predict(full_X))

    variable_names = [
        ACCESS_NAME_MAP[access_col],
        "Development-PC1",
    ]

    rows = []

    for i, variable in enumerate(variable_names):
        reduced_X = full_X[:, [j for j in range(full_X.shape[1]) if j != i]]
        reduced_cv = cross_validated_metrics(reduced_X, y)
        reduced_gam = fit_gam_matrix(reduced_X, y)
        reduced_r2 = r2_score(y, reduced_gam.predict(reduced_X))

        delta_cv = full_cv["CV_R2"] - reduced_cv["CV_R2"]
        delta_r2 = full_r2 - reduced_r2
        share = (
            delta_cv / full_cv["CV_R2"] * 100
            if np.isfinite(full_cv["CV_R2"]) and full_cv["CV_R2"] != 0
            else np.nan
        )

        rows.append(
            {
                "Section": "Independent_Contribution",
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Variable": variable,
                "N": len(y),
                "Full_Model_R2": full_r2,
                "Full_Model_CV_R2": full_cv["CV_R2"],
                "Reduced_Model_R2": reduced_r2,
                "Reduced_Model_CV_R2": reduced_cv["CV_R2"],
                "Independent_Contribution_R2": delta_r2,
                "Independent_Contribution_CV_R2": delta_cv,
                "Contribution_Share_of_Full_CV_R2_pct": share,
            }
        )

    return rows


def compute_vif_table(df, columns):
    X = df[columns].copy().astype(float)

    rows = []
    for col in columns:
        y = X[col].to_numpy()
        X_other = X.drop(columns=[col]).to_numpy()

        if X_other.shape[1] == 0:
            r2 = np.nan
            vif = np.nan
        else:
            model = LinearRegression().fit(X_other, y)
            r2 = model.score(X_other, y)
            vif = np.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2)

        rows.append(
            {
                "Variable": col,
                "R2_against_others": r2,
                "VIF": vif,
            }
        )

    return pd.DataFrame(rows)


def collinearity_rows(data, access_col, subset_name):
    if subset_name != "All_Countries":
        return []

    tmp = data.copy()
    tmp["Access_Var"] = raw_access_vector(tmp, access_col)

    cols = ["Access_Var", "Development_PC1"]
    tmp = tmp.dropna(subset=cols)

    if len(tmp) < 10:
        return []

    pearson = tmp[cols].corr(method="pearson")
    spearman = tmp[cols].corr(method="spearman")
    vif_df = compute_vif_table(tmp, cols)

    name_map = {
        "Access_Var": ACCESS_NAME_MAP[access_col],
        "Development_PC1": "Development-PC1",
    }

    rows = []
    for i, col_i in enumerate(cols):
        for j, col_j in enumerate(cols):
            if j <= i:
                continue
            rows.append(
                {
                    "Section": "Collinearity_Pairwise",
                    "Access_Type": ACCESS_SHORT_NAME[access_col],
                    "Subset": subset_name,
                    "Variable_1": name_map[col_i],
                    "Variable_2": name_map[col_j],
                    "Pearson_r": pearson.loc[col_i, col_j],
                    "Spearman_r": spearman.loc[col_i, col_j],
                    "N": len(tmp),
                }
            )

    for _, row in vif_df.iterrows():
        rows.append(
            {
                "Section": "Collinearity_VIF",
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Variable_1": name_map[row["Variable"]],
                "Variable_2": "",
                "Pearson_r": np.nan,
                "Spearman_r": np.nan,
                "R2_against_others": row["R2_against_others"],
                "VIF": row["VIF"],
                "N": len(tmp),
            }
        )

    return rows


# =============================================================================
# 8. Plot
# =============================================================================

def bubble_sizes(values, reference_values=None):
    values = np.asarray(values, dtype=float)
    if reference_values is None:
        reference_values = values
    reference_values = np.asarray(reference_values, dtype=float)
    reference_values = reference_values[np.isfinite(reference_values)]

    if reference_values.size == 0:
        return np.full(values.shape, 70.0)

    low, high = np.nanpercentile(reference_values, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 70.0)

    clipped = np.clip(values, low, high)
    return 20 + (clipped - low) / (high - low) * 90


def add_gdp_vehicle_legend(ax, subset_name, marker_map, vehicle_values):
    vehicle_values = np.asarray(vehicle_values, dtype=float)
    vehicle_values = vehicle_values[np.isfinite(vehicle_values)]

    if vehicle_values.size == 0:
        vehicle_levels = np.array([100, 300, 600], dtype=float)
    else:
        vehicle_levels = np.nanpercentile(vehicle_values, [25, 50, 75])

    size_levels = bubble_sizes(vehicle_levels, reference_values=vehicle_values)

    def marker_size(area):
        return np.sqrt(area) * 0.62

    label_map = {
        "High_GDP": "High GDP",
        "Medium_GDP": "Medium GDP",
        "Low_GDP": "Low GDP",
    }

    if subset_name == "All_Countries":
        groups = ["High_GDP", "Medium_GDP", "Low_GDP"]
    else:
        groups = [subset_name]

    handles = []
    for group in groups:
        handles.append(Line2D([], [], linestyle="none", marker="", label=label_map[group]))
        for vehicle_value, area in zip(vehicle_levels, size_levels):
            handles.append(
                Line2D(
                    [0], [0],
                    marker=marker_map[group],
                    linestyle="none",
                    markerfacecolor="lightgray",
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=marker_size(area),
                    label=f"{vehicle_value:.0f}",
                )
            )

    ncol = 3 if subset_name == "All_Countries" else 1
    legend = ax.legend(
        handles=handles,
        ncol=ncol,
        loc="lower right",
        bbox_to_anchor=(0.993, 0.02),
        frameon=True,
        title="GDP group / log(Vehicle + 1)",
        title_fontproperties={"weight": "bold", "size": 8.6},
        fontsize=7.4,
        borderpad=0.5,
        handletextpad=0.35,
        columnspacing=1.0,
        labelspacing=0.36,
        handlelength=1.0,
        handleheight=1.12,
    )

    texts = legend.get_texts()
    header_indices = [0, 4, 8] if ncol == 3 else [0]
    for idx in header_indices:
        if idx < len(texts):
            texts[idx].set_fontweight("bold")
    legend.get_frame().set_alpha(0.95)


def draw_side_panel(ax, x, y, data, gam, term, title, xlabel, curve_x_transform=None):
    for continent, color in CONTINENT_COLORS.items():
        mask = (data["Continent"] == continent).to_numpy()
        if mask.any():
            ax.scatter(
                x[mask],
                y[mask],
                c=color,
                s=18,
                alpha=0.70,
                edgecolors="none",
                zorder=2,
            )

    curve_x, curve_y, lower, upper = partial_curve(gam, term, y)
    if curve_x_transform is not None:
        curve_x = curve_x_transform(curve_x)

    ax.plot(curve_x, curve_y, color="black", linewidth=2.6, zorder=4)
    ax.fill_between(curve_x, lower, upper, color="gray", alpha=0.28, zorder=3)

    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.2, labelpad=2)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.5)


def plot_mega_panel(
    df,
    access_col,
    subset_name,
    output_path,
    scheme_title,
    continent_fe=False,
):
    """Plot a top accessibility histogram, central scatter plot of accessibility versus
    log(obesity) with a GAM partial curve, and right-hand obesity histogram.
    continent_fe=False uses s(Accessibility)+s(Development-PC1); True adds continent
    dummy terms. Fit the original outcome, consistent with
    Regional_FE_Robustness_Table.csv, rather than a residualized outcome.
    """
    required = [
        "Target_Y", access_col, "Development_PC1",
        "Motor_Vehicles_Per_1000", "Continent", "GDP_Group",
    ]

    data = df.dropna(subset=required).copy()

    min_n = (
        MIN_SAMPLE_SIZE_OVERALL
        if subset_name == "All_Countries"
        else MIN_SAMPLE_SIZE_SUBGROUP
    )

    if len(data) < min_n:
        print(f"样本不足，跳过：{access_col} | {subset_name} | N={len(data)}")
        return None, [], []

    x_access = raw_access_vector(data, access_col)
    development = data["Development_PC1"].to_numpy()
    vehicle_log = data["Log_Vehicle_Ownership"].to_numpy()
    vehicle_raw = data["Motor_Vehicles_Per_1000"].to_numpy()
    y = data["Target_Y"].to_numpy()

    X = np.column_stack([x_access, development])
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    data = data.loc[valid].copy()
    x_access = x_access[valid]
    development = development[valid]
    vehicle_log = vehicle_log[valid]
    vehicle_raw = vehicle_raw[valid]
    y = y[valid]
    X = X[valid]

    if len(data) < min_n:
        print(f"有效样本不足，跳过：{access_col} | {subset_name} | N={len(data)}")
        return None, [], []

    # =====================================================================
    # Fit the model.
    # ---------------------------------------------------------------------
    # continent_fe=False: baseline model.
    # continent_fe=True: full continent fixed-effects model, consistent with the robustness table.
    # Use the Continent_FE_R2 and Continent_FE_CV_R2 definitions in Regional_FE_Robustness_Table.csv.
    # R² describes fit to the original Target_Y.
    # It does not describe fit to continent-residualized Target_Y_FE.
    # =====================================================================
    if continent_fe:
        continent_dummies = pd.get_dummies(
            data["Continent"].fillna("Unknown"),
            prefix="Continent",
            drop_first=True,
            dtype=float,
        )

        if continent_dummies.shape[1] == 0:
            print(f"洲固定效应类别不足，跳过：{access_col} | {subset_name}")
            return None, [], []

        X_model = np.column_stack([X, continent_dummies.to_numpy(dtype=float)])
        gam = fit_gam_matrix_mixed(X_model, y, n_smooth=2)
        pred = gam.predict(X_model)
        full_r2 = r2_score(y, pred)
        cv_pred = cv_predictions_mixed(X_model, y, n_smooth=2)
        cv_metrics = metric_dict(y, cv_pred, prefix="CV_")
        model_label = "Continent FE GAM"

        # Skip duplicate drop-one-out contribution and collinearity tables for the FE figure.
        contribution_rows = []
        collinearity = []
    else:
        gam = fit_gam_matrix(X, y)
        pred = gam.predict(X)
        full_r2 = r2_score(y, pred)
        cv_metrics = cross_validated_metrics(X, y)
        model_label = "Full GAM"

        contribution_rows = independent_contribution_rows(data, access_col, subset_name)
        collinearity = collinearity_rows(data, access_col, subset_name)

    # =========================================================================
    # CVD-style layout: top histogram + main GAM plot + right histogram only
    # =========================================================================
    fig = plt.figure(figsize=SVG_FIGSIZE, dpi=SVG_DPI, facecolor="white")
    outer = GridSpec(
        2, 2,
        width_ratios=[MAIN_W, RHIST_W],
        height_ratios=[TOP_H, MAIN_H],
        wspace=0.16,
        hspace=0.12,
        figure=fig,
    )

    ax_hist_x = fig.add_subplot(outer[0, 0])
    ax_main = fig.add_subplot(outer[1, 0])
    ax_hist_y = fig.add_subplot(outer[1, 1], sharey=ax_main)

    norm_dev = mcolors.Normalize(
        vmin=np.nanmin(development),
        vmax=np.nanmax(development),
    )
    scalar_dev = cm.ScalarMappable(norm=norm_dev, cmap="turbo")
    scalar_dev.set_array([])

    marker_map = {
        "High_GDP": "s",
        "Medium_GDP": "o",
        "Low_GDP": "^",
    }

    groups = data["GDP_Group"].to_numpy()

    # Marker area represents log(vehicle + 1), as in the source obesity analysis.
    point_sizes = bubble_sizes(
        vehicle_log,
        reference_values=df["Log_Vehicle_Ownership"].dropna().to_numpy(),
    )

    if subset_name == "All_Countries":
        for group, marker in marker_map.items():
            mask = groups == group
            if mask.any():
                ax_main.scatter(
                    x_access[mask],
                    y[mask],
                    c=development[mask],
                    cmap="turbo",
                    norm=norm_dev,
                    s=point_sizes[mask],
                    marker=marker,
                    alpha=0.78,
                    edgecolors="white",
                    linewidth=0.45,
                    zorder=2,
                )
    else:
        marker = marker_map[subset_name]
        ax_main.scatter(
            x_access,
            y,
            c=development,
            cmap="turbo",
            norm=norm_dev,
            s=point_sizes,
            marker=marker,
            alpha=0.78,
            edgecolors="white",
            linewidth=0.45,
            zorder=2,
        )

    curve_x, curve_y, lower, upper = partial_curve(gam, term=0, y=y)
    ax_main.plot(curve_x, curve_y, color="black", linewidth=2.8, zorder=4)
    ax_main.fill_between(curve_x, lower, upper, color="gray", alpha=0.24, zorder=3)

    ax_main.text(
        0.04,
        0.96,
        f"{model_label} $R^2$ = {full_r2:.2f}\nCV $R^2$ = {cv_metrics['CV_R2']:.2f}\n$N$ = {len(data)}",
        transform=ax_main.transAxes,
        ha="left",
        va="top",
        fontsize=13.2,
        fontweight="bold",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.72,
            boxstyle="round,pad=0.22",
        ),
    )

    # Top histogram with gradient colours.
    _, bins_x, patches_x = ax_hist_x.hist(
        x_access,
        bins=HIST_BINS,
        edgecolor="white",
        linewidth=0.5,
    )
    norm_x = mcolors.Normalize(vmin=bins_x.min(), vmax=bins_x.max())
    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(cm.turbo(norm_x(value)))
        patch.set_alpha(0.95)

    ax_hist_x.set_title(ACCESS_NAME_MAP[access_col], fontsize=11.5, fontweight="bold")
    ax_hist_x.set_xlabel(
        "Composite accessibility index"
        if access_col == "Composite_Accessibility"
        else "Log(Accessibility + 1)",
        fontsize=9,
    )
    ax_hist_x.set_ylabel("Country count", fontsize=9)
    ax_hist_x.spines["top"].set_visible(False)
    ax_hist_x.spines["right"].set_visible(False)

    # Right-hand histogram with gradient colours.
    _, bins_y, patches_y = ax_hist_y.hist(
        y,
        bins=HIST_BINS,
        orientation="horizontal",
        edgecolor="white",
        linewidth=0.5,
    )
    norm_y = mcolors.Normalize(vmin=bins_y.min(), vmax=bins_y.max())
    for value, patch in zip(bins_y[:-1], patches_y):
        rgba = list(cm.turbo(norm_y(value)))
        dark_factor = 0.82
        rgba[0] *= dark_factor   # R
        rgba[1] *= dark_factor   # G
        rgba[2] *= dark_factor   # B
        patch.set_facecolor(tuple(rgba))
        patch.set_alpha(0.95)

    ax_hist_y.set_title("Obesity rate\n(ln)", fontsize=11.2, fontweight="bold")
    ax_hist_y.set_xlabel("Country count", fontsize=9)
    ax_hist_y.spines["top"].set_visible(False)
    ax_hist_y.spines["right"].set_visible(False)

    ax_main.set_xlabel(
        "Composite Sports Accessibility Index"
        if access_col == "Composite_Accessibility"
        else f"{ACCESS_NAME_MAP[access_col]}, log(x+1)",
        fontsize=13,
        fontweight="bold",
    )
    ax_main.set_ylabel("Obesity Rate (ln)", fontsize=13, fontweight="bold")
    ax_main.grid(True, linestyle="--", alpha=0.35)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    plt.subplots_adjust(bottom=0.15)
    fig.canvas.draw()

    main_box = ax_main.get_position()
    cbar_ax = fig.add_axes([main_box.x0, 0.06, main_box.width, 0.012])
    cbar = fig.colorbar(scalar_dev, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Development-PC1", fontsize=11, fontweight="bold")

    add_gdp_vehicle_legend(ax_main, subset_name, marker_map, vehicle_log)

    if subset_name == "All_Countries":
        if continent_fe:
            title = (
                f"Global Obesity and {ACCESS_NAME_MAP[access_col]}\n"
                f"Continent fixed-effect model: Accessibility + Development-PC1 "
                f"(GDP + Urbanization + Vehicle ownership) + Continent FE"
            )
        else:
            title = (
                f"Global Obesity and {ACCESS_NAME_MAP[access_col]}\n"
                f"Model: Accessibility + Development-PC1 (GDP + Urbanization + Vehicle ownership)"
            )
    else:
        group_label = {
            "High_GDP": "High GDP countries",
            "Medium_GDP": "Medium GDP countries",
            "Low_GDP": "Low GDP countries",
        }[subset_name]

        if continent_fe:
            title = (
                f"Obesity and {ACCESS_NAME_MAP[access_col]}\n"
                f"Continent fixed-effect model | {group_label}"
            )
        else:
            title = (
                f"Obesity and {ACCESS_NAME_MAP[access_col]}\n"
                f"{scheme_title} | {group_label}"
            )

    fig.suptitle(title, fontsize=16.0, fontweight="bold", y=0.975)

    save_clean_svg(fig, output_path)
    print(f"Saved: {output_path}")

    figure_row = {
        "Section": "Figure",
        "Figure_Name": os.path.basename(output_path),
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": "All_Countries_Continent_FE" if continent_fe and subset_name == "All_Countries" else subset_name,
        "Model_Type": "Continent_FE_GAM" if continent_fe else "Baseline_GAM",
        "N": len(data),
        "Full_GAM_R2_InSample": full_r2,
        "CV_R2": cv_metrics["CV_R2"],
        "CV_RMSE": cv_metrics["CV_RMSE"],
        "CV_MAE": cv_metrics["CV_MAE"],
        "Median_Vehicle_Ownership": float(np.nanmedian(vehicle_raw)),
    }

    return figure_row, contribution_rows, collinearity


# =============================================================================
# 9. Export tables
# =============================================================================

def save_basic_table_png(df, cols, title, out_path, fmt_map=None, fontsize=8.5, width=18):
    show_df = df[cols].copy()

    if fmt_map:
        for col, fmt in fmt_map.items():
            if col in show_df.columns:
                show_df[col] = show_df[col].map(lambda value: fmt(value) if pd.notna(value) else "")

    fig_height = max(4.8, 0.42 * (len(show_df) + 3))
    fig, ax = plt.subplots(figsize=(width, fig_height), dpi=300)
    ax.axis("off")

    table = ax.table(
        cellText=show_df.values,
        colLabels=show_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.25)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#d9edf7")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f7")

    ax.set_title(title, fontsize=14.5, fontweight="bold", pad=12)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_collinearity_png(df):
    pair_df = df[df["Section"] == "Collinearity_Pairwise"].copy()
    vif_df = df[df["Section"] == "Collinearity_VIF"].copy()

    if not pair_df.empty:
        out = os.path.join(TABLE_DIR, "Collinearity_Pairwise_Table.png")
        save_basic_table_png(
            pair_df,
            ["Access_Type", "Variable_1", "Variable_2", "Pearson_r", "Spearman_r", "N"],
            "Collinearity check: pairwise correlations",
            out,
            fmt_map={
                "Pearson_r": lambda v: f"{v:.3f}",
                "Spearman_r": lambda v: f"{v:.3f}",
            },
            fontsize=8.2,
            width=14,
        )

    if not vif_df.empty:
        out = os.path.join(TABLE_DIR, "Collinearity_VIF_Table.png")
        save_basic_table_png(
            vif_df,
            ["Access_Type", "Variable_1", "R2_against_others", "VIF", "N"],
            "Collinearity check: VIF",
            out,
            fmt_map={
                "R2_against_others": lambda v: f"{v:.3f}",
                "VIF": lambda v: f"{v:.3f}",
            },
            fontsize=8.2,
            width=12,
        )


def save_summary_outputs(summary_rows, figure_rows, contribution_rows, collinearity_rows, model_data, pca, loadings, pca_columns):
    summary_df = pd.DataFrame(summary_rows + figure_rows)
    figure_df = pd.DataFrame(figure_rows)
    contribution_df = pd.DataFrame(contribution_rows)
    collinearity_df = pd.DataFrame(collinearity_rows)

    summary_csv = os.path.join(TABLE_DIR, "Analysis_Summary.csv")
    figure_csv = os.path.join(TABLE_DIR, "Figure_Summary.csv")
    contribution_csv = os.path.join(TABLE_DIR, "Independent_Contribution_Table.csv")
    collinearity_csv = os.path.join(TABLE_DIR, "Collinearity_Check.csv")
    model_data_csv = os.path.join(TABLE_DIR, "Model_Data.csv")
    pca_csv = os.path.join(TABLE_DIR, "Development_PC1_Loadings.csv")

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    figure_df.to_csv(figure_csv, index=False, encoding="utf-8-sig")
    contribution_df.to_csv(contribution_csv, index=False, encoding="utf-8-sig")
    collinearity_df.to_csv(collinearity_csv, index=False, encoding="utf-8-sig")
    model_data.to_csv(model_data_csv, index=False, encoding="utf-8-sig")

    pca_df = pd.DataFrame(
        {
            "Variable": pca_columns,
            "PC1_Loading": loadings,
            "PC1_Explained_Variance": pca.explained_variance_ratio_[0],
        }
    )
    pca_df.to_csv(pca_csv, index=False, encoding="utf-8-sig")

    print(f"Saved: {summary_csv}")
    print(f"Saved: {figure_csv}")
    print(f"Saved: {contribution_csv}")
    print(f"Saved: {collinearity_csv}")
    print(f"Saved: {model_data_csv}")
    print(f"Saved: {pca_csv}")

    if not figure_df.empty:
        save_basic_table_png(
            figure_df,
            ["Figure_Name", "Access_Type", "Subset", "N", "Full_GAM_R2_InSample", "CV_R2", "CV_RMSE", "CV_MAE", "Median_Vehicle_Ownership"],
            "Obesity figure summary",
            os.path.join(TABLE_DIR, "Figure_Summary.svg"),
            fmt_map={
                "Full_GAM_R2_InSample": lambda v: f"{v:.3f}",
                "CV_R2": lambda v: f"{v:.3f}",
                "CV_RMSE": lambda v: f"{v:.3f}",
                "CV_MAE": lambda v: f"{v:.3f}",
                "Median_Vehicle_Ownership": lambda v: f"{v:.1f}",
            },
            fontsize=8,
            width=20,
        )

    if not contribution_df.empty:
        save_basic_table_png(
            contribution_df,
            [
                "Access_Type",
                "Subset",
                "Variable",
                "N",
                "Full_Model_CV_R2",
                "Reduced_Model_CV_R2",
                "Independent_Contribution_CV_R2",
                "Contribution_Share_of_Full_CV_R2_pct",
            ],
            "Independent contribution of model variables (drop-one-out CV R²)",
            os.path.join(TABLE_DIR, "Independent_Contribution_Table.png"),
            fmt_map={
                "Full_Model_CV_R2": lambda v: f"{v:.3f}",
                "Reduced_Model_CV_R2": lambda v: f"{v:.3f}",
                "Independent_Contribution_CV_R2": lambda v: f"{v:.3f}",
                "Contribution_Share_of_Full_CV_R2_pct": lambda v: f"{v:.1f}%",
            },
            fontsize=8,
            width=18,
        )

    if not collinearity_df.empty:
        save_collinearity_png(collinearity_df)


# =============================================================================
# 10. Main workflow
# =============================================================================


def nutrition_sensitivity_rows(df, access_col="Composite_Accessibility"):
    """Fit the primary model and an undernourishment sensitivity analysis."""
    required = ["Target_Y", access_col, "Development_PC1", "Undernourishment_Rate"]
    data = df.dropna(subset=required).copy()
    x = raw_access_vector(data, access_col)
    d = data["Development_PC1"].to_numpy(dtype=float)
    n = data["Undernourishment_Rate"].to_numpy(dtype=float)
    y = data["Target_Y"].to_numpy(dtype=float)
    models = {
        "Main_Accessibility_plus_Development_PC1": np.column_stack([x, d]),
        "Sensitivity_plus_Undernourishment": np.column_stack([x, d, n]),
    }
    valid = np.isfinite(y)
    for X in models.values():
        valid &= np.isfinite(X).all(axis=1)
    y = y[valid]
    rows = []
    for name, X in models.items():
        X = X[valid]
        if len(y) < MIN_SAMPLE_SIZE_OVERALL:
            continue
        try:
            gam = fit_gam_matrix(X, y)
            pred = gam.predict(X)
            cv_pred = cv_predictions_gam(X, y)
            m = metric_dict(y, pred)
            cv = metric_dict(y, cv_pred, prefix="CV_")
            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Model": name, "N": len(y),
                "R2": m["R2"], "CV_R2": cv["CV_R2"],
                "RMSE": m["RMSE"], "CV_RMSE": cv["CV_RMSE"],
                "AIC": get_gam_stat(gam, "AIC"),
                "GCV": get_gam_stat(gam, "GCV"),
            })
        except Exception as exc:
            print(f"Nutrition sensitivity failed: {name}: {exc}")
    return rows

def main():
    print("=" * 100)
    print("Obesity GAM with separated vehicle ownership and CVD-style 16-figure output")
    print("=" * 100)

    df, summary_rows, pca, loadings, pca_columns = load_and_prepare()

    scheme_title = (
        "Model: Accessibility + Development-PC1 "
        "(GDP + Urbanization + Vehicle ownership)"
    )

    figure_rows = []
    contribution_rows = []
    collinearity_all_rows = []

    # =========================================================================
    # Use the common CVD output structure.
    # Four accessibility measures × four groups (all/high/medium/low GDP) = 16 figures.
    #
    # Additional group figures.
    #   Figure_Composite_High_GDP.png
    #   Figure_Composite_Medium_GDP.png
    #   Figure_Composite_Low_GDP.svg
    # =========================================================================
    all_access_cols = [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    gdp_groups = ["High_GDP", "Medium_GDP", "Low_GDP"]

    for access_col in all_access_cols:
        short = ACCESS_SHORT_NAME[access_col]

        # ---------------------------------------------------------------------
        # 1. All-country figure
        # ---------------------------------------------------------------------
        if access_col == "Composite_Accessibility":
            overall_filename = "Figure_00_Composite_All_Countries.svg"
        else:
            overall_filename = f"Figure_{short}_All_Countries.svg"

        overall_path = os.path.join(FIG_DIR, overall_filename)

        figure_row, rows, col_rows = plot_mega_panel(
            df=df,
            access_col=access_col,
            subset_name="All_Countries",
            output_path=overall_path,
            scheme_title=scheme_title,
        )

        if figure_row is not None:
            figure_rows.append(figure_row)
            contribution_rows.extend(rows)
            collinearity_all_rows.extend(col_rows)

        # ---------------------------------------------------------------------
        # 2. GDP-group figures, including composite accessibility
        # ---------------------------------------------------------------------
        for group in gdp_groups:
            subset_df = df[df["GDP_Group"] == group].copy()

            subgroup_path = os.path.join(
                FIG_DIR,
                f"Figure_{short}_{group}.svg",
            )

            figure_row, rows, col_rows = plot_mega_panel(
                df=subset_df,
                access_col=access_col,
                subset_name=group,
                output_path=subgroup_path,
                scheme_title=scheme_title,
            )

            if figure_row is not None:
                figure_rows.append(figure_row)
                contribution_rows.extend(rows)
                collinearity_all_rows.extend(col_rows)

    # -------------------------------------------------------------------------
    # 3. Continent fixed-effects figure
    # Use the same layout as plot_mega_panel().
    # Model: s(Accessibility) + s(Development-PC1) + continent fixed effects.
    # Figure R² must match the corresponding robustness-table estimate.
    # Use Composite / All_Countries / Continent_FE_R2 in Regional_FE_Robustness_Table.csv.
    # -------------------------------------------------------------------------
    fe_path = os.path.join(FIG_DIR, "Figure_Continent_FE_Composite_All_Countries.svg")
    fe_figure_row, fe_rows, fe_col_rows = plot_mega_panel(
        df=df,
        access_col="Composite_Accessibility",
        subset_name="All_Countries",
        output_path=fe_path,
        scheme_title=scheme_title,
        continent_fe=True,
    )

    if fe_figure_row is not None:
        figure_rows.append(fe_figure_row)
        contribution_rows.extend(fe_rows)
        collinearity_all_rows.extend(fe_col_rows)

    # -------------------------------------------------------------------------
    # Export additional diagnostics as tables.
    # -------------------------------------------------------------------------
    print("\n开始输出新增统计诊断表……")
    extended_diagnostics = compute_extended_diagnostics(
        df=df,
        all_access_cols=all_access_cols,
        gdp_groups=gdp_groups,
    )
    save_extended_diagnostics(extended_diagnostics)

    save_summary_outputs(
        summary_rows=summary_rows,
        figure_rows=figure_rows,
        contribution_rows=contribution_rows,
        collinearity_rows=collinearity_all_rows,
        model_data=df,
        pca=pca,
        loadings=loadings,
        pca_columns=pca_columns,
    )

    print("\n全部完成")
    sensitivity_rows = []
    for _access_col in [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]:
        sensitivity_rows.extend(nutrition_sensitivity_rows(df, _access_col))
    if sensitivity_rows:
        pd.DataFrame(sensitivity_rows).to_csv(
            os.path.join(TABLE_DIR, "Nutrition_Sensitivity_Analysis.csv"),
            index=False, encoding="utf-8-sig"
        )

    print(f"输出目录：{OUTPUT_DIR}")
    print(f"主图目录：{FIG_DIR}")
    print(f"表格目录：{TABLE_DIR}")
    print(f"成功生成主图数：{len(figure_rows)}（目标 17：16张主图 + 1张洲固定效应主图）")
    print(f"独立贡献记录数：{len(contribution_rows)}")
    print(f"共线性检查记录数：{len(collinearity_all_rows)}")

    if len(figure_rows) < 17:
        print(
            "注意：实际生成图数少于 17，通常是某些 GDP 分组样本量不足，"
            "被 plot_mega_panel() 自动跳过。"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行错误：{exc}")
        import traceback
        traceback.print_exc()
