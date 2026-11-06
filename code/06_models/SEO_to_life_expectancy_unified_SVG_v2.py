#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze life expectancy-accessibility associations using Development-PC1 = PCA[log(GDP),
Urbanization, log(Vehicle ownership + 1)]. Nutrition and UHC are sensitivity covariates
only. Read composite accessibility from Composite_Accessibility in
national_accessibility_with_CSEOA.xlsx. Model: LifeExpectancy = s(Accessibility) +
s(Development_PC1). Report full-model R². Export composite and intensity-specific
figures, GDP-group figures, Figure_Summary.csv/.png, Pearson_correlation.png and
Spearman_correlation.svg. Population density is excluded from merging, models, marker
sizes, legends, summary tables and correlations. All-country figures use fixed marker
sizes and GDP-group shapes; stratified figures show the corresponding group shape.
"""

import os
import re
import math
import warnings
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from matplotlib.gridspec import GridSpec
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
PATH_LIFE = (
    "D:\\科研小组\\数据\\数据来源\\hale_data.csv"
)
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
# Nutrition and UHC are sensitivity covariates only; exclude them from the primary Development-PC1.
PATH_NUTRITION = (
    "D:\\科研小组\\数据\\数据来源\\2022年营养不足率.csv"
)
PATH_UHC = (
    "D:\\科研小组\\数据\\数据来源\\2022-UHC数据.csv"
)

# Output directory.
OUTPUT_DIR = (
    "D:\\科研小组\\代码\\画图\\统一画图\\life_expectancy_unified_PC1_sensitivity"
)
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
HEATMAP_DIR = os.path.join(OUTPUT_DIR, "heatmaps")
for directory in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, HEATMAP_DIR]:
    os.makedirs(directory, exist_ok=True)

# Years, groups and statistical parameters.
TARGET_YEAR = 2022
MIN_SAMPLE_SIZE_OVERALL = 30
MIN_SAMPLE_SIZE_SUBGROUP = 15
CV_FOLDS = 5
CV_RANDOM_STATE = 42
GDP_THRESHOLDS = [4466, 13845]

# Primary Development-PC1: GDP, urbanization and vehicle ownership.
DEVELOPMENT_PC1_VARIABLES = [
    "Log_GDP",
    "Urbanization_Rate",
    "Log_Vehicle_Ownership",
]

# Fixed composite accessibility weights.
ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}

# SVG and layout settings shared with panels c/d.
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



# Accessibility fields and display labels.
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

# Standardize country names across data sources.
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
    "africa", "asia", "europe", "america", "income", "oecd", "world",
    "union", "region", "caribbean", "pacific", "middle east", "north africa",
    "sub-saharan", "small states", "least developed", "landlocked",
    "euro area", "demographic dividend", "ida", "ibrd", "not classified",
]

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

    best_match, best_ratio = None, 0.90
    for key, value in COUNTRY_MAPPING.items():
        ratio = SequenceMatcher(None, original.lower(), key.lower()).ratio()
        if ratio > best_ratio:
            best_match, best_ratio = value, ratio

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
        if any(k in text for k in keywords) and not any(k in text for k in exclude):
            return col
    return None


def safe_filename(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))


# =============================================================================
# 4. Read data
# =============================================================================

def load_world_bank(path, value_name):
    df = robust_read_csv(path, skiprows=4)
    year = str(TARGET_YEAR)

    if year not in df.columns:
        candidates = [c for c in df.columns if str(c).strip() == year]
        if not candidates:
            raise ValueError(f"{path} 中找不到 {year} 列。")
        year = candidates[0]

    out = df[["Country Name", year]].copy()
    out.columns = ["Standard_Country", value_name]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")

    out = out[
        (~out["Standard_Country"].apply(is_region))
        & out[value_name].notna()
    ]

    return out.groupby("Standard_Country", as_index=False)[value_name].mean()


def load_life_expectancy():
    out = load_world_bank(PATH_LIFE, "LifeExpectancy")
    return out[out["LifeExpectancy"].between(1, 100, inclusive="both")]


def load_gdp():
    out = load_world_bank(PATH_GDP, "GDP_per_capita_USD")
    return out[out["GDP_per_capita_USD"] > 0]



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
    raw = robust_read_csv(PATH_ACCESS)
    cols = {str(c).lower().strip(): c for c in raw.columns}

    country_col = cols.get("country")
    type_col = cols.get("facility_type", cols.get("type"))
    value_col = cols.get("national_weighted_access", cols.get("value"))
    continent_col = cols.get("continent")
    population_col = cols.get("total_population")

    if not all([country_col, type_col, value_col]):
        raise ValueError("无法识别可达性文件中的国家、设施类型或可达性数值列。")

    selected = [country_col, type_col, value_col]
    names = ["Standard_Country", "Facility_Type", "Access_Value"]

    if continent_col:
        selected.append(continent_col)
        names.append("Continent")

    if population_col:
        selected.append(population_col)
        names.append("Total_Population")

    df = raw[selected].copy()
    df.columns = names

    if "Continent" not in df:
        df["Continent"] = "Unknown"

    df["Standard_Country"] = df["Standard_Country"].apply(standard_country)
    df["Facility_Type"] = (
        df["Facility_Type"].astype(str).str.strip().replace(FACILITY_MAPPING)
    )
    df["Access_Value"] = pd.to_numeric(df["Access_Value"], errors="coerce")
    df = df[df["Access_Value"].ge(0)].dropna(
        subset=["Standard_Country", "Access_Value"]
    )

    if "Total_Population" in df.columns:
        df["Total_Population"] = pd.to_numeric(
            df["Total_Population"], errors="coerce"
        )

        info = (
            df.groupby("Standard_Country", as_index=False)
            .agg(
                Continent=("Continent", "first"),
                Total_Population=("Total_Population", "mean"),
            )
        )
    else:
        df["Total_Population"] = np.nan
        info = (
            df.groupby("Standard_Country", as_index=False)
            .agg(
                Continent=("Continent", "first"),
                Total_Population=("Total_Population", "mean"),
            )
        )

    wide = (
        df.pivot_table(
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

    # individual log variables for later use
    for col in [
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]:
        if col not in wide:
            raise ValueError(f"可达性文件缺少：{col}")
        wide[f"log_{col}"] = np.log1p(pd.to_numeric(wide[col], errors="coerce"))

    # Read CSEOA from country-level population-weighted results rather than recomputing it.
    wide["Composite_Accessibility"] = load_cseoa_from_table(wide["Standard_Country"])

    keep_cols = [
        "Standard_Country",
        "Continent",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
        "log_High_Intensity_Sports_accessibility",
        "log_Medium_Intensity_Sports_accessibility",
        "log_Low_Intensity_Sports_accessibility",
        "Total_Population",
    ]

    return wide[keep_cols]


def load_nutrition():
    df = robust_read_csv(PATH_NUTRITION)

    required = {"Area", "Year", "Value"}
    if not required.issubset(df.columns):
        raise ValueError("营养不足率文件必须包含 Area、Year、Value。")

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    target = df[df["Year"] == TARGET_YEAR].copy()

    if target.empty:
        latest = int(df.loc[df["Year"] <= TARGET_YEAR, "Year"].max())
        target = df[df["Year"] == latest].copy()
        print(f"营养不足率缺少 {TARGET_YEAR}，改用 {latest}。")

    if "Item Code (SDG)" in target:
        selected = target["Item Code (SDG)"].astype(str).eq("SN_ITK_DEFC")
        if selected.any():
            target = target[selected].copy()

    out = target[["Area", "Value"]].copy()
    out.columns = ["Standard_Country", "Undernourishment_Rate"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Undernourishment_Rate"] = parse_numeric(out["Undernourishment_Rate"])
    out = out[out["Undernourishment_Rate"].between(0, 100, inclusive="both")]
    out["Nutrition_Adequacy"] = 100 - out["Undernourishment_Rate"]

    return (
        out.dropna()
        .groupby("Standard_Country", as_index=False)[
            ["Undernourishment_Rate", "Nutrition_Adequacy"]
        ]
        .mean()
    )



def load_vehicle():
    df = robust_read_csv(PATH_VEHICLE)
    country_col = find_column(df, ["country", "nation", "area", "location", "entity"]) or df.columns[0]
    value_col = find_column(
        df,
        ["vehicle", "motor", "value", "rate", "ownership", "per"],
        exclude=["country", "code", "year"],
    )
    if value_col is None:
        value_col = [c for c in df.columns if c != country_col][0]
    out = df[[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "Motor_Vehicles_Per_1000"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Motor_Vehicles_Per_1000"] = parse_numeric(out["Motor_Vehicles_Per_1000"])
    out = out[out["Motor_Vehicles_Per_1000"].between(0, 2000, inclusive="both")]
    return out.dropna().groupby("Standard_Country", as_index=False)["Motor_Vehicles_Per_1000"].mean()

def load_urbanization():
    df = robust_read_csv(PATH_URBAN)

    country_col = find_column(
        df, ["country", "nation", "area", "location", "entity"]
    ) or df.columns[0]

    value_col = find_column(
        df, ["urban", "rate", "value", "percent", "ratio"],
        exclude=["country", "code", "year"],
    )

    if value_col is None:
        candidates = [c for c in df.columns if c != country_col]
        value_col = candidates[0]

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


def load_uhc():
    df = robust_read_csv(PATH_UHC)

    country_col = "GEO_NAME_SHORT"
    year_col = "DIM_TIME"
    value_col = "INDEX_N"

    required = {country_col, year_col, value_col}
    if not required.issubset(df.columns):
        raise ValueError(
            "UHC 文件必须包含 GEO_NAME_SHORT、DIM_TIME、INDEX_N。"
        )

    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    available = sorted(
        df.loc[df[year_col] <= TARGET_YEAR, year_col].dropna().unique()
    )

    if not available:
        raise ValueError(f"UHC 文件中没有不晚于 {TARGET_YEAR} 的年份。")

    used_year = int(TARGET_YEAR if TARGET_YEAR in available else max(available))

    if used_year != TARGET_YEAR:
        print(
            f"注意：UHC 文件没有 {TARGET_YEAR} 数据，自动使用最近年份 {used_year}。"
        )

    out = df[df[year_col] == used_year][[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "UHC_Index"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["UHC_Index"] = pd.to_numeric(out["UHC_Index"], errors="coerce")
    out = out[out["UHC_Index"].between(0, 100, inclusive="both")]

    result = (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["UHC_Index"]
        .mean()
    )
    result["UHC_Data_Year"] = used_year
    return result


# =============================================================================
# 5. PCA and data integration
# =============================================================================

def create_development_pc1(df):
    """Development-PC1 = PCA[log(GDP), Urbanization, log(Vehicle+1)]. Nutrition and UHC are
    sensitivity covariates only.
    """
    out = df.copy()
    out["Log_Vehicle_Ownership"] = np.where(
        out["Motor_Vehicles_Per_1000"].ge(0),
        np.log1p(out["Motor_Vehicles_Per_1000"]),
        np.nan,
    )
    variables = DEVELOPMENT_PC1_VARIABLES
    complete = out[variables].notna().all(axis=1)
    if complete.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(f"Development-PC1 完整样本不足：N={complete.sum()}")

    z = StandardScaler().fit_transform(out.loc[complete, variables])
    pca = PCA(n_components=len(variables))
    scores = pca.fit_transform(z)[:, 0]
    loadings = pca.components_[0].copy()
    if loadings[variables.index("Log_GDP")] < 0:
        scores *= -1
        loadings *= -1

    out["Development_PC1_Basic"] = np.nan
    out["Development_PC1"] = np.nan
    out.loc[complete, "Development_PC1_Basic"] = scores
    out.loc[complete, "Development_PC1"] = scores

    print("\nDevelopment-PC1 diagnostics")
    print(f"  Complete N: {complete.sum()}")
    print(f"  PC1 explained variance: {pca.explained_variance_ratio_[0]:.2%}")
    print("  Inputs: GDP + Urbanization + Vehicle ownership")
    for var, loading in zip(variables, loadings):
        print(f"  {var}: loading = {loading:.4f}")

    rows = [{
        "Section": "PCA",
        "Item": "Development_PC1_Explained_Variance",
        "Value": pca.explained_variance_ratio_[0],
        "N": int(complete.sum()),
        "Inputs": "; ".join(variables),
        "Sensitivity": "Nutrition and UHC are excluded from PC1 and tested separately",
    }]
    for var, loading in zip(variables, loadings):
        rows.append({
            "Section": "PCA_Loading", "Item": var, "Value": loading,
            "N": int(complete.sum()), "Inputs": "; ".join(variables),
            "Sensitivity": "Nutrition and UHC are excluded from PC1 and tested separately",
        })
    return out, rows

def load_and_prepare():
    access = load_accessibility()
    life = load_life_expectancy()
    gdp = load_gdp()
    nutrition = load_nutrition()
    urban = load_urbanization()
    vehicle = load_vehicle()
    uhc = load_uhc()

    datasets = [life, gdp, nutrition, urban, vehicle, uhc]

    merged = access.copy()
    matching_rows = []
    access_set = set(access["Standard_Country"])

    dataset_names = [
        ("LifeExpectancy", life),
        ("GDP", gdp),
        ("Nutrition", nutrition),
        ("Urbanization", urban),
        ("Vehicle ownership", vehicle),
        ("UHC", uhc),
    ]

    for name, data in dataset_names:
        data_set = set(data["Standard_Country"])
        matching_rows.append({
            "Section": "Matching",
            "Item": name,
            "Value": len(access_set & data_set) / len(access_set),
            "N": len(access_set & data_set),
            "Missing_Countries": "; ".join(sorted(access_set - data_set)),
        })

    for data in datasets:
        merged = merged.merge(data, on="Standard_Country", how="left")

    merged["Log_GDP"] = np.where(
        merged["GDP_per_capita_USD"] > 0,
        np.log(merged["GDP_per_capita_USD"]),
        np.nan,
    )

    low, high = GDP_THRESHOLDS
    merged["GDP_Group"] = np.select(
        [
            merged["GDP_per_capita_USD"] >= high,
            merged["GDP_per_capita_USD"] >= low,
        ],
        ["High_GDP", "Medium_GDP"],
        default="Low_GDP",
    )
    merged.loc[merged["GDP_per_capita_USD"].isna(), "GDP_Group"] = np.nan

    merged, pca_rows = create_development_pc1(merged)

    for raw_col in [
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]:
        merged[f"log_{raw_col}"] = np.where(
            merged[raw_col].ge(0),
            np.log1p(merged[raw_col]),
            np.nan,
        )

    return merged, matching_rows + pca_rows



# =============================================================================
# 6. Development-adjusted accessibility and hierarchical partitioning
# =============================================================================

CV_FOLDS = 5
CV_RANDOM_STATE = 42


def raw_access_vector(df, access_col):
    """Use the composite index directly; transform intensity-specific accessibility as
    log(x+1).
    """
    if access_col == "Composite_Accessibility":
        return pd.to_numeric(df[access_col], errors="coerce").to_numpy()

    raw = pd.to_numeric(df[access_col], errors="coerce")
    return np.where(raw >= 0, np.log1p(raw), np.nan)


def create_adjusted_accessibility(df, access_col):
    """Fit Accessibility = s(Development-PC1) and use residuals as development-adjusted
    accessibility.
    """
    out = df.copy()
    raw_access = raw_access_vector(out, access_col)

    valid = (
        np.isfinite(raw_access)
        & out["Development_PC1"].notna().to_numpy()
    )

    adjusted_col = f"Adjusted_{access_col}"
    expected_col = f"Expected_{access_col}"

    out[adjusted_col] = np.nan
    out[expected_col] = np.nan

    if valid.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(
            f"{access_col} 发展调整模型样本不足：N={valid.sum()}"
        )

    development = out.loc[valid, "Development_PC1"].to_numpy()
    observed = raw_access[valid]

    gam = LinearGAM(
        s(0, n_splines=8),
        lam=5.0,
        max_iter=300,
    ).fit(development.reshape(-1, 1), observed)

    expected = gam.predict(development.reshape(-1, 1))
    residual = observed - expected

    out.loc[valid, expected_col] = expected
    out.loc[valid, adjusted_col] = residual

    r2 = r2_score(observed, expected)

    row = {
        "Section": "Accessibility_Adjustment",
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Item": "Accessibility~Development_PC1_R2",
        "Value": r2,
        "N": int(valid.sum()),
    }

    print(
        f"{access_col}: Accessibility ~ Development-PC1 "
        f"R²={r2:.4f}, N={valid.sum()}"
    )

    return out, row


def create_all_adjusted_accessibilities(df):
    out = df.copy()
    rows = []

    for access_col in [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]:
        out, row = create_adjusted_accessibility(out, access_col)
        rows.append(row)

    return out, rows


def cv_predictions_single(x, y, splits):
    predictions = np.full(len(y), np.nan)

    for train_index, test_index in splits:
        model = fit_single_gam(x[train_index], y[train_index])
        predictions[test_index] = model.predict(
            x[test_index].reshape(-1, 1)
        )

    return predictions


def cv_predictions_full(X, y, splits):
    predictions = np.full(len(y), np.nan)

    for train_index, test_index in splits:
        model = fit_full_gam(X[train_index], y[train_index])
        predictions[test_index] = model.predict(X[test_index])

    return predictions


def cv_predictions_null(y, splits):
    predictions = np.full(len(y), np.nan)

    for train_index, test_index in splits:
        predictions[test_index] = np.mean(y[train_index])

    return predictions


def hierarchical_partitioning(
    adjusted_access,
    development,
    y,
    access_type,
    subset_name,
):
    """Partition contributions of development-adjusted accessibility (A) and
    Development-PC1 (D), using identical five-fold cross-validation splits.
    """
    n = len(y)
    n_splits = min(CV_FOLDS, n)

    if n_splits < 3:
        raise ValueError(f"层次分割样本不足：N={n}")

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )
    splits = list(kfold.split(np.arange(n)))

    X_full = np.column_stack([adjusted_access, development])

    pred_null = cv_predictions_null(y, splits)
    pred_access = cv_predictions_single(adjusted_access, y, splits)
    pred_development = cv_predictions_single(development, y, splits)
    pred_full = cv_predictions_full(X_full, y, splits)

    r2_null = r2_score(y, pred_null)
    r2_access = r2_score(y, pred_access)
    r2_development = r2_score(y, pred_development)
    r2_full = r2_score(y, pred_full)

    unique_access = r2_full - r2_development
    unique_development = r2_full - r2_access

    shared = (
        r2_access
        + r2_development
        - r2_full
        - r2_null
    )

    hierarchical_access = 0.5 * (
        (r2_access - r2_null)
        + (r2_full - r2_development)
    )

    hierarchical_development = 0.5 * (
        (r2_development - r2_null)
        + (r2_full - r2_access)
    )

    total_explained = r2_full - r2_null

    if np.isfinite(total_explained) and total_explained != 0:
        percent_access = hierarchical_access / total_explained * 100
        percent_development = (
            hierarchical_development / total_explained * 100
        )
    else:
        percent_access = np.nan
        percent_development = np.nan

    common = {
        "Section": "Hierarchical_Partitioning",
        "Access_Type": access_type,
        "Subset": subset_name,
        "N": n,
        "CV_R2_Null": r2_null,
        "CV_R2_Access_Only": r2_access,
        "CV_R2_Development_Only": r2_development,
        "CV_R2_Full": r2_full,
        "Shared_Contribution": shared,
        "Total_Explained_Above_Null": total_explained,
    }

    return [
        {
            **common,
            "Variable": "Development-adjusted accessibility",
            "Unique_Contribution": unique_access,
            "Hierarchical_Contribution": hierarchical_access,
            "Contribution_Percent": percent_access,
        },
        {
            **common,
            "Variable": "Development-PC1",
            "Unique_Contribution": unique_development,
            "Hierarchical_Contribution": hierarchical_development,
            "Contribution_Percent": percent_development,
        },
    ]



# =============================================================================
# 6. GAM and plotting utilities
# =============================================================================

def fit_single_gam(x, y):
    return LinearGAM(
        s(0, n_splines=8),
        lam=5.0,
        max_iter=300,
    ).fit(x.reshape(-1, 1), y)


def fit_full_gam(X, y):
    return LinearGAM(
        s(0, n_splines=8)
        + s(1, n_splines=8),
        lam=5.0,
        max_iter=300,
    ).fit(X, y)



def partial_curve(gam, term, y):
    grid = gam.generate_X_grid(term=term, n=200)
    effect, ci = gam.partial_dependence(term=term, X=grid, width=0.95)
    center = effect.mean()

    return (
        grid[:, term],
        effect - center + y.mean(),
        ci[:, 0] - center + y.mean(),
        ci[:, 1] - center + y.mean(),
    )


def draw_side_panel(ax, x, y, data, gam, term, title, xlabel):
    for continent, color in CONTINENT_COLORS.items():
        mask = (data["Continent"] == continent).to_numpy()

        if mask.any():
            ax.scatter(
                x[mask],
                y[mask],
                c=color,
                s=20,
                alpha=0.70,
                edgecolors="none",
                zorder=2,
            )

    curve_x, curve_y, lower, upper = partial_curve(gam, term, y)

    ax.plot(curve_x, curve_y, color="black", linewidth=3, zorder=4)
    ax.fill_between(
        curve_x,
        lower,
        upper,
        color="gray",
        alpha=0.30,
        zorder=3,
    )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def bubble_sizes(values, reference_values=None):
    """Map population to marker area, optionally using the full sample as a common
    reference.
    """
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
    return 20 + (clipped - low) / (high - low) * 130


def add_gdp_population_legend(
    ax,
    subset_name,
    marker_map,
    population_values,
):
    """Create High/Medium/Low GDP legend columns, each showing small, medium and large
    markers for the 25th, 50th and 75th population percentiles.
    """
    label_map = {
        "High_GDP": "High GDP",
        "Medium_GDP": "Medium GDP",
        "Low_GDP": "Low GDP",
    }

    population_values = np.asarray(population_values, dtype=float)
    population_values = population_values[np.isfinite(population_values)]

    if population_values.size == 0:
        population_levels = np.array([1e6, 10e6, 100e6], dtype=float)
    else:
        population_levels = np.nanpercentile(
            population_values,
            [25, 50, 75],
        )

    size_levels = bubble_sizes(
        population_levels,
        reference_values=population_values,
    )

    def marker_size(area):
        return np.sqrt(area) * 0.62

    if subset_name == "All_Countries":
        groups = ["High_GDP", "Medium_GDP", "Low_GDP"]
    else:
        groups = [subset_name]

    handles = []

    for group in groups:
        # Column headings.
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="",
                label=label_map[group],
            )
        )

        # Top to bottom: small, medium, large.
        for pop_value, area in zip(population_levels, size_levels):
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=marker_map[group],
                    linestyle="none",
                    markerfacecolor="lightgray",
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=marker_size(area),
                    label=f"{pop_value / 1e6:.1f} M",
                )
            )

    ncol = 3 if subset_name == "All_Countries" else 1

    legend = ax.legend(
        handles=handles,
        ncol=ncol,
        loc="lower right",
        bbox_to_anchor=(0.992, 0.018),
        frameon=True,
        title="GDP group / Total population",
        title_fontproperties={"weight": "bold", "size": 8.8},
        fontsize=7.4,
        borderpad=0.5,
        handletextpad=0.35,
        columnspacing=1.0,
        labelspacing=0.38,
        handlelength=1.0,
        handleheight=1.15,
    )

    # The first item in each column is its heading.
    texts = legend.get_texts()
    header_indices = [0, 4, 8] if ncol == 3 else [0]

    for idx in header_indices:
        if idx < len(texts):
            texts[idx].set_fontweight("bold")

    legend.get_frame().set_alpha(0.95)


def prepare_access_vector(data, access_col):
    if access_col == "Composite_Accessibility":
        x = pd.to_numeric(data[access_col], errors="coerce").to_numpy()
        xlabel = "Composite Sports Accessibility Index"
        hist_title = "Composite Sports Accessibility"
        summary_access = x
    else:
        raw = pd.to_numeric(data[access_col], errors="coerce")
        x = np.where(raw >= 0, np.log1p(raw), np.nan)
        xlabel = f"{ACCESS_NAME_MAP[access_col]}, log(x+1)"
        hist_title = ACCESS_NAME_MAP[access_col]
        summary_access = raw.to_numpy()
    return x, xlabel, hist_title, summary_access


# =============================================================================
# Life Expectancy vs Accessibility (CVD-consistent version)
# ONLY structural change: remove side panels, unify layout with CVD
# =============================================================================

def plot_mega_panel(
    df,
    access_col,
    subset_name,
    output_path,
    scheme_title,
    fixed_effect_col=None,
    model_label="Full GAM",
    compute_contribution=True,
):
    """Plot LifeExpectancy = s(Accessibility) + s(Development_PC1), adding continent fixed
    effects when fixed_effect_col="Continent". Display R² and CV-R² in the upper-left
    corner.
    """
    adjusted_col = f"Adjusted_{access_col}"

    required = [
        "LifeExpectancy",
        access_col,
        adjusted_col,
        "Development_PC1",
        "Total_Population",
        "Continent",
        "GDP_Group",
    ]

    if fixed_effect_col is not None and fixed_effect_col not in required:
        required.append(fixed_effect_col)

    data = df.dropna(subset=required).copy()

    min_n = (
        MIN_SAMPLE_SIZE_OVERALL
        if subset_name == "All_Countries"
        else MIN_SAMPLE_SIZE_SUBGROUP
    )

    if len(data) < min_n:
        print(f"样本不足，跳过：{access_col} | {subset_name} | N={len(data)}")
        return None, []

    # =========================
    # data extraction
    # =========================
    raw_access = raw_access_vector(data, access_col)
    adjusted_access = data[adjusted_col].to_numpy(dtype=float)
    development = data["Development_PC1"].to_numpy(dtype=float)
    y = data["LifeExpectancy"].to_numpy(dtype=float)
    total_population = data["Total_Population"].to_numpy(dtype=float)

    valid = (
        np.isfinite(raw_access)
        & np.isfinite(adjusted_access)
        & np.isfinite(development)
        & np.isfinite(y)
    )

    data = data.loc[valid].copy()
    raw_access = raw_access[valid]
    adjusted_access = adjusted_access[valid]
    development = development[valid]
    y = y[valid]
    total_population = total_population[valid]

    if len(data) < min_n:
        print(f"有效样本不足：{access_col} | {subset_name} | N={len(data)}")
        return None, []

    # =========================
    # GAM models
    # =========================
    X_base = np.column_stack([raw_access, development])
    dummies = None
    dummy_names = []

    if fixed_effect_col is not None:
        dummies = pd.get_dummies(
            data[fixed_effect_col].fillna("Unknown"),
            prefix=fixed_effect_col,
            drop_first=True,
            dtype=float,
        )
        dummy_names = dummies.columns.tolist()

        if dummies.shape[1] == 0:
            print(
                f"固定效应类别不足，跳过 FE 图：{access_col} | {subset_name} | {fixed_effect_col}"
            )
            return None, []

        X_model = np.column_stack([X_base, dummies.to_numpy(dtype=float)])
        gam_full = fit_gam_matrix_mixed(X_model, y, n_smooth=2)
        cv_pred = cv_predictions_gam_mixed(X_model, y, n_smooth=2)
        model_text_label = model_label or "Continent FE GAM"
    else:
        X_model = X_base
        gam_full = fit_full_gam(X_model, y)

        n_splits = min(CV_FOLDS, len(y))
        if n_splits >= 3:
            kfold = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=CV_RANDOM_STATE,
            )
            splits = list(kfold.split(np.arange(len(y))))
            cv_pred = cv_predictions_full(X_model, y, splits)
        else:
            cv_pred = np.full(len(y), np.nan)

        model_text_label = model_label or "Full GAM"

    full_pred = gam_full.predict(X_model)
    full_r2 = r2_score(y, full_pred)

    cv_valid = np.isfinite(cv_pred) & np.isfinite(y)
    full_cv_r2 = r2_score(y[cv_valid], cv_pred[cv_valid]) if cv_valid.sum() >= 3 else np.nan

    if compute_contribution and fixed_effect_col is None:
        contribution_rows = hierarchical_partitioning(
            adjusted_access=adjusted_access,
            development=development,
            y=y,
            access_type=ACCESS_SHORT_NAME[access_col],
            subset_name=subset_name,
        )
    else:
        contribution_rows = []

    # =========================
    # CVD-STYLE FIGURE LAYOUT
    # =========================
    fig = plt.figure(figsize=SVG_FIGSIZE, dpi=SVG_DPI, facecolor="white")

    gs = GridSpec(
        2, 2,
        width_ratios=[MAIN_W, RHIST_W],
        height_ratios=[TOP_H, MAIN_H],
        wspace=0.16,
        hspace=0.12,
        figure=fig,
    )

    ax_hist_x = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_hist_y = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # =========================
    # MAIN SCATTER
    # =========================
    norm_dev = mcolors.Normalize(
        vmin=np.nanmin(development),
        vmax=np.nanmax(development),
    )

    point_sizes = bubble_sizes(
        total_population,
        reference_values=df["Total_Population"].to_numpy(),
    )

    groups = data["GDP_Group"].to_numpy()

    marker_map = {
        "High_GDP": "s",
        "Medium_GDP": "o",
        "Low_GDP": "^",
    }

    if subset_name == "All_Countries":
        for group, marker in marker_map.items():
            mask = groups == group
            if mask.any():
                ax_main.scatter(
                    raw_access[mask],
                    y[mask],
                    c=development[mask],
                    cmap="turbo",
                    norm=norm_dev,
                    s=point_sizes[mask],
                    marker=marker,
                    alpha=0.78,
                    edgecolors="white",
                    linewidth=0.4,
                    zorder=2,
                )
    else:
        ax_main.scatter(
            raw_access,
            y,
            c=development,
            cmap="turbo",
            norm=norm_dev,
            s=point_sizes,
            marker=marker_map.get(subset_name, "o"),
            alpha=0.78,
            edgecolors="white",
            linewidth=0.4,
        )

    # GAM curve
    curve_x, curve_y, lower, upper = partial_curve(gam_full, term=0, y=y)

    ax_main.plot(curve_x, curve_y, color="black", linewidth=3)
    ax_main.fill_between(curve_x, lower, upper, color="gray", alpha=0.25)

    cv_text = f"{full_cv_r2:.2f}" if np.isfinite(full_cv_r2) else "NA"
    ax_main.text(
        0.04, 0.94,
        f"{model_text_label} $R^2$ = {full_r2:.2f}\n"
        f"CV $R^2$ = {cv_text}\n"
        f"$N$ = {len(data)}",
        transform=ax_main.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor="none",
            alpha=0.78,
        ),
    )

    ax_main.set_xlabel(
        "Composite Sports Accessibility Index"
        if access_col == "Composite_Accessibility"
        else f"{ACCESS_NAME_MAP[access_col]}, log(x+1)",
        fontsize=13,
        fontweight="bold",
    )

    ax_main.set_ylabel(
        "Life Expectancy at Birth (years)",
        fontsize=13,
        fontweight="bold",
    )

    ax_main.grid(True, linestyle="--", alpha=0.4)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    # =========================
    # TOP HISTOGRAM
    # =========================
    _, bins_x, patches_x = ax_hist_x.hist(
        raw_access,
        bins=HIST_BINS,
        edgecolor="white",
        linewidth=0.5,
    )

    norm_x = mcolors.Normalize(vmin=bins_x.min(), vmax=bins_x.max())

    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(cm.turbo(norm_x(value)))

    ax_hist_x.set_title(
        ACCESS_NAME_MAP[access_col],
        fontsize=11,
        fontweight="bold",
    )
    ax_hist_x.set_ylabel("Country count", fontsize=9)
    ax_hist_x.spines["top"].set_visible(False)
    ax_hist_x.spines["right"].set_visible(False)

    # =========================
    # RIGHT HISTOGRAM
    # =========================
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

    ax_hist_y.set_title(
        "Life Expectancy",
        fontsize=11,
        fontweight="bold",
    )

    ax_hist_y.set_xlabel("Country count", fontsize=9)
    ax_hist_y.spines["top"].set_visible(False)
    ax_hist_y.spines["right"].set_visible(False)

    # =========================
    # COLORBAR
    # =========================
    scalar_dev = cm.ScalarMappable(norm=norm_dev, cmap="turbo")
    scalar_dev.set_array([])

    cbar_ax = fig.add_axes([0.12, 0.03, 0.62, 0.012])
    cbar = fig.colorbar(scalar_dev, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Development-PC1", fontsize=11, fontweight="bold")

    # =========================
    # TITLE
    # =========================
    if fixed_effect_col is not None:
        title_suffix = f" + {fixed_effect_col} fixed effects"
    else:
        title_suffix = ""

    fig.suptitle(
        f"Life Expectancy and {ACCESS_NAME_MAP[access_col]}{title_suffix}\n{scheme_title}",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    save_clean_svg(fig, output_path)

    print(f"Saved: {output_path}")

    figure_row = {
        "Section": "Figure",
        "Figure_Name": os.path.basename(output_path),
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "Model": model_text_label,
        "N": len(data),
        "Full_GAM_R2_InSample": full_r2,
        "Full_GAM_CV_R2": full_cv_r2,
        "Fixed_Effect_Column": fixed_effect_col or "",
        "Fixed_Effect_Dummy_Count": len(dummy_names),
        "Fixed_Effect_Dummies": "; ".join(dummy_names),
    }

    return figure_row, contribution_rows


# =============================================================================
# 8. Model diagnostics; omit curve-shape, turning-point and derivative analyses
# =============================================================================

def subset_min_n(subset_name):
    return MIN_SAMPLE_SIZE_OVERALL if subset_name == "All_Countries" else MIN_SAMPLE_SIZE_SUBGROUP


def safe_float(value):
    try:
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            arr = np.asarray(value, dtype=float).ravel()
            return float(arr[0]) if arr.size else np.nan
        return float(value)
    except Exception:
        return np.nan


def build_model_arrays(df, access_col, use_adjusted_access=False):
    """Construct model data consistent with plot_mega_panel()."""
    adjusted_col = f"Adjusted_{access_col}"
    required = [
        "Standard_Country",
        "LifeExpectancy",
        access_col,
        adjusted_col,
        "Development_PC1",
        "Continent",
        "GDP_Group",
    ]

    data = df.dropna(subset=required).copy()

    raw_access = raw_access_vector(data, access_col)
    adjusted_access = pd.to_numeric(data[adjusted_col], errors="coerce").to_numpy(dtype=float)
    x_access = adjusted_access if use_adjusted_access else raw_access
    development = data["Development_PC1"].to_numpy(dtype=float)
    y = data["LifeExpectancy"].to_numpy(dtype=float)

    X = np.column_stack([x_access, development])
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    data = data.loc[valid].copy()
    X = X[valid]
    y = y[valid]
    x_access = x_access[valid]
    raw_access = raw_access[valid]
    adjusted_access = adjusted_access[valid]
    development = development[valid]

    return data, X, y, x_access, raw_access, adjusted_access, development


def gam_terms_general(n_predictors, n_splines=8):
    expr = s(0, n_splines=n_splines)
    for i in range(1, n_predictors):
        expr += s(i, n_splines=n_splines)
    return expr


def fit_gam_matrix_general(X, y):
    n_splines = 8 if len(y) >= 50 else 6
    return LinearGAM(
        gam_terms_general(X.shape[1], n_splines=n_splines),
        lam=5.0,
        max_iter=300,
    ).fit(X, y)


def mixed_gam_terms(n_predictors, n_smooth=2, n_splines=8):
    """Use smooth terms for the first n_smooth variables and linear fixed effects for
    subsequent dummy variables.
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


def cv_predictions_model(model_factory, X, y):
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


def cv_predictions_gam_general(X, y):
    return cv_predictions_model(lambda: fit_gam_matrix_general_factory(X.shape[1], len(y)), X, y)


def fit_gam_matrix_general_factory(n_predictors, n_samples):
    n_splines = 8 if n_samples >= 50 else 6
    return LinearGAM(
        gam_terms_general(n_predictors, n_splines=n_splines),
        lam=5.0,
        max_iter=300,
    )


def cv_predictions_gam_mixed(X, y, n_smooth=2):
    n = len(y)
    n_splits = min(CV_FOLDS, n)
    if n_splits < 3:
        return np.full(n, np.nan)

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    pred_all = np.full(n, np.nan)

    for train_idx, test_idx in kfold.split(X):
        n_splines = 8 if len(train_idx) >= 50 else 6
        model = LinearGAM(
            mixed_gam_terms(X.shape[1], n_smooth=n_smooth, n_splines=n_splines),
            lam=5.0,
            max_iter=300,
        ).fit(X[train_idx], y[train_idx])
        pred_all[test_idx] = model.predict(X[test_idx])

    return pred_all


def metric_dict(y, pred, prefix=""):
    valid = np.isfinite(y) & np.isfinite(pred)
    if valid.sum() < 3:
        return {
            f"{prefix}R2": np.nan,
            f"{prefix}RMSE": np.nan,
            f"{prefix}MAE": np.nan,
        }
    return {
        f"{prefix}R2": r2_score(y[valid], pred[valid]),
        f"{prefix}RMSE": np.sqrt(mean_squared_error(y[valid], pred[valid])),
        f"{prefix}MAE": mean_absolute_error(y[valid], pred[valid]),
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
    try:
        return float(gam.statistics_.get("p_values", [])[term_idx])
    except Exception:
        return np.nan


def get_term_coef_indices(gam, term_idx):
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


def effect_range_for_term(gam, term_idx, y):
    try:
        curve_x, curve_y, lower, upper = partial_curve(gam, term_idx, y)
        return float(np.nanmax(curve_y) - np.nanmin(curve_y))
    except Exception:
        return np.nan


def smooth_term_diagnostics(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, *_ = build_model_arrays(data, access_col, use_adjusted_access=False)

    if len(y) < min_n:
        return rows

    try:
        gam = fit_gam_matrix_general(X, y)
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
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Term": term_name,
            "EDF": get_gam_term_edf(gam, term_idx),
            "p_value": get_gam_p_value(gam, term_idx),
            "Term_Range_Effect_LifeExpectancy_years": effect_range_for_term(gam, term_idx, y),
            "GAM_AIC": get_gam_stat(gam, "AIC"),
            "GAM_GCV": get_gam_stat(gam, "GCV"),
            "GAM_Explained_Deviance": safe_float(
                gam.statistics_.get("pseudo_r2", {}).get("explained_deviance", np.nan)
                if isinstance(gam.statistics_.get("pseudo_r2", {}), dict)
                else gam.statistics_.get("pseudo_r2", np.nan)
            ),
            "Note": "No U-shaped or turning-point inference is reported for life expectancy.",
        })

    return rows


def model_comparison_rows(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X_raw, y, x_access, raw_access, adjusted_access, development = build_model_arrays(
        data,
        access_col,
        use_adjusted_access=False,
    )

    if len(y) < min_n:
        return rows

    model_specs = [
        ("Null_mean", "null", None),
        ("Linear_full_raw_access_plus_development", "linear", np.column_stack([raw_access, development])),
        ("GAM_full_raw_access_plus_development", "gam", np.column_stack([raw_access, development])),
        ("GAM_access_only", "gam", raw_access.reshape(-1, 1)),
        ("GAM_development_only", "gam", development.reshape(-1, 1)),
        ("GAM_adjusted_access_plus_development", "gam", np.column_stack([adjusted_access, development])),
    ]

    # Continent FE full model: y = s(access) + s(development) + continent dummies
    dummies = pd.get_dummies(
        data2["Continent"].fillna("Unknown"),
        prefix="Continent",
        drop_first=True,
        dtype=float,
    )
    if dummies.shape[1] > 0:
        model_specs.append((
            "GAM_full_plus_continent_FE",
            "gam_mixed_fe",
            np.column_stack([raw_access, development, dummies.to_numpy(dtype=float)]),
        ))

    full_cv_r2 = np.nan
    for model_name, model_type, X_model in model_specs:
        try:
            if model_type == "null":
                pred = np.full(len(y), np.mean(y))
                cv_pred = np.full(len(y), np.nan)
                n_splits = min(CV_FOLDS, len(y))
                if n_splits >= 3:
                    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
                    for train_idx, test_idx in kfold.split(np.arange(len(y))):
                        cv_pred[test_idx] = np.mean(y[train_idx])
                aic = linear_aic(y, pred, n_params=1)
                gcv = np.nan
                edf_total = 1
            elif model_type == "linear":
                model = LinearRegression().fit(X_model, y)
                pred = model.predict(X_model)
                cv_pred = cv_predictions_model(lambda: LinearRegression(), X_model, y)
                aic = linear_aic(y, pred, n_params=X_model.shape[1] + 1)
                gcv = np.nan
                edf_total = X_model.shape[1]
            elif model_type == "gam_mixed_fe":
                model = fit_gam_matrix_mixed(X_model, y, n_smooth=2)
                pred = model.predict(X_model)
                cv_pred = cv_predictions_gam_mixed(X_model, y, n_smooth=2)
                aic = get_gam_stat(model, "AIC")
                gcv = get_gam_stat(model, "GCV")
                edf_total = get_gam_stat(model, "edof")
            else:
                model = fit_gam_matrix_general(X_model, y)
                pred = model.predict(X_model)
                cv_pred = cv_predictions_gam_general(X_model, y)
                aic = get_gam_stat(model, "AIC")
                gcv = get_gam_stat(model, "GCV")
                edf_total = get_gam_stat(model, "edof")

            sample_metrics = metric_dict(y, pred, prefix="")
            cv_metrics = metric_dict(y, cv_pred, prefix="CV_")

            if model_name == "GAM_full_raw_access_plus_development":
                full_cv_r2 = cv_metrics["CV_R2"]

            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Model": model_name,
                "N": len(y),
                "R2": sample_metrics["R2"],
                "RMSE_years": sample_metrics["RMSE"],
                "MAE_years": sample_metrics["MAE"],
                "CV_R2": cv_metrics["CV_R2"],
                "CV_RMSE_years": cv_metrics["CV_RMSE"],
                "CV_MAE_years": cv_metrics["CV_MAE"],
                "AIC": aic,
                "GCV": gcv,
                "EDF_or_NumPredictors": edf_total,
                "Delta_CV_R2_vs_Full_GAM": (
                    cv_metrics["CV_R2"] - full_cv_r2
                    if np.isfinite(full_cv_r2) and np.isfinite(cv_metrics["CV_R2"])
                    else np.nan
                ),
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
    data2, X, y, x_access, raw_access, adjusted_access, development = build_model_arrays(
        data,
        access_col,
        use_adjusted_access=False,
    )

    if len(y) < min_n:
        return diagnostic_rows, country_rows

    gam = fit_gam_matrix_general(X, y)
    pred = gam.predict(X)
    residual = y - pred

    def corr_safe(a, b):
        if len(a) < 3 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
            return np.nan
        return float(pd.Series(a).corr(pd.Series(b)))

    sorted_idx = np.argsort(residual)
    top_n = min(12, len(data2))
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
        "Mean_Residual_years": mean_res,
        "Residual_SD_years": sd_res,
        "Residual_RMSE_years": float(np.sqrt(np.nanmean(residual ** 2))),
        "Residual_MAE_years": float(np.nanmean(np.abs(residual))),
        "Residual_Skewness": float(pd.Series(residual).skew()),
        "Residual_Kurtosis": float(pd.Series(residual).kurt()),
        "Corr_Residual_Accessibility": corr_safe(residual, raw_access),
        "Corr_Residual_Adjusted_Accessibility": corr_safe(residual, adjusted_access),
        "Corr_Residual_Development_PC1": corr_safe(residual, development),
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
            "Observed_LifeExpectancy": float(y[i]),
            "Predicted_LifeExpectancy": float(pred[i]),
            "Residual_years": float(residual[i]),
            "Abs_Residual_years": float(abs(residual[i])),
            "Std_Residual": float(z_res[i]) if np.isfinite(z_res[i]) else np.nan,
            "Accessibility_X": float(raw_access[i]),
            "Adjusted_Accessibility_X": float(adjusted_access[i]),
            "Development_PC1": float(development[i]),
        })

    return diagnostic_rows, country_rows


def regional_fe_robustness_rows(data, access_col, subset_name):
    rows = []
    min_n = subset_min_n(subset_name)
    data2, X, y, x_access, raw_access, adjusted_access, development = build_model_arrays(
        data,
        access_col,
        use_adjusted_access=False,
    )

    if len(y) < min_n:
        return rows

    dummies = pd.get_dummies(
        data2["Continent"].fillna("Unknown"),
        prefix="Continent",
        drop_first=True,
        dtype=float,
    )

    if dummies.shape[1] == 0:
        return [{
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Status": "Skipped: only one continent category",
        }]

    X_fe = np.column_stack([raw_access, development, dummies.to_numpy(dtype=float)])

    try:
        base_gam = fit_gam_matrix_general(X, y)
        base_pred = base_gam.predict(X)
        base_cv_pred = cv_predictions_gam_general(X, y)
        base_metrics = metric_dict(y, base_pred, prefix="")
        base_cv_metrics = metric_dict(y, base_cv_pred, prefix="CV_")

        fe_gam = fit_gam_matrix_mixed(X_fe, y, n_smooth=2)
        fe_pred = fe_gam.predict(X_fe)
        fe_cv_pred = cv_predictions_gam_mixed(X_fe, y, n_smooth=2)
        fe_metrics = metric_dict(y, fe_pred, prefix="")
        fe_cv_metrics = metric_dict(y, fe_cv_pred, prefix="CV_")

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
            "Baseline_RMSE_years": base_metrics["RMSE"],
            "Continent_FE_RMSE_years": fe_metrics["RMSE"],
            "Baseline_CV_RMSE_years": base_cv_metrics["CV_RMSE"],
            "Continent_FE_CV_RMSE_years": fe_cv_metrics["CV_RMSE"],
            "Baseline_MAE_years": base_metrics["MAE"],
            "Continent_FE_MAE_years": fe_metrics["MAE"],
            "Baseline_AIC": get_gam_stat(base_gam, "AIC"),
            "Continent_FE_AIC": get_gam_stat(fe_gam, "AIC"),
            "Baseline_GCV": get_gam_stat(base_gam, "GCV"),
            "Continent_FE_GCV": get_gam_stat(fe_gam, "GCV"),
            "Baseline_Access_Effect_Range_years": effect_range_for_term(base_gam, 0, y),
            "Continent_FE_Access_Effect_Range_years": effect_range_for_term(fe_gam, 0, y),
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
        rows.append({
            "Variable": col,
            "R2_against_others": r2,
            "VIF": vif,
        })
    return pd.DataFrame(rows)


def collinearity_rows(data, access_col, subset_name):
    if subset_name != "All_Countries":
        return [], []

    tmp = data.copy()
    tmp["Access_Var"] = raw_access_vector(tmp, access_col)
    adjusted_col = f"Adjusted_{access_col}"

    cols = ["Access_Var", adjusted_col, "Development_PC1"]
    cols = [col for col in cols if col in tmp.columns]
    tmp = tmp.dropna(subset=cols)
    if len(tmp) < 10:
        return [], []

    pearson = tmp[cols].corr(method="pearson")
    spearman = tmp[cols].corr(method="spearman")
    vif_df = compute_vif_table(tmp, cols)

    name_map = {
        "Access_Var": ACCESS_NAME_MAP[access_col],
        adjusted_col: f"Development-adjusted {ACCESS_SHORT_NAME[access_col]} accessibility",
        "Development_PC1": "Development-PC1",
    }

    pairwise_rows = []
    for i, col_i in enumerate(cols):
        for j, col_j in enumerate(cols):
            if j <= i:
                continue
            pairwise_rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Subset": subset_name,
                "Variable_1": name_map.get(col_i, col_i),
                "Variable_2": name_map.get(col_j, col_j),
                "Pearson_r": pearson.loc[col_i, col_j],
                "Spearman_r": spearman.loc[col_i, col_j],
                "N": len(tmp),
            })

    vif_rows = []
    for _, row in vif_df.iterrows():
        vif_rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "Variable": name_map.get(row["Variable"], row["Variable"]),
            "R2_against_others": row["R2_against_others"],
            "VIF": row["VIF"],
            "N": len(tmp),
        })

    return pairwise_rows, vif_rows


def development_pc1_input_diagnostics(df):
    """Diagnostics for basic PC1 inputs and UHC as sensitivity variable."""
    variables = [
        "Log_GDP",
        "Urbanization_Rate",
        "Nutrition_Adequacy",
        "Development_PC1",
        "UHC_Index",
        "LifeExpectancy",
    ]
    tmp = df.dropna(subset=variables).copy()
    rows = []
    if len(tmp) < MIN_SAMPLE_SIZE_OVERALL:
        return pd.DataFrame(rows)

    corr_pearson = tmp[variables].corr(method="pearson")
    corr_spearman = tmp[variables].corr(method="spearman")

    role_map = {
        "Log_GDP": "Basic_PC1_input",
        "Urbanization_Rate": "Basic_PC1_input",
        "Nutrition_Adequacy": "Basic_PC1_input",
        "Development_PC1": "Basic_PC1_score",
        "UHC_Index": "UHC_sensitivity_variable",
    }

    for var in variables[:-1]:
        rows.append({
            "Section": "Development_PC1_Basic_Input_and_UHC_Sensitivity",
            "Variable": var,
            "Variable_Role": role_map.get(var, ""),
            "N": len(tmp),
            "Pearson_r_with_LifeExpectancy": corr_pearson.loc[var, "LifeExpectancy"],
            "Spearman_r_with_LifeExpectancy": corr_spearman.loc[var, "LifeExpectancy"],
            "Pearson_r_with_Development_PC1": (
                corr_pearson.loc[var, "Development_PC1"]
                if var != "Development_PC1" else 1.0
            ),
            "Spearman_r_with_Development_PC1": (
                corr_spearman.loc[var, "Development_PC1"]
                if var != "Development_PC1" else 1.0
            ),
            "Mean": float(tmp[var].mean()),
            "SD": float(tmp[var].std(ddof=1)),
            "Note": "UHC is not part of Development-PC1; it is evaluated as a sensitivity covariate.",
        })

    # VIF for main basic PC1 inputs only.
    vif_basic = ["Log_GDP", "Urbanization_Rate", "Nutrition_Adequacy"]
    vif_df = compute_vif_table(tmp, vif_basic)
    for _, row in vif_df.iterrows():
        rows.append({
            "Section": "Development_PC1_Basic_Input_VIF",
            "Variable": row["Variable"],
            "Variable_Role": "Basic_PC1_input",
            "N": len(tmp),
            "R2_against_other_inputs": row["R2_against_others"],
            "VIF": row["VIF"],
            "Note": "VIF calculated among basic PC1 inputs only.",
        })

    # VIF if UHC is added to the development set in sensitivity analysis.
    vif_with_uhc = ["Log_GDP", "Urbanization_Rate", "Nutrition_Adequacy", "UHC_Index"]
    vif_df2 = compute_vif_table(tmp, vif_with_uhc)
    for _, row in vif_df2.iterrows():
        rows.append({
            "Section": "Basic_Inputs_plus_UHC_VIF",
            "Variable": row["Variable"],
            "Variable_Role": "UHC_sensitivity_set",
            "N": len(tmp),
            "R2_against_other_inputs": row["R2_against_others"],
            "VIF": row["VIF"],
            "Note": "VIF calculated after adding UHC to the basic development inputs.",
        })

    return pd.DataFrame(rows)


def predictor_set_comparison_rows(df, access_col="Composite_Accessibility"):
    """Use the primary Development-PC1; retain Nutrition and UHC as sensitivity covariates
    only.
    """
    required = [
        "LifeExpectancy", access_col, "Development_PC1",
        "Nutrition_Adequacy", "UHC_Index",
    ]
    data = df.dropna(subset=required).copy()
    x_access = raw_access_vector(data, access_col)
    y = data["LifeExpectancy"].to_numpy(dtype=float)
    dev = data["Development_PC1"].to_numpy(dtype=float)
    nutrition = data["Nutrition_Adequacy"].to_numpy(dtype=float)
    uhc = data["UHC_Index"].to_numpy(dtype=float)

    models = {
        "M0_Accessibility_only": np.column_stack([x_access]),
        "M1_Development_PC1_only": np.column_stack([dev]),
        "M2_Main_Accessibility_plus_Development_PC1": np.column_stack([x_access, dev]),
        "M3_Sensitivity_plus_Nutrition": np.column_stack([x_access, dev, nutrition]),
        "M4_Sensitivity_plus_UHC": np.column_stack([x_access, dev, uhc]),
        "M5_Sensitivity_plus_Nutrition_plus_UHC": np.column_stack([x_access, dev, nutrition, uhc]),
    }
    valid = np.isfinite(y)
    for X in models.values():
        valid &= np.isfinite(X).all(axis=1)
    y = y[valid]
    if len(y) < MIN_SAMPLE_SIZE_OVERALL:
        return []

    rows = []
    main_cv = np.nan
    for model_name, X in models.items():
        X = X[valid]
        try:
            gam = fit_gam_matrix_general(X, y)
            pred = gam.predict(X)
            cv_pred = cv_predictions_gam_general(X, y)
            m = metric_dict(y, pred, prefix="")
            cv = metric_dict(y, cv_pred, prefix="CV_")
            if model_name == "M2_Main_Accessibility_plus_Development_PC1":
                main_cv = cv["CV_R2"]
            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Model": model_name,
                "N": len(y),
                "Predictor_Count": X.shape[1],
                "R2": m["R2"],
                "RMSE_years": m["RMSE"],
                "MAE_years": m["MAE"],
                "CV_R2": cv["CV_R2"],
                "CV_RMSE_years": cv["CV_RMSE"],
                "CV_MAE_years": cv["CV_MAE"],
                "AIC": get_gam_stat(gam, "AIC"),
                "GCV": get_gam_stat(gam, "GCV"),
                "EDF": get_gam_stat(gam, "edof"),
                "Delta_CV_R2_vs_Main": cv["CV_R2"] - main_cv if np.isfinite(main_cv) else np.nan,
                "Purpose": "Nutrition and UHC sensitivity analysis",
            })
        except Exception as exc:
            print(f"Sensitivity model failed: {model_name}: {exc}")
    return rows


def cv_r2_for_subset(X, y):
    """Cross-validated R2 for a predictor matrix; empty X gives a null mean model."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    n_splits = min(CV_FOLDS, n)
    if n_splits < 3:
        return np.nan

    pred = np.full(n, np.nan)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)

    if X.size == 0 or X.shape[1] == 0:
        for train_idx, test_idx in kfold.split(np.arange(n)):
            pred[test_idx] = np.mean(y[train_idx])
    else:
        for train_idx, test_idx in kfold.split(X):
            model = fit_gam_matrix_general(X[train_idx], y[train_idx])
            pred[test_idx] = model.predict(X[test_idx])

    return r2_score(y, pred)


def uhc_sensitivity_hierarchical_rows(data, access_col, subset_name):
    """
    Three-variable hierarchical partitioning for UHC sensitivity:
    A = development-adjusted accessibility
    D = Development-PC1
    U = UHC_Index
    """
    rows = []
    min_n = subset_min_n(subset_name)
    adjusted_col = f"Adjusted_{access_col}"
    required = [
        "LifeExpectancy",
        adjusted_col,
        "Development_PC1",
        "UHC_Index",
    ]
    tmp = data.dropna(subset=required).copy()
    if len(tmp) < min_n:
        return rows

    A = pd.to_numeric(tmp[adjusted_col], errors="coerce").to_numpy(dtype=float)
    D = tmp["Development_PC1"].to_numpy(dtype=float)
    U = tmp["UHC_Index"].to_numpy(dtype=float)
    y = tmp["LifeExpectancy"].to_numpy(dtype=float)

    valid = np.isfinite(A) & np.isfinite(D) & np.isfinite(U) & np.isfinite(y)
    A, D, U, y = A[valid], D[valid], U[valid], y[valid]
    if len(y) < min_n:
        return rows

    variables = {
        "Development-adjusted accessibility": A.reshape(-1, 1),
        "Development-PC1": D.reshape(-1, 1),
        "UHC sensitivity": U.reshape(-1, 1),
    }
    names = list(variables.keys())

    # CV-R2 for all subsets.
    subset_scores = {frozenset(): cv_r2_for_subset(np.empty((len(y), 0)), y)}
    for mask in range(1, 1 << len(names)):
        active = [names[i] for i in range(len(names)) if mask & (1 << i)]
        X = np.column_stack([variables[name].ravel() for name in active])
        subset_scores[frozenset(active)] = cv_r2_for_subset(X, y)

    full_set = frozenset(names)
    full_r2 = subset_scores[full_set]
    null_r2 = subset_scores[frozenset()]
    total_explained = full_r2 - null_r2
    main_without_uhc = subset_scores[frozenset(["Development-adjusted accessibility", "Development-PC1"])]

    for name in names:
        increments = []
        for subset, score in subset_scores.items():
            if name in subset:
                continue
            with_name = frozenset(set(subset) | {name})
            increments.append(subset_scores[with_name] - score)
        contribution = float(np.nanmean(increments)) if len(increments) else np.nan
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "Variable": name,
            "N": len(y),
            "CV_R2_Null": null_r2,
            "CV_R2_Main_Basic_Access_plus_Development": main_without_uhc,
            "CV_R2_Full_With_UHC": full_r2,
            "Delta_CV_R2_UHC_Model_minus_Main_Basic": full_r2 - main_without_uhc,
            "Hierarchical_Contribution_CV_R2": contribution,
            "Contribution_Percent_of_Total_Explained": (
                contribution / total_explained * 100
                if np.isfinite(total_explained) and total_explained != 0 else np.nan
            ),
            "Note": "Three-variable dominance analysis using adjusted accessibility, basic Development-PC1, and UHC.",
        })

    return rows


def uhc_sensitivity_rows(data, access_col, subset_name):
    """Compare main basic model against UHC-adjusted and UHC+continent-FE models."""
    rows = []
    min_n = subset_min_n(subset_name)
    required = [
        "LifeExpectancy",
        access_col,
        "Development_PC1",
        "UHC_Index",
        "Continent",
    ]
    tmp = data.dropna(subset=required).copy()
    if len(tmp) < min_n:
        return rows

    raw_access = raw_access_vector(tmp, access_col)
    development = tmp["Development_PC1"].to_numpy(dtype=float)
    uhc = tmp["UHC_Index"].to_numpy(dtype=float)
    y = tmp["LifeExpectancy"].to_numpy(dtype=float)

    valid = np.isfinite(raw_access) & np.isfinite(development) & np.isfinite(uhc) & np.isfinite(y)
    tmp = tmp.loc[valid].copy()
    raw_access = raw_access[valid]
    development = development[valid]
    uhc = uhc[valid]
    y = y[valid]

    if len(y) < min_n:
        return rows

    X_basic = np.column_stack([raw_access, development])
    X_uhc = np.column_stack([raw_access, development, uhc])

    dummies = pd.get_dummies(
        tmp["Continent"].fillna("Unknown"),
        prefix="Continent",
        drop_first=True,
        dtype=float,
    )

    try:
        basic_gam = fit_gam_matrix_general(X_basic, y)
        basic_pred = basic_gam.predict(X_basic)
        basic_cv_pred = cv_predictions_gam_general(X_basic, y)
        basic_metrics = metric_dict(y, basic_pred, prefix="")
        basic_cv = metric_dict(y, basic_cv_pred, prefix="CV_")

        uhc_gam = fit_gam_matrix_general(X_uhc, y)
        uhc_pred = uhc_gam.predict(X_uhc)
        uhc_cv_pred = cv_predictions_gam_general(X_uhc, y)
        uhc_metrics = metric_dict(y, uhc_pred, prefix="")
        uhc_cv = metric_dict(y, uhc_cv_pred, prefix="CV_")

        row = {
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Subset": subset_name,
            "N": len(y),
            "Main_Model": "s(Accessibility)+s(Development-PC1)",
            "UHC_Sensitivity_Model": "s(Accessibility)+s(Development-PC1)+s(UHC)",
            "Main_R2": basic_metrics["R2"],
            "Main_CV_R2": basic_cv["CV_R2"],
            "Main_CV_RMSE_years": basic_cv["CV_RMSE"],
            "UHC_R2": uhc_metrics["R2"],
            "UHC_CV_R2": uhc_cv["CV_R2"],
            "UHC_CV_RMSE_years": uhc_cv["CV_RMSE"],
            "Delta_CV_R2_UHC_minus_Main": uhc_cv["CV_R2"] - basic_cv["CV_R2"],
            "Main_AIC": get_gam_stat(basic_gam, "AIC"),
            "UHC_AIC": get_gam_stat(uhc_gam, "AIC"),
            "Main_GCV": get_gam_stat(basic_gam, "GCV"),
            "UHC_GCV": get_gam_stat(uhc_gam, "GCV"),
            "Main_Access_Effect_Range_years": effect_range_for_term(basic_gam, 0, y),
            "UHC_Access_Effect_Range_years": effect_range_for_term(uhc_gam, 0, y),
            "UHC_Term_Effect_Range_years": effect_range_for_term(uhc_gam, 2, y),
            "Main_Access_p_value": get_gam_p_value(basic_gam, 0),
            "UHC_Model_Access_p_value": get_gam_p_value(uhc_gam, 0),
            "UHC_Model_UHC_p_value": get_gam_p_value(uhc_gam, 2),
            "Status": "OK",
        }

        if dummies.shape[1] > 0:
            X_uhc_fe = np.column_stack([X_uhc, dummies.to_numpy(dtype=float)])
            uhc_fe_gam = fit_gam_matrix_mixed(X_uhc_fe, y, n_smooth=3)
            uhc_fe_pred = uhc_fe_gam.predict(X_uhc_fe)
            uhc_fe_cv_pred = cv_predictions_gam_mixed(X_uhc_fe, y, n_smooth=3)
            uhc_fe_metrics = metric_dict(y, uhc_fe_pred, prefix="")
            uhc_fe_cv = metric_dict(y, uhc_fe_cv_pred, prefix="CV_")
            row.update({
                "UHC_FE_R2": uhc_fe_metrics["R2"],
                "UHC_FE_CV_R2": uhc_fe_cv["CV_R2"],
                "UHC_FE_CV_RMSE_years": uhc_fe_cv["CV_RMSE"],
                "Delta_CV_R2_UHC_FE_minus_UHC": uhc_fe_cv["CV_R2"] - uhc_cv["CV_R2"],
                "UHC_FE_AIC": get_gam_stat(uhc_fe_gam, "AIC"),
                "UHC_FE_GCV": get_gam_stat(uhc_fe_gam, "GCV"),
                "UHC_FE_Access_Effect_Range_years": effect_range_for_term(uhc_fe_gam, 0, y),
                "Continent_Dummy_Count": int(dummies.shape[1]),
                "Continent_Dummies": "; ".join(dummies.columns.tolist()),
            })

        rows.append(row)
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
    model_comparison_all_rows = []
    residual_diagnostic_rows = []
    country_residual_all_rows = []
    regional_fe_rows = []
    collinearity_pairwise_all_rows = []
    collinearity_vif_all_rows = []
    predictor_set_rows = []
    uhc_sensitivity_all_rows = []
    uhc_sensitivity_hp_rows = []

    subset_specs = [("All_Countries", df)]
    for group in gdp_groups:
        subset_specs.append((group, df[df["GDP_Group"] == group].copy()))

    for access_col in all_access_cols:
        for subset_name, subset_df in subset_specs:
            try:
                data2, X, y, *_ = build_model_arrays(subset_df, access_col, use_adjusted_access=False)
                if len(y) < subset_min_n(subset_name):
                    continue

                gam_term_rows.extend(smooth_term_diagnostics(subset_df, access_col, subset_name))
                model_comparison_all_rows.extend(model_comparison_rows(subset_df, access_col, subset_name))
                residual_rows_tmp, country_rows_tmp = residual_rows(subset_df, access_col, subset_name)
                residual_diagnostic_rows.extend(residual_rows_tmp)
                country_residual_all_rows.extend(country_rows_tmp)
                regional_fe_rows.extend(regional_fe_robustness_rows(subset_df, access_col, subset_name))
                uhc_sensitivity_all_rows.extend(uhc_sensitivity_rows(subset_df, access_col, subset_name))
                uhc_sensitivity_hp_rows.extend(uhc_sensitivity_hierarchical_rows(subset_df, access_col, subset_name))
                pair_rows, vif_rows = collinearity_rows(subset_df, access_col, subset_name)
                collinearity_pairwise_all_rows.extend(pair_rows)
                collinearity_vif_all_rows.extend(vif_rows)
            except Exception as exc:
                gam_term_rows.append({
                    "Access_Type": ACCESS_SHORT_NAME.get(access_col, access_col),
                    "Subset": subset_name,
                    "Term": "Extended_Diagnostics_Failed",
                    "Error": str(exc),
                })

    # Evaluate variable sets for all countries and composite accessibility only.
    predictor_set_rows.extend(predictor_set_comparison_rows(df, "Composite_Accessibility"))

    return {
        "GAM_Term_Diagnostics": pd.DataFrame(gam_term_rows),
        "Model_Comparison_Table": pd.DataFrame(model_comparison_all_rows),
        "Residual_Diagnostics": pd.DataFrame(residual_diagnostic_rows),
        "Country_Residuals": pd.DataFrame(country_residual_all_rows),
        "Regional_FE_Robustness_Table": pd.DataFrame(regional_fe_rows),
        "Collinearity_Pairwise_Table": pd.DataFrame(collinearity_pairwise_all_rows),
        "Collinearity_VIF_Table": pd.DataFrame(collinearity_vif_all_rows),
        "Development_PC1_Input_Diagnostics": development_pc1_input_diagnostics(df),
        "Predictor_Set_Comparison_Table": pd.DataFrame(predictor_set_rows),
        "UHC_Sensitivity_Table": pd.DataFrame(uhc_sensitivity_all_rows),
        "UHC_Sensitivity_Hierarchical_Partitioning": pd.DataFrame(uhc_sensitivity_hp_rows),
    }


def save_extended_diagnostics(diagnostics):
    for name, df_out in diagnostics.items():
        out_csv = os.path.join(TABLE_DIR, f"{name}.csv")
        df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"Saved: {out_csv}")


# =============================================================================
# 8. Summary table
# =============================================================================

def save_summary_outputs(summary_rows, contribution_rows, model_data):
    summary_df = pd.DataFrame(summary_rows)

    summary_csv = os.path.join(
        TABLE_DIR,
        "Analysis_Summary.csv",
    )
    summary_df.to_csv(
        summary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    model_data_path = os.path.join(
        TABLE_DIR,
        "Model_Data_With_Adjusted_Accessibility.csv",
    )
    model_data.to_csv(
        model_data_path,
        index=False,
        encoding="utf-8-sig",
    )

    contribution_df = pd.DataFrame(contribution_rows)

    contribution_csv = os.path.join(
        TABLE_DIR,
        "Hierarchical_Partitioning_Results.csv",
    )
    contribution_df.to_csv(
        contribution_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved: {summary_csv}")
    print(f"Saved: {model_data_path}")
    print(f"Saved: {contribution_csv}")

    if contribution_df.empty:
        return

    show_cols = [
        "Access_Type",
        "Subset",
        "Variable",
        "N",
        "CV_R2_Access_Only",
        "CV_R2_Development_Only",
        "CV_R2_Full",
        "Unique_Contribution",
        "Shared_Contribution",
        "Hierarchical_Contribution",
        "Contribution_Percent",
    ]

    display_df = contribution_df[show_cols].copy()

    for col in [
        "CV_R2_Access_Only",
        "CV_R2_Development_Only",
        "CV_R2_Full",
        "Unique_Contribution",
        "Shared_Contribution",
        "Hierarchical_Contribution",
    ]:
        display_df[col] = display_df[col].map(
            lambda value: (
                f"{value:.3f}"
                if pd.notna(value)
                else ""
            )
        )

    display_df["Contribution_Percent"] = (
        display_df["Contribution_Percent"].map(
            lambda value: (
                f"{value:.1f}%"
                if pd.notna(value)
                else ""
            )
        )
    )

    fig_height = max(
        5.5,
        0.43 * (len(display_df) + 3),
    )

    fig, ax = plt.subplots(
        figsize=(22, fig_height),
        dpi=300,
    )
    ax.axis("off")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.25)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#d9edf7")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f7")

    ax.set_title(
        "Hierarchical Partitioning of Life Expectancy Explained Variance",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )

    table_path = os.path.join(
        TABLE_DIR,
        "Hierarchical_Partitioning_Table.svg",
    )
    plt.savefig(
        table_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {table_path}")

    overall = contribution_df[
        contribution_df["Subset"] == "All_Countries"
    ].copy()

    if not overall.empty:
        overall["Label"] = (
            overall["Access_Type"]
            + " | "
            + overall["Variable"]
        )

        overall = overall.sort_values(
            "Hierarchical_Contribution",
            ascending=True,
        )

        fig, ax = plt.subplots(
            figsize=(11, 7),
            dpi=300,
        )

        bars = ax.barh(
            overall["Label"],
            overall["Hierarchical_Contribution"],
        )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(
            "Hierarchical contribution to cross-validated R²",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_title(
            "Relative Contribution to Life Expectancy",
            fontsize=14,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, value in zip(
            bars,
            overall["Hierarchical_Contribution"],
        ):
            ax.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f" {value:.3f}",
                va="center",
                fontsize=9,
            )

        bar_path = os.path.join(
            TABLE_DIR,
            "Hierarchical_Contribution_Barplot.svg",
        )
        plt.tight_layout()
        plt.savefig(
            bar_path,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        print(f"Saved: {bar_path}")


# =============================================================================
# 9. Main workflow
# =============================================================================

def main():
    print("=" * 90)
    print(
        "Life Expectancy GAM with Development-adjusted Accessibility "
        "and Hierarchical Partitioning"
    )
    print("=" * 90)

    # =========================================================================
    # 1. Read and prepare data
    # =========================================================================
    df, summary_rows = load_and_prepare()

    # Create development-adjusted accessibility variables.
    df, adjustment_rows = create_all_adjusted_accessibilities(df)
    summary_rows.extend(adjustment_rows)

    scheme_title = (
        "Development-PC1: GDP + Urbanization + Vehicle ownership; UHC in sensitivity analyses"
    )

    figure_rows = []
    contribution_rows = []

    # =========================================================================
    # 2. Use the common CVD output structure
    #
    # Four accessibility measures.
    #   Composite / High / Medium / Low
    #
    # Four figures per accessibility measure.
    #   All countries / High GDP / Medium GDP / Low GDP
    #
    # Total figure count.
    # 4 × 4 = 16 figures.
    # =========================================================================
    all_access_cols = [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    gdp_groups = [
        "High_GDP",
        "Medium_GDP",
        "Low_GDP",
    ]

    for access_col in all_access_cols:
        short = ACCESS_SHORT_NAME[access_col]

        # ---------------------------------------------------------------------
        # 2.1 All-country figure
        # ---------------------------------------------------------------------
        if access_col == "Composite_Accessibility":
            overall_filename = "Figure_00_Composite_All_Countries.svg"
        else:
            overall_filename = f"Figure_{short}_All_Countries.svg"

        overall_path = os.path.join(
            FIG_DIR,
            overall_filename,
        )

        figure_row, rows = plot_mega_panel(
            df=df,
            access_col=access_col,
            subset_name="All_Countries",
            output_path=overall_path,
            scheme_title=scheme_title,
        )

        if figure_row is not None:
            figure_rows.append(figure_row)
            contribution_rows.extend(rows)

        # ---------------------------------------------------------------------
        # 2.2 GDP-group figures: high, medium and low
        # Include GDP-group figures for composite accessibility.
        # ---------------------------------------------------------------------
        for group in gdp_groups:
            subset_df = df[df["GDP_Group"] == group].copy()

            subgroup_path = os.path.join(
                FIG_DIR,
                f"Figure_{short}_{group}.svg",
            )

            figure_row, rows = plot_mega_panel(
                df=subset_df,
                access_col=access_col,
                subset_name=group,
                output_path=subgroup_path,
                scheme_title=scheme_title,
            )

            if figure_row is not None:
                figure_rows.append(figure_row)
                contribution_rows.extend(rows)

    # =========================================================================
    # 3. Additional composite all-country figure with continent fixed effects
    # Reuse plot_mega_panel() with the fixed-effects specification.
    #    LifeExpectancy = s(Accessibility) + s(Development-PC1) + Continent FE
    # =========================================================================
    fe_path = os.path.join(
        FIG_DIR,
        "Figure_Continent_FE_Composite_All_Countries.svg",
    )

    fe_figure_row, _ = plot_mega_panel(
        df=df,
        access_col="Composite_Accessibility",
        subset_name="All_Countries",
        output_path=fe_path,
        scheme_title=scheme_title,
        fixed_effect_col="Continent",
        model_label="Continent FE GAM",
        compute_contribution=False,
    )

    if fe_figure_row is not None:
        figure_rows.append(fe_figure_row)

    # =========================================================================
    # 3. Export model diagnostic tables without curve-shape or turning-point analyses
    # =========================================================================
    print("\n开始输出新增模型诊断表（不含 U 型 / 拐点 / 导数分析）……")
    extended_diagnostics = compute_extended_diagnostics(
        df=df,
        all_access_cols=all_access_cols,
        gdp_groups=gdp_groups,
    )
    save_extended_diagnostics(extended_diagnostics)

    # =========================================================================
    # 4. Save summary tables
    # =========================================================================
    save_summary_outputs(
        summary_rows=summary_rows + figure_rows,
        contribution_rows=contribution_rows,
        model_data=df,
    )

    # =========================================================================
    # 4. Report completion
    # =========================================================================
    print("\n全部完成")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"主图目录：{FIG_DIR}")
    print(f"表格目录：{TABLE_DIR}")
    print(f"成功生成主图数：{len(figure_rows)}")
    print(f"层次分割记录数：{len(contribution_rows)}")

    expected = 17
    print(f"理论应生成主图数：{expected}（16 张常规图 + 1 张 Composite 大陆固定效应图）")

    if len(figure_rows) < expected:
        print(
            "注意：实际生成图数少于 16，通常是某些 GDP 分组样本量不足，"
            "被 plot_mega_panel() 自动跳过。"
        )

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行错误：{exc}")
        import traceback
        traceback.print_exc()
