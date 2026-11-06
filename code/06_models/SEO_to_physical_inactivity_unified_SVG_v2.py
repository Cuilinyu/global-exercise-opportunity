#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze insufficient physical activity among adults aged 18+ (age-standardized, both
sexes, %). Baseline GAM: Physical inactivity = s(Accessibility) + s(Development-PC1).
The fixed-effects GAM adds linear continent dummy terms. Development-PC1 = PCA[log(GDP
per capita), Urbanization rate, log(Vehicle ownership + 1)]. Read composite
accessibility from Composite_Accessibility in national_accessibility_with_CSEOA.xlsx.
Export four baseline and four fixed-effects figures (Composite/High/Medium/Low);
Figure_Summary, Model_Comparison_Table, Continent_FE_Robustness_Table and
Development_PC1_Loadings as CSV/PNG; Matching_Summary.csv, Smooth_Term_Diagnostics.csv,
Residual_Diagnostics.csv, Country_Residuals.csv and Model_Data.csv; and
Pearson_correlation.png/Spearman_correlation.png. WHO inactivity estimates refer to
2021. Socioeconomic data use TARGET_SOCIO_YEAR where available, otherwise the latest
eligible earlier year. Figures combine exposure and outcome histograms with a central
scatter plot; colour represents Development-PC1, shape GDP group and area population.
The black curve shows the accessibility partial effect adjusted for development and, in
fixed-effects figures, continent, shifted to the outcome mean.
"""

import os
import re
import glob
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
PATH_ACTIVITY = (
    "D:\\科研小组\\数据\\数据来源\\insufficient physical activity data.csv"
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
# Accept a CSV path or a vehicle_data directory; search the directory for a suitable CSV.
PATH_VEHICLE = (
    "D:\\科研小组\\数据\\数据来源\\2022年人均机动车拥有量.csv"
)

# Output directory.
OUTPUT_DIR = (
    "D:\\科研小组\\代码\\画图\\统一画图\\physical_inactivity_accessibility_PC1"
)

# Years and statistical parameters.
TARGET_ACTIVITY_YEAR = 2021
TARGET_SOCIO_YEAR = 2022
GDP_THRESHOLDS = [4466, 13845]
MIN_SAMPLE_SIZE_OVERALL = 30
CV_FOLDS = 5
CV_RANDOM_STATE = 42

# Development-PC1: GDP, urbanization and vehicle ownership.
DEVELOPMENT_PC1_VARIABLES = [
    "Log_GDP",
    "Urbanization_Rate",
    "Log_Vehicle_Ownership",
]

# Fixed PCA weights for composite accessibility.
ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}

# Common SVG and layout settings for panels c/d/e/f.
SVG_FIGSIZE = (7.087, 5.20)   # width, height (inch)
TOP_H = 1.00                  # Relative height of the top exposure histogram.
MAIN_H = 4.25                 # Relative height of the main panel.
MAIN_W = 5.60                 # Relative width of the main panel.
RHIST_W = 1.00                # Relative width of the right-hand outcome histogram.
SVG_DPI = 300
HIST_BINS = 35
FONT_FAMILY = "Arial"


# =============================================================================
# 2. Analysis definitions
# =============================================================================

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
# 3. Derived output folders and plotting defaults
# =============================================================================

FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
HEATMAP_DIR = os.path.join(OUTPUT_DIR, "heatmaps")
for directory in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, HEATMAP_DIR]:
    os.makedirs(directory, exist_ok=True)

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "axes.unicode_minus": False,
    "font.size": 10,
    "svg.fonttype": "none",  # Retain editable text.
})

def flatten_svg_groups(svg_path):
    """Remove only structurally unnecessary SVG groups; preserve text/transform/style groups."""
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    q = f"{{{ns}}}"
    tree = ET.parse(svg_path)
    root = tree.getroot()

    def contains_text(node):
        return any(x.tag in (q + "text", q + "tspan") for x in node.iter())

    def walk(parent):
        for child in list(parent):
            walk(child)
            if child.tag != q + "g" or contains_text(child):
                continue
            # Keep groups carrying visual semantics/inheritance.
            attrs = set(child.attrib)
            if attrs - {"id"}:
                continue
            idx = list(parent).index(child)
            parent.remove(child)
            for grandchild in list(child):
                parent.insert(idx, grandchild)
                idx += 1

    walk(root)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)


def save_clean_svg(fig, path):
    # Do not use bbox_inches='tight': exact canvas width/height must stay identical.
    fig.savefig(path, format="svg", dpi=SVG_DPI)
    plt.close(fig)
    try:
        flatten_svg_groups(path)
    except Exception as exc:
        print(f"SVG group cleanup skipped for {path}: {exc}")


# =============================================================================
# 3. Shared utilities
# =============================================================================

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
        text = str(col).strip().lower()
        if any(k in text for k in keywords) and not any(k in text for k in exclude):
            return col
    return None


def normalize_continent(value):
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip().lower()

    mapping = {
        "europe": "Europe",
        "africa": "Africa",
        "asia": "Asia",
        "oceania": "Oceania",
        "north america": "North America",
        "south america": "South America",
        "central america": "Central America",
        "latin america": "South America",
    }

    if text in mapping:
        return mapping[text]

    for key, label in mapping.items():
        if key in text:
            return label

    return str(value).strip() or "Unknown"


def safe_float(value):
    try:
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            arr = np.asarray(value, dtype=float).ravel()
            return float(arr[0]) if arr.size else np.nan
        return float(value)
    except Exception:
        return np.nan


def choose_csv_from_path(path, preferred_keywords=()):
    if os.path.isfile(path):
        return path

    if not os.path.isdir(path):
        raise FileNotFoundError(f"路径不存在：{path}")

    candidates = []
    for pattern in ["*.csv", "*.CSV", "*.txt"]:
        candidates.extend(glob.glob(os.path.join(path, pattern)))

    if not candidates:
        raise FileNotFoundError(f"文件夹中没有找到 CSV/TXT：{path}")

    def score(file_path):
        name = os.path.basename(file_path).lower()
        keyword_score = sum(5 for k in preferred_keywords if k.lower() in name)
        size_score = min(os.path.getsize(file_path) / 1_000_000, 5)
        return keyword_score + size_score

    selected = max(candidates, key=score)
    print(f"自动选择数据文件：{selected}")
    return selected


# =============================================================================
# 4. Read data
# =============================================================================

def load_world_bank(path, value_name, target_year=TARGET_SOCIO_YEAR):
    """Read World Bank wide-format data using the target year, or the latest available year
    not later than it.
    """
    last_columns = None

    for skiprows in [4, 3, 0]:
        try:
            df = robust_read_csv(path, skiprows=skiprows)
        except Exception:
            continue

        rename_map = {}
        for col in df.columns:
            text = str(col).strip()
            rename_map[col] = text[:-2] if re.fullmatch(r"\d{4}\.0", text) else text
        df = df.rename(columns=rename_map)
        last_columns = list(df.columns)

        country_col = None
        for candidate in ["Country Name", "Country", "Entity", "Location", "Area"]:
            if candidate in df.columns:
                country_col = candidate
                break

        if country_col is None:
            continue

        year_cols = []
        for col in df.columns:
            text = str(col).strip()
            if re.fullmatch(r"\d{4}", text):
                year_cols.append(int(text))

        valid_years = sorted(y for y in year_cols if y <= target_year)
        if not valid_years:
            continue

        used_year = target_year if target_year in valid_years else max(valid_years)
        year_col = str(used_year)

        out = df[[country_col, year_col]].copy()
        out.columns = ["Standard_Country", value_name]
        out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
        out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
        out = out[
            (~out["Standard_Country"].apply(is_region))
            & out[value_name].notna()
        ]

        print(
            f"读取 {os.path.basename(path)}：skiprows={skiprows}, "
            f"year={used_year}, N={len(out)}"
        )

        result = (
            out.groupby("Standard_Country", as_index=False)[value_name]
            .mean()
        )
        result[f"{value_name}_Data_Year"] = used_year
        return result

    raise ValueError(
        f"{path} 中无法识别国家列和年份列。\n"
        f"最后读取到的列名：{last_columns[:20] if last_columns else 'None'}"
    )


def load_physical_inactivity():
    """Read WHO insufficient physical activity estimates for both sexes, ages 18+,
    age-standardized and the target year.
    """
    df = robust_read_csv(PATH_ACTIVITY)

    country_col = "Location" if "Location" in df.columns else find_column(
        df, ["location", "country", "entity", "area"]
    )
    year_col = "Period" if "Period" in df.columns else find_column(
        df, ["period", "year", "time"]
    )
    value_col = (
        "FactValueNumeric"
        if "FactValueNumeric" in df.columns
        else find_column(df, ["factvaluenumeric", "numeric", "value"], exclude=["low", "high"])
    )

    if country_col is None or year_col is None or value_col is None:
        raise ValueError(
            "身体活动不足率文件无法识别 Location、Period 或 FactValueNumeric。"
        )

    work = df.copy()

    if "Dim1" in work.columns:
        sex_mask = work["Dim1"].astype(str).str.strip().str.lower().eq("both sexes")
        if sex_mask.any():
            work = work[sex_mask].copy()

    if "Dim2" in work.columns:
        age_mask = work["Dim2"].astype(str).str.contains("18", case=False, na=False)
        if age_mask.any():
            work = work[age_mask].copy()

    if "Location type" in work.columns:
        country_mask = work["Location type"].astype(str).str.lower().eq("country")
        if country_mask.any():
            work = work[country_mask].copy()

    work[year_col] = pd.to_numeric(work[year_col], errors="coerce")
    available_years = sorted(
        int(y) for y in work[year_col].dropna().unique()
        if y <= TARGET_ACTIVITY_YEAR
    )

    if not available_years:
        raise ValueError(
            f"身体活动不足率文件中没有不晚于 {TARGET_ACTIVITY_YEAR} 的年份。"
        )

    used_year = (
        TARGET_ACTIVITY_YEAR
        if TARGET_ACTIVITY_YEAR in available_years
        else max(available_years)
    )

    out = work[work[year_col] == used_year][
        [country_col, value_col]
    ].copy()
    out.columns = ["Standard_Country", "Physical_Inactivity_Pct"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Physical_Inactivity_Pct"] = pd.to_numeric(
        out["Physical_Inactivity_Pct"], errors="coerce"
    )

    out = out[
        (~out["Standard_Country"].apply(is_region))
        & out["Physical_Inactivity_Pct"].between(0, 100, inclusive="both")
    ]

    result = (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Physical_Inactivity_Pct"]
        .mean()
    )
    result["Physical_Inactivity_Data_Year"] = used_year

    print(
        f"身体活动不足率：year={used_year}, "
        f"N={len(result)}, "
        f"range={result['Physical_Inactivity_Pct'].min():.2f}–"
        f"{result['Physical_Inactivity_Pct'].max():.2f}%"
    )

    return result


def load_gdp():
    out = load_world_bank(
        PATH_GDP,
        "GDP_per_capita_USD",
        target_year=TARGET_SOCIO_YEAR,
    )
    return out[out["GDP_per_capita_USD"] > 0]


def load_urbanization():
    """Read World Bank wide-format, processed country-value or long-format
    Country/Year/Value data.
    """
    try:
        out = load_world_bank(
            PATH_URBAN,
            "Urbanization_Rate",
            target_year=TARGET_SOCIO_YEAR,
        )
        return out[
            out["Urbanization_Rate"].between(0, 100, inclusive="both")
        ]
    except Exception:
        pass

    df = robust_read_csv(PATH_URBAN)

    country_col = find_column(
        df, ["country", "nation", "area", "location", "entity"]
    ) or df.columns[0]

    year_col = find_column(df, ["year", "period", "time"])
    value_col = find_column(
        df,
        ["urban", "rate", "value", "percent", "ratio"],
        exclude=["country", "code", "year", "period"],
    )

    if value_col is None:
        candidates = [
            c for c in df.columns
            if c not in [country_col, year_col]
        ]
        value_col = candidates[0]

    work = df.copy()
    used_year = TARGET_SOCIO_YEAR

    if year_col is not None:
        work[year_col] = pd.to_numeric(work[year_col], errors="coerce")
        valid_years = sorted(
            int(y) for y in work[year_col].dropna().unique()
            if y <= TARGET_SOCIO_YEAR
        )
        if valid_years:
            used_year = (
                TARGET_SOCIO_YEAR
                if TARGET_SOCIO_YEAR in valid_years
                else max(valid_years)
            )
            work = work[work[year_col] == used_year].copy()

    out = work[[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "Urbanization_Rate"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["Urbanization_Rate"] = parse_numeric(out["Urbanization_Rate"])
    out = out[
        (~out["Standard_Country"].apply(is_region))
        & out["Urbanization_Rate"].between(0, 100, inclusive="both")
    ]

    result = (
        out.dropna()
        .groupby("Standard_Country", as_index=False)["Urbanization_Rate"]
        .mean()
    )
    result["Urbanization_Rate_Data_Year"] = used_year

    print(f"城市化率：year={used_year}, N={len(result)}")
    return result


def load_vehicle_ownership():
    """Detect vehicle-ownership data and select each country's latest year not later than
    TARGET_SOCIO_YEAR. Use country values directly if no year column exists. Export the
    selected year for each country.
    """
    path = choose_csv_from_path(
        PATH_VEHICLE,
        preferred_keywords=[
            "vehicle", "car", "motor", "ownership", "车辆", "汽车"
        ],
    )

    # Try World Bank wide format first.
    try:
        df = None
        for skiprows in [4, 3, 0]:
            try:
                candidate = robust_read_csv(path, skiprows=skiprows)
            except Exception:
                continue

            rename_map = {}
            for col in candidate.columns:
                value = str(col).strip()
                rename_map[col] = (
                    value[:-2] if re.fullmatch(r"\d{4}\.0", value) else value
                )
            candidate = candidate.rename(columns=rename_map)

            country_col = None
            for c in ["Country Name", "Country", "Entity", "Location", "Area"]:
                if c in candidate.columns:
                    country_col = c
                    break

            year_cols = [
                str(c).strip()
                for c in candidate.columns
                if re.fullmatch(r"\d{4}", str(c).strip())
                and int(str(c).strip()) <= TARGET_SOCIO_YEAR
            ]

            if country_col is not None and year_cols:
                df = candidate
                break

        if df is not None:
            year_cols = sorted(year_cols, key=int, reverse=True)

            work = df[[country_col] + year_cols].copy()
            work["Standard_Country"] = work[country_col].apply(standard_country)

            # For each country, select the latest non-null value at or before the target year.
            values = []
            years_used = []

            for _, row in work.iterrows():
                selected_value = np.nan
                selected_year = np.nan

                for year_col in year_cols:
                    value = pd.to_numeric(
                        pd.Series([row[year_col]]), errors="coerce"
                    ).iloc[0]

                    if pd.notna(value):
                        selected_value = value
                        selected_year = int(year_col)
                        break

                values.append(selected_value)
                years_used.append(selected_year)

            out = pd.DataFrame({
                "Standard_Country": work["Standard_Country"],
                "Vehicle_Ownership": values,
                "Vehicle_Ownership_Data_Year": years_used,
            })

            out = out[
                (~out["Standard_Country"].apply(is_region))
                & out["Vehicle_Ownership"].ge(0)
            ].dropna(subset=["Vehicle_Ownership"])

            result = (
                out.groupby("Standard_Country", as_index=False)
                .agg(
                    Vehicle_Ownership=("Vehicle_Ownership", "mean"),
                    Vehicle_Ownership_Data_Year=(
                        "Vehicle_Ownership_Data_Year", "max"
                    ),
                )
            )

            print(
                f"车辆拥有量按 World Bank 宽表读取："
                f"N={len(result)}, "
                f"年份范围="
                f"{int(result['Vehicle_Ownership_Data_Year'].min())}–"
                f"{int(result['Vehicle_Ownership_Data_Year'].max())}"
            )
            return result

    except Exception as exc:
        print(f"车辆拥有量宽表读取失败，改用通用长表读取：{exc}")

    # Standard long-format or processed data.
    df = robust_read_csv(path)

    country_col = find_column(
        df, ["country", "nation", "area", "location", "entity", "geo_name"]
    ) or df.columns[0]

    year_col = find_column(
        df, ["year", "period", "time", "dim_time"]
    )

    value_col = find_column(
        df,
        [
            "vehicle ownership", "vehicles", "vehicle",
            "motor vehicles", "passenger cars", "cars per",
            "car ownership", "factvaluenumeric", "index_n",
            "value", "车辆", "汽车"
        ],
        exclude=[
            "country", "code", "year", "period", "low", "high",
            "prefix", "comment"
        ],
    )

    if value_col is None:
        numeric_candidates = []

        for col in df.columns:
            if col in [country_col, year_col]:
                continue

            converted = parse_numeric(df[col])

            if converted.notna().sum() >= max(20, int(0.25 * len(df))):
                numeric_candidates.append(
                    (converted.notna().sum(), col)
                )

        if not numeric_candidates:
            raise ValueError(
                f"车辆拥有量文件无法识别数值列：{path}\n"
                f"列名：{list(df.columns)}"
            )

        value_col = max(numeric_candidates)[1]

    work = df.copy()
    work["Standard_Country"] = work[country_col].apply(standard_country)
    work["Vehicle_Ownership"] = parse_numeric(work[value_col])

    work = work[
        (~work["Standard_Country"].apply(is_region))
        & work["Vehicle_Ownership"].ge(0)
    ].copy()

    if year_col is not None:
        work["Vehicle_Ownership_Data_Year"] = pd.to_numeric(
            work[year_col], errors="coerce"
        )

        work = work[
            work["Vehicle_Ownership_Data_Year"] <= TARGET_SOCIO_YEAR
        ].copy()

        # Select the latest eligible year separately for each country.
        work = work.sort_values(
            ["Standard_Country", "Vehicle_Ownership_Data_Year"],
            ascending=[True, False],
        )

        latest_year = (
            work.groupby("Standard_Country")[
                "Vehicle_Ownership_Data_Year"
            ].transform("max")
        )

        work = work[
            work["Vehicle_Ownership_Data_Year"] == latest_year
        ].copy()

        result = (
            work.groupby("Standard_Country", as_index=False)
            .agg(
                Vehicle_Ownership=("Vehicle_Ownership", "mean"),
                Vehicle_Ownership_Data_Year=(
                    "Vehicle_Ownership_Data_Year", "max"
                ),
            )
        )
    else:
        result = (
            work.groupby("Standard_Country", as_index=False)
            .agg(
                Vehicle_Ownership=("Vehicle_Ownership", "mean")
            )
        )
        result["Vehicle_Ownership_Data_Year"] = np.nan

    if result.empty:
        raise ValueError("车辆拥有量处理后没有有效国家数据。")

    if result["Vehicle_Ownership_Data_Year"].notna().any():
        year_min = int(result["Vehicle_Ownership_Data_Year"].min())
        year_max = int(result["Vehicle_Ownership_Data_Year"].max())
        year_text = f"{year_min}–{year_max}"
    else:
        year_text = "文件无年份列"

    print(
        f"车辆拥有量：file={os.path.basename(path)}, "
        f"value_col={value_col}, N={len(result)}, "
        f"年份范围={year_text}"
    )

    return result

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
        raise ValueError(
            "无法识别可达性文件中的 country、facility_type 和 "
            "national_weighted_access。"
        )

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

    if "Continent" not in df.columns:
        df["Continent"] = "Unknown"
    if "Total_Population" not in df.columns:
        df["Total_Population"] = np.nan

    df["Standard_Country"] = df["Standard_Country"].apply(standard_country)
    df["Continent"] = df["Continent"].apply(normalize_continent)
    df["Facility_Type"] = (
        df["Facility_Type"].astype(str).str.strip().replace(FACILITY_MAPPING)
    )
    df["Access_Value"] = pd.to_numeric(df["Access_Value"], errors="coerce")
    df["Total_Population"] = pd.to_numeric(
        df["Total_Population"], errors="coerce"
    )

    df = df[
        df["Access_Value"].ge(0)
    ].dropna(subset=["Standard_Country", "Access_Value"])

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

    for col in ACCESS_WEIGHTS:
        if col not in wide.columns:
            raise ValueError(f"可达性文件缺少：{col}")
        wide[f"log_{col}"] = np.log1p(pd.to_numeric(wide[col], errors="coerce"))

    # Read CSEOA from country-level population-weighted results rather than recomputing it.
    wide["Composite_Accessibility"] = load_cseoa_from_table(wide["Standard_Country"])

    keep_cols = [
        "Standard_Country",
        "Continent",
        "Total_Population",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
        "log_High_Intensity_Sports_accessibility",
        "log_Medium_Intensity_Sports_accessibility",
        "log_Low_Intensity_Sports_accessibility",
    ]

    return wide[keep_cols]


# =============================================================================
# 5. PCA and data integration
# =============================================================================

def create_development_pc1(df):
    """
    Development-PC1 =
        PCA[
            log(GDP per capita),
            Urbanization rate,
            log(Vehicle ownership + 1)
        ]
    """
    out = df.copy()

    out["Log_GDP"] = np.where(
        out["GDP_per_capita_USD"] > 0,
        np.log(out["GDP_per_capita_USD"]),
        np.nan,
    )

    out["Log_Vehicle_Ownership"] = np.where(
        out["Vehicle_Ownership"] >= 0,
        np.log1p(out["Vehicle_Ownership"]),
        np.nan,
    )

    variables = DEVELOPMENT_PC1_VARIABLES

    complete = out[variables].notna().all(axis=1)

    if complete.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(
            f"Development-PC1 完整样本不足：N={complete.sum()}。\n"
            "请检查 GDP、城市化率和车辆拥有量的国家匹配情况。"
        )

    scaler = StandardScaler()
    z = scaler.fit_transform(out.loc[complete, variables])

    pca = PCA(n_components=len(variables))
    all_scores = pca.fit_transform(z)
    scores = all_scores[:, 0]
    loadings = pca.components_[0].copy()

    # Orient GDP loadings positively so that higher scores indicate higher development.
    ref_idx = variables.index("Log_GDP")
    if loadings[ref_idx] < 0:
        scores *= -1
        loadings *= -1

    out["Development_PC1"] = np.nan
    out.loc[complete, "Development_PC1"] = scores

    pca_rows = [{
        "Section": "PCA",
        "Item": "PC1_Explained_Variance",
        "Value": pca.explained_variance_ratio_[0],
        "N": int(complete.sum()),
        "Inputs": "; ".join(variables),
    }]

    for variable, loading in zip(variables, loadings):
        pca_rows.append({
            "Section": "PCA_Loading",
            "Item": variable,
            "Value": loading,
            "N": int(complete.sum()),
            "Inputs": "; ".join(variables),
        })

    print("\nDevelopment-PC1 diagnostics")
    print(f"  Complete N: {complete.sum()}")
    print(f"  PC1 explained variance: {pca.explained_variance_ratio_[0]:.2%}")
    for variable, loading in zip(variables, loadings):
        print(f"  {variable}: loading = {loading:.4f}")

    return out, pca, scaler, loadings, variables, pca_rows


def load_and_prepare():
    access = load_accessibility()
    activity = load_physical_inactivity()
    gdp = load_gdp()
    urban = load_urbanization()
    vehicle = load_vehicle_ownership()

    datasets = [
        ("Physical inactivity", activity),
        ("GDP", gdp),
        ("Urbanization", urban),
        ("Vehicle ownership", vehicle),
    ]

    merged = access.copy()
    matching_rows = []
    access_set = set(access["Standard_Country"])

    for name, data in datasets:
        data_set = set(data["Standard_Country"])
        matched = sorted(access_set & data_set)
        missing = sorted(access_set - data_set)

        matching_rows.append({
            "Section": "Matching",
            "Item": name,
            "Match_Rate": len(matched) / len(access_set),
            "Matched_N": len(matched),
            "Missing_N": len(missing),
            "Missing_Countries": "; ".join(missing),
        })

        merged = merged.merge(data, on="Standard_Country", how="left")

    low, high = GDP_THRESHOLDS
    merged["GDP_Group"] = np.select(
        [
            merged["GDP_per_capita_USD"] >= high,
            merged["GDP_per_capita_USD"] >= low,
        ],
        ["High_GDP", "Medium_GDP"],
        default="Low_GDP",
    )
    merged.loc[
        merged["GDP_per_capita_USD"].isna(),
        "GDP_Group"
    ] = np.nan

    # ---------------------------------------------------------------------
    # Development-PC1 country-matching diagnostics.
    # ---------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("Development-PC1 国家匹配诊断")
    print("=" * 90)

    diagnostic_columns = {
        "GDP": "GDP_per_capita_USD",
        "Urbanization": "Urbanization_Rate",
        "Vehicle ownership": "Vehicle_Ownership",
    }

    for label, column in diagnostic_columns.items():
        available_mask = merged[column].notna()
        print(
            f"{label}: 可达性国家中有值 N={available_mask.sum()} / "
            f"{len(merged)}"
        )

        missing_countries = merged.loc[
            ~available_mask, "Standard_Country"
        ].dropna().tolist()

        print(
            f"  缺失示例："
            f"{', '.join(missing_countries[:20]) if missing_countries else '无'}"
        )

    pc1_complete_mask = merged[
        [
            "GDP_per_capita_USD",
            "Urbanization_Rate",
            "Vehicle_Ownership",
        ]
    ].notna().all(axis=1)

    print(
        f"三项共同完整：N={pc1_complete_mask.sum()} / {len(merged)}"
    )

    complete_countries = merged.loc[
        pc1_complete_mask, "Standard_Country"
    ].dropna().tolist()

    print(
        f"完整国家示例："
        f"{', '.join(complete_countries[:30]) if complete_countries else '无'}"
    )
    print("=" * 90)

    merged, pca, scaler, loadings, pca_variables, pca_rows = (
        create_development_pc1(merged)
    )

    return (
        merged,
        matching_rows,
        pca_rows,
        pca,
        scaler,
        loadings,
        pca_variables,
    )


# =============================================================================
# 6. GAM utilities
# =============================================================================

def raw_access_vector(df, access_col):
    if access_col == "Composite_Accessibility":
        return pd.to_numeric(
            df[access_col], errors="coerce"
        ).to_numpy(dtype=float)

    raw = pd.to_numeric(df[access_col], errors="coerce")
    return np.where(raw >= 0, np.log1p(raw), np.nan)


def mixed_gam_terms(n_predictors, n_smooth=2, n_splines=8):
    """Use smooth terms for the first n_smooth predictors; remaining linear terms encode
    continent fixed effects.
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
        mixed_gam_terms(
            X.shape[1],
            n_smooth=n_smooth,
            n_splines=n_splines,
        ),
        lam=5.0,
        max_iter=300,
    ).fit(X, y)


def cv_predictions_gam_mixed(X, y, n_smooth=2):
    n = len(y)
    n_splits = min(CV_FOLDS, n)

    if n_splits < 3:
        return np.full(n, np.nan)

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )

    predictions = np.full(n, np.nan)

    for train_idx, test_idx in kfold.split(X):
        n_splines = 8 if len(train_idx) >= 50 else 6

        model = LinearGAM(
            mixed_gam_terms(
                X.shape[1],
                n_smooth=n_smooth,
                n_splines=n_splines,
            ),
            lam=5.0,
            max_iter=300,
        ).fit(X[train_idx], y[train_idx])

        predictions[test_idx] = model.predict(X[test_idx])

    return predictions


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
        f"{prefix}RMSE": np.sqrt(
            mean_squared_error(y[valid], pred[valid])
        ),
        f"{prefix}MAE": mean_absolute_error(
            y[valid], pred[valid]
        ),
    }


def partial_curve(gam, term, y):
    grid = gam.generate_X_grid(term=term, n=200)
    effect, ci = gam.partial_dependence(
        term=term,
        X=grid,
        width=0.95,
    )

    center = np.nanmean(effect)

    return (
        grid[:, term],
        effect - center + np.nanmean(y),
        ci[:, 0] - center + np.nanmean(y),
        ci[:, 1] - center + np.nanmean(y),
    )


def get_gam_stat(gam, key):
    return safe_float(gam.statistics_.get(key, np.nan))


def get_gam_p_value(gam, term_idx):
    try:
        return float(gam.statistics_["p_values"][term_idx])
    except Exception:
        return np.nan


def get_term_coef_indices(gam, term_idx):
    try:
        return list(gam.terms.get_coef_indices(term_idx))
    except Exception:
        return []


def get_gam_term_edf(gam, term_idx):
    try:
        edof_per_coef = np.asarray(
            gam.statistics_.get("edof_per_coef", []),
            dtype=float,
        )
        indices = np.asarray(
            get_term_coef_indices(gam, term_idx),
            dtype=int,
        )
        indices = indices[
            (indices >= 0) & (indices < len(edof_per_coef))
        ]

        if indices.size == 0:
            return np.nan

        return float(np.nansum(edof_per_coef[indices]))
    except Exception:
        return np.nan


def effect_range_for_term(gam, term_idx, y):
    try:
        _, curve_y, _, _ = partial_curve(gam, term_idx, y)
        return float(np.nanmax(curve_y) - np.nanmin(curve_y))
    except Exception:
        return np.nan


def prepare_model_data(df, access_col, include_continent_fe):
    required = [
        "Standard_Country",
        "Physical_Inactivity_Pct",
        access_col,
        "Development_PC1",
        "GDP_Group",
        "Continent",
    ]

    data = df.dropna(subset=required).copy()

    x_access = raw_access_vector(data, access_col)
    development = pd.to_numeric(
        data["Development_PC1"], errors="coerce"
    ).to_numpy(dtype=float)
    y = pd.to_numeric(
        data["Physical_Inactivity_Pct"], errors="coerce"
    ).to_numpy(dtype=float)

    base_valid = (
        np.isfinite(x_access)
        & np.isfinite(development)
        & np.isfinite(y)
    )

    data = data.loc[base_valid].copy()
    x_access = x_access[base_valid]
    development = development[base_valid]
    y = y[base_valid]

    X_base = np.column_stack([x_access, development])

    dummies = pd.DataFrame(index=data.index)
    dummy_names = []

    if include_continent_fe:
        dummies = pd.get_dummies(
            data["Continent"].fillna("Unknown"),
            prefix="Continent",
            drop_first=True,
            dtype=float,
        )
        dummy_names = dummies.columns.tolist()

        if dummies.shape[1] == 0:
            raise ValueError("大洲固定效应只有一个类别，无法构建哑变量。")

        X = np.column_stack([
            X_base,
            dummies.to_numpy(dtype=float),
        ])
    else:
        X = X_base

    return (
        data,
        X,
        y,
        x_access,
        development,
        dummy_names,
    )


# =============================================================================
# 7. Plotting utilities
# =============================================================================

def bubble_sizes(values, reference_values=None):
    values = np.asarray(values, dtype=float)

    if reference_values is None:
        reference_values = values

    reference_values = np.asarray(
        reference_values, dtype=float
    )
    reference_values = reference_values[
        np.isfinite(reference_values)
        & (reference_values > 0)
    ]

    if reference_values.size == 0:
        return np.full(values.shape, 75.0)

    transformed_ref = np.log1p(reference_values)
    low, high = np.nanpercentile(transformed_ref, [5, 95])

    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 75.0)

    transformed = np.log1p(
        np.where(np.isfinite(values) & (values > 0), values, np.nan)
    )
    clipped = np.clip(transformed, low, high)

    sizes = 20 + (clipped - low) / (high - low) * 110
    sizes[~np.isfinite(sizes)] = 75.0

    return sizes


def add_gdp_population_legend(
    ax,
    marker_map,
    population_values,
):
    label_map = {
        "High_GDP": "High GDP",
        "Medium_GDP": "Medium GDP",
        "Low_GDP": "Low GDP",
    }

    population_values = np.asarray(
        population_values, dtype=float
    )
    population_values = population_values[
        np.isfinite(population_values)
        & (population_values > 0)
    ]

    if population_values.size == 0:
        population_levels = np.array(
            [1e6, 10e6, 100e6], dtype=float
        )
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

    handles = []

    for group in ["High_GDP", "Medium_GDP", "Low_GDP"]:
        handles.append(
            Line2D(
                [], [],
                linestyle="none",
                marker="",
                label=label_map[group],
            )
        )

        for pop_value, area in zip(
            population_levels, size_levels
        ):
            handles.append(
                Line2D(
                    [0], [0],
                    marker=marker_map[group],
                    linestyle="none",
                    markerfacecolor="lightgray",
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    markersize=marker_size(area),
                    label=f"{pop_value / 1e6:.1f} M",
                )
            )

    legend = ax.legend(
        handles=handles,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.993, 0.985),
        frameon=True,
        title="GDP group / Total population",
        title_fontproperties={
            "weight": "bold",
            "size": 8.8,
        },
        fontsize=7.4,
        borderpad=0.5,
        handletextpad=0.35,
        columnspacing=1.0,
        labelspacing=0.38,
        handlelength=1.0,
        handleheight=1.15,
    )

    texts = legend.get_texts()
    for idx in [0, 4, 8]:
        if idx < len(texts):
            texts[idx].set_fontweight("bold")

    legend.get_frame().set_alpha(0.95)


def draw_development_side_panel(
    ax,
    development,
    y,
    data,
    gam,
):
    """Plot the Development-PC1 partial effect adjusted for accessibility and fixed
    effects; colour observations by continent.
    """
    for continent, color in CONTINENT_COLORS.items():
        mask = (
            data["Continent"].fillna("Unknown").to_numpy()
            == continent
        )

        if mask.any():
            ax.scatter(
                development[mask],
                y[mask],
                c=color,
                s=19,
                alpha=0.68,
                edgecolors="none",
                zorder=2,
            )

    curve_x, curve_y, lower, upper = partial_curve(
        gam,
        term=1,
        y=y,
    )

    ax.plot(
        curve_x,
        curve_y,
        color="black",
        linewidth=2.6,
        zorder=4,
    )
    ax.fill_between(
        curve_x,
        lower,
        upper,
        color="gray",
        alpha=0.28,
        zorder=3,
    )

    ax.set_title(
        "Adjusted Effect:\nDevelopment-PC1",
        fontsize=10.2,
        fontweight="bold",
        pad=7,
    )
    ax.set_xlabel(
        "Development-PC1",
        fontsize=9,
        labelpad=2,
    )
    ax.grid(
        True,
        linestyle=":",
        alpha=0.45,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        axis="both",
        labelsize=8.3,
    )


def extract_continent_effects(gam, dummy_names, y):
    """Extract continent dummy coefficients and approximate 95% confidence intervals. With
    drop_first=True, the omitted continent is the reference.
    """
    if not dummy_names:
        return pd.DataFrame()

    covariance = np.asarray(
        gam.statistics_.get("cov", np.empty((0, 0))),
        dtype=float,
    )
    coefficients = np.asarray(
        gam.coef_,
        dtype=float,
    )

    rows = []

    # The first two terms represent accessibility and Development-PC1.
    # Subsequent terms represent continent dummy variables.
    for offset, dummy_name in enumerate(dummy_names):
        term_idx = 2 + offset
        coef_indices = get_term_coef_indices(gam, term_idx)

        if not coef_indices:
            continue

        coef_idx = int(coef_indices[0])
        if coef_idx >= len(coefficients):
            continue

        estimate = float(coefficients[coef_idx])

        if (
            covariance.ndim == 2
            and coef_idx < covariance.shape[0]
            and coef_idx < covariance.shape[1]
            and np.isfinite(covariance[coef_idx, coef_idx])
            and covariance[coef_idx, coef_idx] >= 0
        ):
            standard_error = float(
                np.sqrt(covariance[coef_idx, coef_idx])
            )
            lower = estimate - 1.96 * standard_error
            upper = estimate + 1.96 * standard_error
        else:
            standard_error = np.nan
            lower = np.nan
            upper = np.nan

        continent = dummy_name.replace(
            "Continent_", "",
            1,
        )

        rows.append({
            "Continent": continent,
            "Estimate": estimate,
            "SE": standard_error,
            "Lower95": lower,
            "Upper95": upper,
        })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows).sort_values(
        "Estimate",
        ascending=True,
    )
    return result


def draw_continent_effect_panel(
    ax,
    gam,
    dummy_names,
):
    """Plot continent fixed-effect coefficients in percentage points of physical
    inactivity. The reference continent selected by drop_first=True is omitted.
    """
    effects = extract_continent_effects(
        gam,
        dummy_names,
        y=None,
    )

    if effects.empty:
        ax.text(
            0.5,
            0.5,
            "No continent\nfixed effects",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.axis("off")
        return

    y_positions = np.arange(len(effects))

    xerr = None
    if (
        effects["Lower95"].notna().all()
        and effects["Upper95"].notna().all()
    ):
        xerr = np.vstack([
            effects["Estimate"] - effects["Lower95"],
            effects["Upper95"] - effects["Estimate"],
        ])

    ax.axvline(
        0,
        color="gray",
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )

    ax.errorbar(
        effects["Estimate"],
        y_positions,
        xerr=xerr,
        fmt="o",
        color="black",
        ecolor="gray",
        elinewidth=1.2,
        capsize=2.5,
        markersize=4.8,
        zorder=3,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        effects["Continent"],
        fontsize=8.0,
    )
    ax.set_xlabel(
        "Adjusted difference\n(percentage points)",
        fontsize=8.7,
        labelpad=2,
    )
    ax.set_title(
        "Continent Fixed Effects",
        fontsize=10.2,
        fontweight="bold",
        pad=7,
    )
    ax.grid(
        True,
        axis="x",
        linestyle=":",
        alpha=0.42,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        axis="x",
        labelsize=8.0,
    )

def plot_mega_panel(
    df,
    access_col,
    output_path,
    include_continent_fe=False,
):
    """Unified publication panel: top x-histogram + adjusted GAM curve + right y-histogram."""
    data, X, y, x_access, development, dummy_names = prepare_model_data(
        df, access_col, include_continent_fe=include_continent_fe
    )
    if len(data) < MIN_SAMPLE_SIZE_OVERALL:
        print(f"样本不足，跳过：{access_col}, Continent_FE={include_continent_fe}, N={len(data)}")
        return None

    gam = fit_gam_matrix_mixed(X, y, n_smooth=2)
    pred = gam.predict(X)
    cv_pred = cv_predictions_gam_mixed(X, y, n_smooth=2)
    metrics = metric_dict(y, pred)
    cv_metrics = metric_dict(y, cv_pred, prefix="CV_")

    norm_dev = mcolors.Normalize(vmin=np.nanmin(development), vmax=np.nanmax(development))
    marker_map = {"High_GDP": "s", "Medium_GDP": "o", "Low_GDP": "^"}
    total_population = pd.to_numeric(data["Total_Population"], errors="coerce").to_numpy(dtype=float)
    reference_population = pd.to_numeric(df["Total_Population"], errors="coerce").to_numpy(dtype=float)
    point_sizes = bubble_sizes(total_population, reference_values=reference_population)

    # Same geometry as development->SEO and, later, obesity / life expectancy.
    fig = plt.figure(figsize=SVG_FIGSIZE, dpi=SVG_DPI, facecolor="white")
    gs = GridSpec(
        2, 2,
        width_ratios=[MAIN_W, RHIST_W],
        height_ratios=[TOP_H, MAIN_H],
        left=0.105, right=0.975, bottom=0.155, top=0.925,
        wspace=0.14, hspace=0.10,
        figure=fig,
    )
    ax_hist_x = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_hist_y = fig.add_subplot(gs[1, 1], sharey=ax_main)

    groups = data["GDP_Group"].to_numpy()
    for group, marker in marker_map.items():
        mask = groups == group
        if mask.any():
            ax_main.scatter(
                x_access[mask], y[mask],
                c=development[mask], cmap="turbo", norm=norm_dev,
                s=point_sizes[mask], marker=marker,
                alpha=0.78, edgecolors="white", linewidth=0.4, zorder=2,
            )

    curve_x, curve_y, lower, upper = partial_curve(gam, term=0, y=y)
    ax_main.plot(curve_x, curve_y, color="black", linewidth=2.6, zorder=4)
    ax_main.fill_between(curve_x, lower, upper, color="gray", alpha=0.25, zorder=3)

    model_label = "Continent FE GAM" if include_continent_fe else "GAM"
    ax_main.text(
        0.03, 0.97,
        f"{model_label} $R^2$={metrics['R2']:.2f}\n"
        f"CV $R^2$={cv_metrics['CV_R2']:.2f}\n"
        f"$N$={len(data)}",
        transform=ax_main.transAxes, fontsize=11.5, fontweight="bold",
        va="top", ha="left",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2.5),
    )

    if access_col == "Composite_Accessibility":
        x_label = "Composite SEO Accessibility"
        hist_x_label = "Composite SEO Accessibility"
    else:
        x_label = f"{ACCESS_NAME_MAP[access_col]}, log(x+1)"
        hist_x_label = "Log(Accessibility + 1)"

    ax_main.set_xlabel(x_label, fontsize=12, fontweight="bold")
    ax_main.set_ylabel("Insufficient Physical Activity (%)", fontsize=12, fontweight="bold")
    ax_main.grid(True, linestyle="--", alpha=0.40)
    ax_main.spines[["top", "right"]].set_visible(False)
    ax_main.tick_params(labelsize=9)
    add_gdp_population_legend(ax_main, marker_map, reference_population)

    # Top histogram: accessibility distribution.
    _, bins_x, patches_x = ax_hist_x.hist(x_access, bins=HIST_BINS, edgecolor="white", linewidth=0.45)
    norm_x = mcolors.Normalize(vmin=bins_x.min(), vmax=bins_x.max())
    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(cm.turbo(norm_x(value)))
        patch.set_alpha(0.95)
    ax_hist_x.set_title(ACCESS_NAME_MAP[access_col], fontsize=10.5, fontweight="bold")
    ax_hist_x.set_xlabel(hist_x_label, fontsize=8.5)
    ax_hist_x.set_ylabel("Country count", fontsize=9)
    ax_hist_x.tick_params(labelsize=8.5)
    ax_hist_x.spines[["top", "right"]].set_visible(False)

    # Right histogram: fixed width / placement for all health outcomes.
    _, bins_y, patches_y = ax_hist_y.hist(
        y, bins=HIST_BINS, orientation="horizontal", edgecolor="white", linewidth=0.45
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
    ax_hist_y.set_title("Insufficient Physical\nActivity (%)", fontsize=9.5, fontweight="bold")
    ax_hist_y.set_xlabel("Country count", fontsize=8.5)
    ax_hist_y.tick_params(axis="x", labelsize=8)
    ax_hist_y.tick_params(axis="y", left=False, labelleft=False)
    ax_hist_y.spines[["top", "right"]].set_visible(False)

    # Development-PC1 is unified as GDP + Urbanization + Vehicle ownership.
    sm = cm.ScalarMappable(norm=norm_dev, cmap="turbo")
    sm.set_array([])
    fig.canvas.draw()
    box = ax_main.get_position()
    cax = fig.add_axes([box.x0, 0.065, box.width, 0.010])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Development-PC1", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5)

    suffix = " + Continent fixed effects" if include_continent_fe else ""
    fig.suptitle(
        f"Insufficient Physical Activity and {ACCESS_NAME_MAP[access_col]}{suffix}",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    save_clean_svg(fig, output_path)
    print(f"Saved: {output_path}")

    return {
        "Section": "Figure",
        "Figure_Name": os.path.basename(output_path),
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Model": model_label,
        "N": len(data),
        "R2": metrics["R2"],
        "CV_R2": cv_metrics["CV_R2"],
        "RMSE_pct_points": metrics["RMSE"],
        "CV_RMSE_pct_points": cv_metrics["CV_RMSE"],
        "MAE_pct_points": metrics["MAE"],
        "CV_MAE_pct_points": cv_metrics["CV_MAE"],
        "AIC": get_gam_stat(gam, "AIC"),
        "GCV": get_gam_stat(gam, "GCV"),
        "EDF_Total": get_gam_stat(gam, "edof"),
        "Accessibility_EDF": get_gam_term_edf(gam, 0),
        "Accessibility_p_value": get_gam_p_value(gam, 0),
        "Development_PC1_EDF": get_gam_term_edf(gam, 1),
        "Development_PC1_p_value": get_gam_p_value(gam, 1),
        "Accessibility_Effect_Range_pct_points": effect_range_for_term(gam, 0, y),
        "Development_PC1_Effect_Range_pct_points": effect_range_for_term(gam, 1, y),
        "Continent_Dummy_Count": len(dummy_names),
        "Continent_Dummies": "; ".join(dummy_names),
        "Right_Development_Panel": "No",
        "Right_Continent_FE_Panel": "No",
    }

# =============================================================================
# 8. Model comparison, fixed effects and residual diagnostics
# =============================================================================

def model_comparison_rows(df, access_col):
    rows = []

    # Use identical samples for baseline and fixed-effects models.
    (
        data_fe,
        X_fe,
        y,
        x_access,
        development,
        dummy_names,
    ) = prepare_model_data(
        df,
        access_col,
        include_continent_fe=True,
    )

    X_base = np.column_stack([
        x_access,
        development,
    ])

    models = [
        (
            "Baseline_GAM",
            X_base,
            2,
        ),
        (
            "Continent_FE_GAM",
            X_fe,
            2,
        ),
    ]

    for model_name, X_model, n_smooth in models:
        try:
            gam = fit_gam_matrix_mixed(
                X_model,
                y,
                n_smooth=n_smooth,
            )
            pred = gam.predict(X_model)
            cv_pred = cv_predictions_gam_mixed(
                X_model,
                y,
                n_smooth=n_smooth,
            )

            metrics = metric_dict(y, pred)
            cv_metrics = metric_dict(
                y,
                cv_pred,
                prefix="CV_",
            )

            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Model": model_name,
                "N": len(y),
                "R2": metrics["R2"],
                "CV_R2": cv_metrics["CV_R2"],
                "RMSE_pct_points": metrics["RMSE"],
                "CV_RMSE_pct_points": cv_metrics["CV_RMSE"],
                "MAE_pct_points": metrics["MAE"],
                "CV_MAE_pct_points": cv_metrics["CV_MAE"],
                "AIC": get_gam_stat(gam, "AIC"),
                "GCV": get_gam_stat(gam, "GCV"),
                "EDF_Total": get_gam_stat(gam, "edof"),
                "Accessibility_Effect_Range_pct_points": (
                    effect_range_for_term(gam, 0, y)
                ),
                "Continent_Dummy_Count": (
                    len(dummy_names)
                    if model_name == "Continent_FE_GAM"
                    else 0
                ),
            })
        except Exception as exc:
            rows.append({
                "Access_Type": ACCESS_SHORT_NAME[access_col],
                "Model": model_name,
                "N": len(y),
                "Error": str(exc),
            })

    return rows


def continent_fe_robustness_row(df, access_col):
    rows = model_comparison_rows(df, access_col)
    temp = pd.DataFrame(rows)

    if (
        temp.empty
        or "Error" in temp.columns
        and temp["Error"].notna().all()
    ):
        return {
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Status": "Failed",
        }

    base = temp[temp["Model"] == "Baseline_GAM"]
    fe = temp[temp["Model"] == "Continent_FE_GAM"]

    if base.empty or fe.empty:
        return {
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Status": "Incomplete",
        }

    base = base.iloc[0]
    fe = fe.iloc[0]

    return {
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "N": int(fe["N"]),
        "Baseline_R2": base["R2"],
        "Baseline_CV_R2": base["CV_R2"],
        "Continent_FE_R2": fe["R2"],
        "Continent_FE_CV_R2": fe["CV_R2"],
        "Delta_R2_FE_minus_Baseline": (
            fe["R2"] - base["R2"]
        ),
        "Delta_CV_R2_FE_minus_Baseline": (
            fe["CV_R2"] - base["CV_R2"]
        ),
        "Baseline_RMSE_pct_points": base["RMSE_pct_points"],
        "Continent_FE_RMSE_pct_points": fe["RMSE_pct_points"],
        "Baseline_CV_RMSE_pct_points": base["CV_RMSE_pct_points"],
        "Continent_FE_CV_RMSE_pct_points": fe["CV_RMSE_pct_points"],
        "Baseline_AIC": base["AIC"],
        "Continent_FE_AIC": fe["AIC"],
        "Baseline_Access_Effect_Range_pct_points": (
            base["Accessibility_Effect_Range_pct_points"]
        ),
        "Continent_FE_Access_Effect_Range_pct_points": (
            fe["Accessibility_Effect_Range_pct_points"]
        ),
        "Continent_Dummy_Count": int(
            fe["Continent_Dummy_Count"]
        ),
        "Status": "OK",
    }


def smooth_term_diagnostic_rows(df, access_col, include_continent_fe):
    (
        data,
        X,
        y,
        _,
        _,
        dummy_names,
    ) = prepare_model_data(
        df,
        access_col,
        include_continent_fe=include_continent_fe,
    )

    if len(y) < MIN_SAMPLE_SIZE_OVERALL:
        return []

    gam = fit_gam_matrix_mixed(
        X,
        y,
        n_smooth=2,
    )

    model_name = (
        "Continent_FE_GAM"
        if include_continent_fe
        else "Baseline_GAM"
    )

    term_names = [
        ACCESS_NAME_MAP[access_col],
        "Development-PC1",
    ]

    rows = []

    for term_idx, term_name in enumerate(term_names):
        rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Model": model_name,
            "N": len(y),
            "Term": term_name,
            "EDF": get_gam_term_edf(gam, term_idx),
            "p_value": get_gam_p_value(gam, term_idx),
            "Effect_Range_pct_points": (
                effect_range_for_term(gam, term_idx, y)
            ),
            "GAM_AIC": get_gam_stat(gam, "AIC"),
            "GAM_GCV": get_gam_stat(gam, "GCV"),
            "EDF_Total": get_gam_stat(gam, "edof"),
            "Continent_Dummy_Count": len(dummy_names),
        })

    return rows


def residual_diagnostics(df, access_col):
    (
        data,
        X,
        y,
        x_access,
        development,
        dummy_names,
    ) = prepare_model_data(
        df,
        access_col,
        include_continent_fe=True,
    )

    gam = fit_gam_matrix_mixed(
        X,
        y,
        n_smooth=2,
    )
    pred = gam.predict(X)
    residual = y - pred

    mean_res = float(np.nanmean(residual))
    sd_res = float(np.nanstd(residual, ddof=1))

    if sd_res > 0:
        std_res = (residual - mean_res) / sd_res
    else:
        std_res = np.full_like(residual, np.nan)

    top_n = min(12, len(data))
    order = np.argsort(residual)

    top_negative = (
        data.iloc[order[:top_n]]["Standard_Country"]
        .tolist()
    )
    top_positive = (
        data.iloc[order[-top_n:][::-1]]["Standard_Country"]
        .tolist()
    )

    summary = {
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Model": "Continent_FE_GAM",
        "N": len(y),
        "Mean_Residual_pct_points": mean_res,
        "Residual_SD_pct_points": sd_res,
        "Residual_RMSE_pct_points": float(
            np.sqrt(np.nanmean(residual ** 2))
        ),
        "Residual_MAE_pct_points": float(
            np.nanmean(np.abs(residual))
        ),
        "Residual_Skewness": float(
            pd.Series(residual).skew()
        ),
        "Residual_Kurtosis": float(
            pd.Series(residual).kurt()
        ),
        "Corr_Residual_Accessibility": float(
            pd.Series(residual).corr(
                pd.Series(x_access)
            )
        ),
        "Corr_Residual_Development_PC1": float(
            pd.Series(residual).corr(
                pd.Series(development)
            )
        ),
        "Top_Positive_Residual_Countries": "; ".join(
            top_positive
        ),
        "Top_Negative_Residual_Countries": "; ".join(
            top_negative
        ),
    }

    country_rows = []

    for i, (_, row) in enumerate(
        data.reset_index(drop=True).iterrows()
    ):
        country_rows.append({
            "Access_Type": ACCESS_SHORT_NAME[access_col],
            "Country": row["Standard_Country"],
            "Continent": row["Continent"],
            "GDP_Group": row["GDP_Group"],
            "Observed_Physical_Inactivity_Pct": float(y[i]),
            "Predicted_Physical_Inactivity_Pct": float(pred[i]),
            "Residual_pct_points": float(residual[i]),
            "Abs_Residual_pct_points": float(abs(residual[i])),
            "Standardized_Residual": (
                float(std_res[i])
                if np.isfinite(std_res[i])
                else np.nan
            ),
            "Accessibility_X": float(x_access[i]),
            "Development_PC1": float(development[i]),
        })

    return summary, country_rows


# =============================================================================
# 9. Correlation heatmaps
# =============================================================================

def save_correlation_heatmap(
    df,
    method,
    output_path,
):
    columns = [
        "Physical_Inactivity_Pct",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
        "Development_PC1",
        "Log_GDP",
        "Urbanization_Rate",
        "Log_Vehicle_Ownership",
    ]

    labels = [
        "Physical inactivity",
        "Composite access",
        "High access",
        "Medium access",
        "Low access",
        "Development-PC1",
        "Log GDP",
        "Urbanization",
        "Log vehicle",
    ]

    temp = df[columns].copy()

    for col in [
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]:
        temp[col] = np.log1p(
            pd.to_numeric(temp[col], errors="coerce")
        )

    corr = temp.corr(method=method)

    fig, ax = plt.subplots(
        figsize=(11.5, 9.5),
        dpi=300,
    )

    image = ax.imshow(
        corr.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="equal",
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=9,
    )
    ax.set_yticklabels(
        labels,
        fontsize=9,
    )

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                text_color = (
                    "white"
                    if abs(value) >= 0.55
                    else "black"
                )
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color=text_color,
                )

    cbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    cbar.set_label(
        f"{method.capitalize()} correlation",
        fontsize=10,
        fontweight="bold",
    )

    ax.set_title(
        f"{method.capitalize()} Correlation Matrix",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {output_path}")


# =============================================================================
# 10. Table figures
# =============================================================================

def save_basic_table_png(
    df,
    columns,
    title,
    output_path,
    format_map=None,
    fontsize=8.4,
    width=18,
):
    if df.empty:
        print(f"空表，跳过：{output_path}")
        return

    show_df = df[columns].copy()

    if format_map:
        for col, formatter in format_map.items():
            if col in show_df.columns:
                show_df[col] = show_df[col].map(
                    lambda value: (
                        formatter(value)
                        if pd.notna(value)
                        else ""
                    )
                )

    fig_height = max(
        4.6,
        0.44 * (len(show_df) + 3),
    )

    fig, ax = plt.subplots(
        figsize=(width, fig_height),
        dpi=300,
    )
    ax.axis("off")

    table = ax.table(
        cellText=show_df.values,
        colLabels=show_df.columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.28)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#d9edf7")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f7")

    ax.set_title(
        title,
        fontsize=14.5,
        fontweight="bold",
        pad=12,
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {output_path}")


# =============================================================================
# 11. Main workflow
# =============================================================================

def main():
    print("=" * 100)
    print(
        "Physical inactivity GAM: Accessibility + "
        "Development-PC1 + Continent fixed effects"
    )
    print("=" * 100)

    (
        df,
        matching_rows,
        pca_rows,
        pca,
        scaler,
        loadings,
        pca_variables,
    ) = load_and_prepare()

    access_cols = [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    figure_rows = []
    comparison_rows = []
    fe_rows = []
    smooth_rows = []
    residual_summary_rows = []
    country_residual_rows = []

    for index, access_col in enumerate(access_cols):
        short = ACCESS_SHORT_NAME[access_col]

        # Baseline model figure.
        baseline_path = os.path.join(
            FIG_DIR,
            f"Figure_{index:02d}_{short}_Baseline.svg",
        )
        row = plot_mega_panel(
            df,
            access_col,
            baseline_path,
            include_continent_fe=False,
        )
        if row is not None:
            figure_rows.append(row)

        # Continent fixed-effects figure.
        fe_path = os.path.join(
            FIG_DIR,
            f"Figure_{index:02d}_{short}_Continent_FE.svg",
        )
        row = plot_mega_panel(
            df,
            access_col,
            fe_path,
            include_continent_fe=True,
        )
        if row is not None:
            figure_rows.append(row)

        # Tables.
        comparison_rows.extend(
            model_comparison_rows(df, access_col)
        )
        fe_rows.append(
            continent_fe_robustness_row(df, access_col)
        )

        smooth_rows.extend(
            smooth_term_diagnostic_rows(
                df,
                access_col,
                include_continent_fe=False,
            )
        )
        smooth_rows.extend(
            smooth_term_diagnostic_rows(
                df,
                access_col,
                include_continent_fe=True,
            )
        )

        residual_summary, country_rows = residual_diagnostics(
            df,
            access_col,
        )
        residual_summary_rows.append(residual_summary)
        country_residual_rows.extend(country_rows)

    # -------------------------------------------------------------------------
    # Save CSV files.
    # -------------------------------------------------------------------------
    matching_df = pd.DataFrame(matching_rows)
    pca_df = pd.DataFrame(pca_rows)
    figure_df = pd.DataFrame(figure_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    fe_df = pd.DataFrame(fe_rows)
    smooth_df = pd.DataFrame(smooth_rows)
    residual_df = pd.DataFrame(residual_summary_rows)
    country_residual_df = pd.DataFrame(country_residual_rows)

    matching_df.to_csv(
        os.path.join(TABLE_DIR, "Matching_Summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    pca_df.to_csv(
        os.path.join(TABLE_DIR, "Development_PC1_Loadings.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    figure_df.to_csv(
        os.path.join(TABLE_DIR, "Figure_Summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    comparison_df.to_csv(
        os.path.join(TABLE_DIR, "Model_Comparison_Table.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    fe_df.to_csv(
        os.path.join(TABLE_DIR, "Continent_FE_Robustness_Table.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    smooth_df.to_csv(
        os.path.join(TABLE_DIR, "Smooth_Term_Diagnostics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    residual_df.to_csv(
        os.path.join(TABLE_DIR, "Residual_Diagnostics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    country_residual_df.to_csv(
        os.path.join(TABLE_DIR, "Country_Residuals.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    df.to_csv(
        os.path.join(TABLE_DIR, "Model_Data.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Table PNG files.
    # -------------------------------------------------------------------------
    save_basic_table_png(
        figure_df,
        [
            "Figure_Name",
            "Access_Type",
            "Model",
            "N",
            "R2",
            "CV_R2",
            "RMSE_pct_points",
            "CV_RMSE_pct_points",
            "Accessibility_p_value",
            "Accessibility_Effect_Range_pct_points",
        ],
        "Physical inactivity: figure summary",
        os.path.join(TABLE_DIR, "Figure_Summary.png"),
        format_map={
            "R2": lambda v: f"{v:.3f}",
            "CV_R2": lambda v: f"{v:.3f}",
            "RMSE_pct_points": lambda v: f"{v:.3f}",
            "CV_RMSE_pct_points": lambda v: f"{v:.3f}",
            "Accessibility_p_value": lambda v: (
                "<0.001" if v < 0.001 else f"{v:.3f}"
            ),
            "Accessibility_Effect_Range_pct_points": (
                lambda v: f"{v:.3f}"
            ),
        },
        fontsize=7.6,
        width=21,
    )

    save_basic_table_png(
        comparison_df,
        [
            "Access_Type",
            "Model",
            "N",
            "R2",
            "CV_R2",
            "RMSE_pct_points",
            "CV_RMSE_pct_points",
            "AIC",
            "GCV",
            "EDF_Total",
        ],
        "Baseline and continent fixed-effects model comparison",
        os.path.join(TABLE_DIR, "Model_Comparison_Table.png"),
        format_map={
            "R2": lambda v: f"{v:.3f}",
            "CV_R2": lambda v: f"{v:.3f}",
            "RMSE_pct_points": lambda v: f"{v:.3f}",
            "CV_RMSE_pct_points": lambda v: f"{v:.3f}",
            "AIC": lambda v: f"{v:.2f}",
            "GCV": lambda v: f"{v:.3f}",
            "EDF_Total": lambda v: f"{v:.2f}",
        },
        fontsize=8.0,
        width=18,
    )

    save_basic_table_png(
        fe_df,
        [
            "Access_Type",
            "N",
            "Baseline_R2",
            "Baseline_CV_R2",
            "Continent_FE_R2",
            "Continent_FE_CV_R2",
            "Delta_CV_R2_FE_minus_Baseline",
            "Baseline_CV_RMSE_pct_points",
            "Continent_FE_CV_RMSE_pct_points",
        ],
        "Continent fixed-effects robustness",
        os.path.join(TABLE_DIR, "Continent_FE_Robustness_Table.png"),
        format_map={
            "Baseline_R2": lambda v: f"{v:.3f}",
            "Baseline_CV_R2": lambda v: f"{v:.3f}",
            "Continent_FE_R2": lambda v: f"{v:.3f}",
            "Continent_FE_CV_R2": lambda v: f"{v:.3f}",
            "Delta_CV_R2_FE_minus_Baseline": lambda v: f"{v:+.3f}",
            "Baseline_CV_RMSE_pct_points": lambda v: f"{v:.3f}",
            "Continent_FE_CV_RMSE_pct_points": lambda v: f"{v:.3f}",
        },
        fontsize=8.0,
        width=19,
    )

    save_basic_table_png(
        pca_df,
        [
            "Section",
            "Item",
            "Value",
            "N",
            "Inputs",
        ],
        "Development-PC1 loadings",
        os.path.join(TABLE_DIR, "Development_PC1_Loadings.png"),
        format_map={
            "Value": lambda v: f"{v:.4f}",
        },
        fontsize=8.5,
        width=16,
    )

    # -------------------------------------------------------------------------
    # Heatmaps.
    # -------------------------------------------------------------------------
    save_correlation_heatmap(
        df,
        method="pearson",
        output_path=os.path.join(
            HEATMAP_DIR,
            "Pearson_correlation.png",
        ),
    )

    save_correlation_heatmap(
        df,
        method="spearman",
        output_path=os.path.join(
            HEATMAP_DIR,
            "Spearman_correlation.png",
        ),
    )

    print("\n" + "=" * 100)
    print("全部完成")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"图形目录：{FIG_DIR}")
    print(f"表格目录：{TABLE_DIR}")
    print(f"热图目录：{HEATMAP_DIR}")
    print(f"生成图形数：{len(figure_df)}")
    print("=" * 100)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行错误：{exc}")
        import traceback
        traceback.print_exc()
