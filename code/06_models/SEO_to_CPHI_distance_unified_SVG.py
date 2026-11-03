#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEO -> CPHI (Distance-to-Ideal) correlation / GAM analysis
==========================================================

主结局：
    Distance-to-Ideal Composite Population Health Index (CPHI)

CPHI 定义：
    D = sqrt[(1-H_LE)^2 + (1-H_Inactivity)^2 + (1-H_Obesity)^2]
    CPHI = 1 - D/sqrt(3)

当前代码直接读取已经构建好的 CHI_distance / CHI_distance_100。
推荐使用 CHI_distance_100 仅用于展示（0-100），不会改变关联方向或 R²。

主模型：
    CPHI = s(Accessibility) + s(Development-PC1)

统一 Development-PC1：
    PCA[log(GDP per capita), Urbanization rate, log(Vehicle ownership + 1)]

图形规则：
    - 与前面四份代码完全一致的 SVG_FIGSIZE / GridSpec 参数
    - 上方：SEO 可达性分布直方图
    - 中间：散点 + GAM 调整效应曲线
    - 右侧：CPHI 分布直方图
    - GDP 组形状：High=square, Medium=circle, Low=triangle
    - 点大小：Total population
    - 点颜色：Development-PC1
    - SVG 文字保留为 text，并尽量去掉不必要的 group
"""

# =============================================================================
# 0. imports
# =============================================================================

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

from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold

from pygam import LinearGAM, s

warnings.filterwarnings("ignore")


# =============================================================================
# 1. 用户配置区：路径 + 关键参数
# =============================================================================

# ---------- 输入文件 ----------
# 这里就是你刚刚上传的 Distance-to-Ideal CPHI 国家表
PATH_CPHI = r"D:\科研小组\数据\数据来源\Composite_Health_Index\01_composite_health_indices_by_country.csv"
PATH_ACCESS = (
    r"D:\科研小组\数据\数据来源\global_national_accessibility_combined(no grass).csv"
)
PATH_CSEOA = r"D:\科研小组\数据\数据来源\national_accessibility_with_CSEOA.xlsx"

PATH_GDP = r"D:\科研小组\数据\数据来源\GDP 数据(OSM).csv"
PATH_URBAN = r"D:\科研小组\数据\数据来源\2022年城市化率.csv"
PATH_VEHICLE = r"D:\科研小组\数据\数据来源\2022年人均机动车拥有量.csv"

# ---------- 输出目录 ----------
OUTPUT_DIR = r"D:\科研小组\代码\画图\统一画图\CPHI_distance_GAM"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

# ---------- CPHI ----------
# 推荐 0-100 版，便于图中展示；若改为 CHI_distance，则纵轴为 0-1。
CPHI_COLUMN = "CHI_distance_100"
CPHI_LABEL = "Composite Population Health Index (CPHI)"
CPHI_SHORT_LABEL = "CPHI"

# ---------- 年份 / GDP 分组 ----------
TARGET_SOCIO_YEAR = 2022
GDP_THRESHOLDS = [4466, 13845]

# ---------- GAM / CV ----------
MIN_SAMPLE_SIZE_OVERALL = 30
MIN_SAMPLE_SIZE_SUBGROUP = 18
CV_FOLDS = 5
CV_RANDOM_STATE = 42
N_SPLINES = 8
LAM = 0.6

# ---------- Composite SEO 权重 ----------
ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}

# ---------- Development-PC1 ----------
DEVELOPMENT_PC1_VARIABLES = [
    "Log_GDP",
    "Urbanization_Rate",
    "Log_Vehicle_Ownership",
]

# ---------- 图中点大小 ----------
# 与前面四份代码一致：最终 scatter() 使用 s=point_sizes。
MIN_POINT_SIZE = 20
POINT_SIZE_RANGE = 110
LEGEND_MARKER_SCALE = 0.62

# ---------- SVG / 版式 ----------
# 必须与前面 c/d/e/f 四份代码保持一致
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

for directory in [OUTPUT_DIR, FIG_DIR, TABLE_DIR]:
    os.makedirs(directory, exist_ok=True)


# =============================================================================
# 2. 名称映射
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

GDP_MARKERS = {
    "High_GDP": "s",
    "Medium_GDP": "o",
    "Low_GDP": "^",
}

GDP_LABELS = {
    "High_GDP": "High GDP",
    "Medium_GDP": "Medium GDP",
    "Low_GDP": "Low GDP",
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
# 3. 通用工具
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
        if any(k in text for k in keywords) and not any(k in text for k in exclude):
            return col
    return None


def flatten_svg_groups(svg_path):
    """与前面四份代码一致：尽量取消不必要的 SVG group。"""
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
    fig.savefig(
        path,
        format="svg",
        dpi=SVG_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)
    flatten_svg_groups(path)


# =============================================================================
# 4. 数据读取
# =============================================================================

def load_cphi():
    """读取 Distance-to-Ideal CPHI。"""
    df = robust_read_csv(PATH_CPHI)

    if "Country" not in df.columns:
        raise ValueError("CPHI 文件必须包含 Country 列。")

    if CPHI_COLUMN not in df.columns:
        raise ValueError(
            f"CPHI 文件缺少 {CPHI_COLUMN}。\n"
            f"当前可用列：{', '.join(map(str, df.columns))}"
        )

    keep = ["Country", CPHI_COLUMN]
    optional = [
        "ISO3",
        "CHI_distance",
        "CHI_distance_100",
        "Life_expectancy",
        "Inactivity",
        "Obesity",
        "H_LE",
        "H_Inactivity",
        "H_Obesity",
    ]
    keep += [c for c in optional if c in df.columns and c not in keep]

    out = df[keep].copy()
    out = out.rename(columns={
        "Country": "Standard_Country",
        CPHI_COLUMN: "CPHI_Distance",
    })

    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["CPHI_Distance"] = pd.to_numeric(out["CPHI_Distance"], errors="coerce")

    out = (
        out.dropna(subset=["Standard_Country", "CPHI_Distance"])
        .drop_duplicates("Standard_Country")
        .reset_index(drop=True)
    )

    print(f"CPHI loaded: N={len(out)}")
    print(
        f"CPHI range: {out['CPHI_Distance'].min():.3f} – "
        f"{out['CPHI_Distance'].max():.3f}"
    )

    return out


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
            "无法识别可达性文件中的 country / facility_type / national_weighted_access。"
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
    df["Facility_Type"] = (
        df["Facility_Type"].astype(str).str.strip().replace(FACILITY_MAPPING)
    )
    df["Access_Value"] = pd.to_numeric(df["Access_Value"], errors="coerce")
    df["Total_Population"] = pd.to_numeric(df["Total_Population"], errors="coerce")

    df = df[
        df["Access_Value"].ge(0)
        & df["Standard_Country"].notna()
    ].copy()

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

    required_access = list(ACCESS_WEIGHTS)
    for col in required_access:
        if col not in wide.columns:
            raise ValueError(f"可达性文件缺少：{col}")

        wide[col] = pd.to_numeric(wide[col], errors="coerce")
        wide[f"log_{col}"] = np.log1p(wide[col])

    # CSEOA 直接取自国家人口加权结果，不再由三种强度重算。
    wide["Composite_Accessibility"] = load_cseoa_from_table(wide["Standard_Country"])

    keep = [
        "Standard_Country",
        "Continent",
        "Total_Population",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    return wide[keep]


def load_world_bank(path, value_name, target_year=TARGET_SOCIO_YEAR):
    """读取 World Bank 风格或普通 country-year CSV。"""
    df = robust_read_csv(path)

    country_col = find_column(df, ["country name", "country", "economy", "location"])
    if country_col is None:
        country_col = df.columns[0]

    # 优先直接找目标年份列
    year_candidates = [
        c for c in df.columns
        if str(target_year) in str(c)
    ]

    if year_candidates:
        value_col = year_candidates[0]
        out = df[[country_col, value_col]].copy()
        out.columns = ["Standard_Country", value_name]
    else:
        year_col = find_column(df, ["year", "period", "time"])
        value_col = find_column(
            df,
            ["value", "gdp", "urban", "vehicle", "motor", "indicator"],
            exclude=("country", "year", "period"),
        )

        if year_col is None or value_col is None:
            raise ValueError(f"无法从 {path} 自动识别年份和值列。")

        tmp = df[
            pd.to_numeric(df[year_col], errors="coerce") == target_year
        ].copy()

        out = tmp[[country_col, value_col]].copy()
        out.columns = ["Standard_Country", value_name]

    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out[value_name] = parse_numeric(out[value_name])

    out = out[
        out["Standard_Country"].notna()
        & ~out["Standard_Country"].apply(is_region)
    ]

    return (
        out.dropna(subset=[value_name])
        .groupby("Standard_Country", as_index=False)[value_name]
        .mean()
    )


def load_gdp():
    """读取 World Bank GDP per capita CSV。该文件前 4 行为元数据。"""
    df = robust_read_csv(PATH_GDP, skiprows=4)
    df.columns = [str(c).strip() for c in df.columns]

    if "Country Name" not in df.columns:
        raise ValueError(
            "GDP 数据中没有找到 Country Name 字段。\n"
            f"当前列名：{list(df.columns)}"
        )

    year_col = None
    for col in df.columns:
        if str(col).strip() in {str(TARGET_SOCIO_YEAR), f"{TARGET_SOCIO_YEAR}.0"}:
            year_col = col
            break

    if year_col is None:
        raise ValueError(
            f"GDP 数据中没有找到 {TARGET_SOCIO_YEAR} 年份列。\n"
            f"当前列名：{list(df.columns)}"
        )

    out = df[["Country Name", year_col]].copy()
    out.columns = ["Standard_Country", "GDP_per_capita_USD"]
    out["Standard_Country"] = out["Standard_Country"].apply(standard_country)
    out["GDP_per_capita_USD"] = pd.to_numeric(
        out["GDP_per_capita_USD"], errors="coerce"
    )

    out = out[
        out["Standard_Country"].notna()
        & ~out["Standard_Country"].apply(is_region)
    ]

    return (
        out.dropna(subset=["GDP_per_capita_USD"])
        .groupby("Standard_Country", as_index=False)["GDP_per_capita_USD"]
        .mean()
    )


def load_urbanization():
    return load_world_bank(PATH_URBAN, "Urbanization_Rate")


def load_vehicle():
    """
    读取车辆拥有量，并对每个国家分别选择不晚于 TARGET_SOCIO_YEAR 的最近年份。

    这是为了避免“文件里只要存在 2022 年，就只保留所有 2022 年记录”的问题；
    后者会使只有少数国家有 2022 年值时，Development-PC1 完整样本骤降。
    """
    path = PATH_VEHICLE

    # -------------------------------------------------------------------------
    # A. 先尝试 World Bank 宽表：Country + 多个年份列
    # -------------------------------------------------------------------------
    for skiprows in [4, 3, 0]:
        try:
            candidate = robust_read_csv(path, skiprows=skiprows)
        except Exception:
            continue

        rename_map = {}
        for col in candidate.columns:
            value = str(col).strip()
            rename_map[col] = value[:-2] if re.fullmatch(r"\d{4}\.0", value) else value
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

        if country_col is None or not year_cols:
            continue

        year_cols = sorted(year_cols, key=int, reverse=True)
        work = candidate[[country_col] + year_cols].copy()
        work["Standard_Country"] = work[country_col].apply(standard_country)

        values, years_used = [], []
        for _, row in work.iterrows():
            selected_value = np.nan
            selected_year = np.nan

            for year_col in year_cols:
                value = pd.to_numeric(pd.Series([row[year_col]]), errors="coerce").iloc[0]
                if pd.notna(value):
                    selected_value = value
                    selected_year = int(year_col)
                    break

            values.append(selected_value)
            years_used.append(selected_year)

        out = pd.DataFrame({
            "Standard_Country": work["Standard_Country"],
            "Motor_Vehicles_Per_1000": values,
            "Vehicle_Data_Year": years_used,
        })

        out = out[
            (~out["Standard_Country"].apply(is_region))
            & out["Motor_Vehicles_Per_1000"].ge(0)
        ].dropna(subset=["Motor_Vehicles_Per_1000"])

        if not out.empty:
            result = (
                out.groupby("Standard_Country", as_index=False)
                .agg(
                    Motor_Vehicles_Per_1000=("Motor_Vehicles_Per_1000", "mean"),
                    Vehicle_Data_Year=("Vehicle_Data_Year", "max"),
                )
            )

            print(
                f"车辆拥有量按宽表读取：N={len(result)}, "
                f"年份范围={int(result['Vehicle_Data_Year'].min())}–"
                f"{int(result['Vehicle_Data_Year'].max())}"
            )
            return result

    # -------------------------------------------------------------------------
    # B. 普通长表 / 已整理国家表
    # -------------------------------------------------------------------------
    df = robust_read_csv(path)

    country_col = find_column(
        df, ["country", "nation", "area", "location", "entity", "geo_name", "国家"]
    ) or df.columns[0]

    year_col = find_column(
        df, ["year", "period", "time", "dim_time", "年份"]
    )

    value_col = find_column(
        df,
        [
            "vehicle ownership", "vehicles", "vehicle", "motor vehicles",
            "passenger cars", "cars per", "car ownership", "factvaluenumeric",
            "index_n", "value", "机动车", "车辆", "汽车", "千人"
        ],
        exclude=["country", "code", "year", "period", "low", "high", "prefix", "comment"],
    )

    if value_col is None:
        numeric_candidates = []
        for col in df.columns:
            if col in [country_col, year_col]:
                continue
            converted = parse_numeric(df[col])
            if converted.notna().sum() >= max(20, int(0.25 * len(df))):
                numeric_candidates.append((converted.notna().sum(), col))

        if not numeric_candidates:
            raise ValueError(
                f"车辆拥有量文件无法识别数值列：{path}\n"
                f"列名：{list(df.columns)}"
            )
        value_col = max(numeric_candidates)[1]

    work = df.copy()
    work["Standard_Country"] = work[country_col].apply(standard_country)
    work["Motor_Vehicles_Per_1000"] = parse_numeric(work[value_col])

    work = work[
        (~work["Standard_Country"].apply(is_region))
        & work["Motor_Vehicles_Per_1000"].ge(0)
    ].copy()

    if year_col is not None:
        work["Vehicle_Data_Year"] = pd.to_numeric(work[year_col], errors="coerce")
        work = work[work["Vehicle_Data_Year"] <= TARGET_SOCIO_YEAR].copy()

        # 每个国家各自取最近年份
        work = work.sort_values(
            ["Standard_Country", "Vehicle_Data_Year"],
            ascending=[True, False],
        )
        latest = work.groupby("Standard_Country")["Vehicle_Data_Year"].transform("max")
        work = work[work["Vehicle_Data_Year"] == latest].copy()

        result = (
            work.groupby("Standard_Country", as_index=False)
            .agg(
                Motor_Vehicles_Per_1000=("Motor_Vehicles_Per_1000", "mean"),
                Vehicle_Data_Year=("Vehicle_Data_Year", "max"),
            )
        )
    else:
        result = (
            work.groupby("Standard_Country", as_index=False)
            .agg(Motor_Vehicles_Per_1000=("Motor_Vehicles_Per_1000", "mean"))
        )
        result["Vehicle_Data_Year"] = np.nan

    if result.empty:
        raise ValueError("车辆拥有量处理后没有有效国家数据。")

    if result["Vehicle_Data_Year"].notna().any():
        year_text = (
            f"{int(result['Vehicle_Data_Year'].min())}–"
            f"{int(result['Vehicle_Data_Year'].max())}"
        )
    else:
        year_text = "文件无年份列"

    print(
        f"车辆拥有量：value_col={value_col}, N={len(result)}, "
        f"年份范围={year_text}"
    )
    return result


# =============================================================================
# 5. 合并 + Development-PC1
# =============================================================================

def create_development_pc1(df):
    out = df.copy()

    out["Log_GDP"] = np.where(
        out["GDP_per_capita_USD"] > 0,
        np.log(out["GDP_per_capita_USD"]),
        np.nan,
    )

    out["Log_Vehicle_Ownership"] = np.where(
        out["Motor_Vehicles_Per_1000"] >= 0,
        np.log1p(out["Motor_Vehicles_Per_1000"]),
        np.nan,
    )

    variables = DEVELOPMENT_PC1_VARIABLES
    complete = out[variables].notna().all(axis=1)

    if complete.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(
            f"Development-PC1 完整样本不足：N={complete.sum()}。"
        )

    scaler = StandardScaler()
    z = scaler.fit_transform(out.loc[complete, variables])

    pca = PCA(n_components=len(variables))
    score = pca.fit_transform(z)[:, 0]
    loadings = pca.components_[0].copy()

    # 统一方向：GDP loading 为正 -> PC1 越高代表更高发展水平
    gdp_idx = variables.index("Log_GDP")
    if loadings[gdp_idx] < 0:
        score *= -1
        loadings *= -1

    out["Development_PC1"] = np.nan
    out.loc[complete, "Development_PC1"] = score

    rows = [{
        "Variable": "PC1 explained variance",
        "Loading": pca.explained_variance_ratio_[0],
    }]

    for var, loading in zip(variables, loadings):
        rows.append({
            "Variable": var,
            "Loading": loading,
        })

    print("\nDevelopment-PC1")
    print(f"  N = {complete.sum()}")
    print(f"  Explained variance = {pca.explained_variance_ratio_[0]:.2%}")
    for var, loading in zip(variables, loadings):
        print(f"  {var}: {loading:.4f}")

    return out, pd.DataFrame(rows)


def load_and_prepare():
    cphi = load_cphi()
    access = load_accessibility()
    gdp = load_gdp()
    urban = load_urbanization()
    vehicle = load_vehicle()

    access_set = set(access["Standard_Country"])

    matching_rows = []
    for name, data in [
        ("CPHI", cphi),
        ("GDP", gdp),
        ("Urbanization", urban),
        ("Vehicle ownership", vehicle),
    ]:
        data_set = set(data["Standard_Country"])
        matched = access_set & data_set

        matching_rows.append({
            "Dataset": name,
            "Matched_N": len(matched),
            "Access_N": len(access_set),
            "Match_Rate": len(matched) / len(access_set) if access_set else np.nan,
            "Missing_Countries": "; ".join(sorted(access_set - data_set)),
        })

    merged = (
        access
        .merge(cphi, on="Standard_Country", how="left")
        .merge(gdp, on="Standard_Country", how="left")
        .merge(urban, on="Standard_Country", how="left")
        .merge(vehicle, on="Standard_Country", how="left")
    )

    low, high = GDP_THRESHOLDS
    merged["GDP_Group"] = np.select(
        [
            merged["GDP_per_capita_USD"] >= high,
            (
                merged["GDP_per_capita_USD"] >= low
            ) & (
                merged["GDP_per_capita_USD"] < high
            ),
            merged["GDP_per_capita_USD"] < low,
        ],
        [
            "High_GDP",
            "Medium_GDP",
            "Low_GDP",
        ],
        default=None,
    )

    print("\nDevelopment-PC1 数据覆盖：")
    for col in ["GDP_per_capita_USD", "Urbanization_Rate", "Motor_Vehicles_Per_1000"]:
        print(f"  {col}: N={merged[col].notna().sum()}")
    complete_n = merged[["GDP_per_capita_USD", "Urbanization_Rate", "Motor_Vehicles_Per_1000"]].notna().all(axis=1).sum()
    print(f"  三项共同完整样本: N={complete_n}")

    merged, pc1_df = create_development_pc1(merged)

    pd.DataFrame(matching_rows).to_csv(
        os.path.join(TABLE_DIR, "Matching_Summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    pc1_df.to_csv(
        os.path.join(TABLE_DIR, "Development_PC1_Loadings.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    return merged


# =============================================================================
# 6. GAM
# =============================================================================

def raw_access_vector(df, access_col):
    x = pd.to_numeric(df[access_col], errors="coerce").to_numpy(dtype=float)

    if access_col == "Composite_Accessibility":
        return x

    return np.where(x >= 0, np.log1p(x), np.nan)


def fit_gam(X, y):
    return LinearGAM(
        s(0, n_splines=N_SPLINES)
        + s(1, n_splines=N_SPLINES),
        lam=LAM,
    ).fit(X, y)


def cv_predictions(X, y):
    n_splits = min(CV_FOLDS, len(y))

    if n_splits < 3:
        return np.full(len(y), np.nan)

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )

    pred = np.full(len(y), np.nan)

    for train, test in kfold.split(X):
        gam = fit_gam(X[train], y[train])
        pred[test] = gam.predict(X[test])

    return pred


def model_metrics(y, pred, cv_pred, gam):
    valid_cv = np.isfinite(y) & np.isfinite(cv_pred)

    return {
        "R2": r2_score(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "CV_R2": (
            r2_score(y[valid_cv], cv_pred[valid_cv])
            if valid_cv.sum() >= 3 else np.nan
        ),
        "CV_RMSE": (
            np.sqrt(mean_squared_error(y[valid_cv], cv_pred[valid_cv]))
            if valid_cv.sum() >= 3 else np.nan
        ),
        "AIC": gam.statistics_.get("AIC", np.nan),
        "GCV": gam.statistics_.get("GCV", np.nan),
        "EDF": gam.statistics_.get("edof", np.nan),
    }


def partial_curve(gam, term, y):
    grid = gam.generate_X_grid(term=term, n=200)

    effect, confidence = gam.partial_dependence(
        term=term,
        X=grid,
        width=0.95,
    )

    baseline = np.nanmean(y)

    x = grid[:, term]
    curve = baseline + effect
    lower = baseline + confidence[:, 0]
    upper = baseline + confidence[:, 1]

    return x, curve, lower, upper


# =============================================================================
# 7. 绘图
# =============================================================================

def bubble_sizes(values, reference_values=None):
    values = np.asarray(values, dtype=float)

    if reference_values is None:
        reference_values = values

    ref = np.asarray(reference_values, dtype=float)
    ref = ref[np.isfinite(ref) & (ref > 0)]

    if ref.size == 0:
        return np.full(values.shape, 75.0)

    transformed_ref = np.log1p(ref)
    low, high = np.nanpercentile(transformed_ref, [5, 95])

    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 75.0)

    transformed = np.log1p(
        np.where(np.isfinite(values) & (values > 0), values, np.nan)
    )
    clipped = np.clip(transformed, low, high)

    sizes = (
        MIN_POINT_SIZE
        + (clipped - low) / (high - low) * POINT_SIZE_RANGE
    )
    sizes[~np.isfinite(sizes)] = 75.0

    return sizes


def add_gdp_population_legend(
    ax,
    subset_name,
    marker_map,
    population_values,
):
    population_values = np.asarray(population_values, dtype=float)
    population_values = population_values[
        np.isfinite(population_values) & (population_values > 0)
    ]

    if population_values.size == 0:
        levels = np.array([1e6, 10e6, 100e6], dtype=float)
    else:
        levels = np.nanpercentile(population_values, [25, 50, 75])

    areas = bubble_sizes(
        levels,
        reference_values=population_values,
    )

    def marker_size(area):
        return np.sqrt(area) * LEGEND_MARKER_SCALE

    groups = (
        ["High_GDP", "Medium_GDP", "Low_GDP"]
        if subset_name == "All_Countries"
        else [subset_name]
    )

    handles = []

    for group in groups:
        handles.append(
            Line2D(
                [], [],
                linestyle="none",
                marker="",
                label=GDP_LABELS[group],
            )
        )

        for pop_value, area in zip(levels, areas):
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

    header_indices = [0, 4, 8] if ncol == 3 else [0]
    texts = legend.get_texts()

    for idx in header_indices:
        if idx < len(texts):
            texts[idx].set_fontweight("bold")

    legend.get_frame().set_alpha(0.95)


def plot_cphi_panel(
    df,
    access_col,
    subset_name,
    output_path,
):
    required = [
        "CPHI_Distance",
        access_col,
        "Development_PC1",
        "GDP_Group",
        "Total_Population",
    ]

    data = df.dropna(subset=required).copy()

    min_n = (
        MIN_SAMPLE_SIZE_OVERALL
        if subset_name == "All_Countries"
        else MIN_SAMPLE_SIZE_SUBGROUP
    )

    if len(data) < min_n:
        print(
            f"样本不足，跳过：{access_col} | {subset_name} | N={len(data)}"
        )
        return None

    x_access = raw_access_vector(data, access_col)
    development = pd.to_numeric(
        data["Development_PC1"], errors="coerce"
    ).to_numpy(dtype=float)
    y = pd.to_numeric(
        data["CPHI_Distance"], errors="coerce"
    ).to_numpy(dtype=float)
    population = pd.to_numeric(
        data["Total_Population"], errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(x_access)
        & np.isfinite(development)
        & np.isfinite(y)
    )

    data = data.loc[valid].copy()
    x_access = x_access[valid]
    development = development[valid]
    y = y[valid]
    population = population[valid]

    if len(data) < min_n:
        print(
            f"有效样本不足，跳过：{access_col} | {subset_name} | N={len(data)}"
        )
        return None

    X = np.column_stack([x_access, development])

    gam = fit_gam(X, y)
    pred = gam.predict(X)
    cv_pred = cv_predictions(X, y)
    metrics = model_metrics(y, pred, cv_pred, gam)

    # -------------------------------------------------------------------------
    # 与前面四份代码完全一致的布局
    # -------------------------------------------------------------------------
    fig = plt.figure(
        figsize=SVG_FIGSIZE,
        dpi=SVG_DPI,
        facecolor="white",
    )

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

    norm_dev = mcolors.Normalize(
        vmin=np.nanmin(development),
        vmax=np.nanmax(development),
    )

    reference_population = pd.to_numeric(
        df["Total_Population"], errors="coerce"
    ).to_numpy(dtype=float)

    point_sizes = bubble_sizes(
        population,
        reference_values=reference_population,
    )

    groups = data["GDP_Group"].to_numpy()

    if subset_name == "All_Countries":
        for group, marker in GDP_MARKERS.items():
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
                    linewidth=0.4,
                    zorder=2,
                )
    else:
        ax_main.scatter(
            x_access,
            y,
            c=development,
            cmap="turbo",
            norm=norm_dev,
            s=point_sizes,
            marker=GDP_MARKERS.get(subset_name, "o"),
            alpha=0.78,
            edgecolors="white",
            linewidth=0.4,
            zorder=2,
        )

    curve_x, curve_y, lower, upper = partial_curve(
        gam,
        term=0,
        y=y,
    )

    ax_main.plot(
        curve_x,
        curve_y,
        color="black",
        linewidth=3,
        zorder=4,
    )

    ax_main.fill_between(
        curve_x,
        lower,
        upper,
        color="gray",
        alpha=0.25,
        zorder=3,
    )

    cv_r2_text = (
        f"{metrics['CV_R2']:.2f}"
        if np.isfinite(metrics["CV_R2"])
        else "NA"
    )

    ax_main.text(
        0.04,
        0.94,
        f"Baseline GAM $R^2$ = {metrics['R2']:.2f}\n"
        f"CV $R^2$ = {cv_r2_text}\n"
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

    if access_col == "Composite_Accessibility":
        x_label = "Composite Sports Accessibility Index"
        hist_x_title = "Composite Sports Accessibility"
    else:
        x_label = f"{ACCESS_NAME_MAP[access_col]}, log(x+1)"
        hist_x_title = ACCESS_NAME_MAP[access_col]

    ax_main.set_xlabel(
        x_label,
        fontsize=13,
        fontweight="bold",
    )

    ax_main.set_ylabel(
        CPHI_LABEL,
        fontsize=13,
        fontweight="bold",
    )

    ax_main.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    add_gdp_population_legend(
        ax_main,
        subset_name,
        GDP_MARKERS,
        reference_population,
    )

    # -------------------------------------------------------------------------
    # 上方 x 直方图
    # -------------------------------------------------------------------------
    _, bins_x, patches_x = ax_hist_x.hist(
        x_access,
        bins=HIST_BINS,
        edgecolor="white",
        linewidth=0.5,
    )

    norm_x = mcolors.Normalize(
        vmin=bins_x.min(),
        vmax=bins_x.max(),
    )

    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(
            cm.turbo(norm_x(value))
        )
        patch.set_alpha(0.95)

    ax_hist_x.set_title(
        hist_x_title,
        fontsize=11,
        fontweight="bold",
    )
    ax_hist_x.set_ylabel(
        "Country count",
        fontsize=9,
    )
    ax_hist_x.spines["top"].set_visible(False)
    ax_hist_x.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # 右侧 CPHI 直方图
    # -------------------------------------------------------------------------
    _, bins_y, patches_y = ax_hist_y.hist(
        y,
        bins=HIST_BINS,
        orientation="horizontal",
        edgecolor="white",
        linewidth=0.5,
    )

    norm_y = mcolors.Normalize(
        vmin=bins_y.min(),
        vmax=bins_y.max(),
    )

    for value, patch in zip(bins_y[:-1], patches_y):
        rgba = list(cm.turbo(norm_y(value)))
        dark_factor = 0.82
        rgba[0] *= dark_factor   # R
        rgba[1] *= dark_factor   # G
        rgba[2] *= dark_factor   # B
        patch.set_facecolor(tuple(rgba))
        patch.set_alpha(0.95)

    ax_hist_y.set_title(
        "Distance-to-Ideal\nCPHI",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_hist_y.set_xlabel(
        "Country count",
        fontsize=9,
    )
    ax_hist_y.spines["top"].set_visible(False)
    ax_hist_y.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Development-PC1 色条
    # -------------------------------------------------------------------------
    scalar_dev = cm.ScalarMappable(
        norm=norm_dev,
        cmap="turbo",
    )
    scalar_dev.set_array([])

    cbar_ax = fig.add_axes([
        0.12,
        0.03,
        0.62,
        0.012,
    ])

    cbar = fig.colorbar(
        scalar_dev,
        cax=cbar_ax,
        orientation="horizontal",
    )

    cbar.set_label(
        "Development-PC1",
        fontsize=11,
        fontweight="bold",
    )

    fig.suptitle(
        f"CPHI and {ACCESS_NAME_MAP[access_col]}\n"
        f"Model: Accessibility + Development-PC1 "
        f"(GDP + Urbanization + Vehicle ownership)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    save_clean_svg(
        fig,
        output_path,
    )

    print(
        f"Saved: {output_path} | "
        f"N={len(data)} | "
        f"R²={metrics['R2']:.3f} | "
        f"CV-R²={metrics['CV_R2']:.3f}"
    )

    return {
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "Outcome": "Distance-to-Ideal CPHI",
        "CPHI_Column": CPHI_COLUMN,
        "N": len(data),
        "R2": metrics["R2"],
        "CV_R2": metrics["CV_R2"],
        "RMSE": metrics["RMSE"],
        "CV_RMSE": metrics["CV_RMSE"],
        "MAE": metrics["MAE"],
        "AIC": metrics["AIC"],
        "GCV": metrics["GCV"],
        "EDF": metrics["EDF"],
        "Figure": os.path.basename(output_path),
    }


# =============================================================================
# 8. 主程序
# =============================================================================

def main():
    print("=" * 92)
    print("SEO -> Distance-to-Ideal CPHI GAM")
    print("=" * 92)

    df = load_and_prepare()

    access_cols = [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    subset_specs = [
        ("All_Countries", df),
        ("High_GDP", df[df["GDP_Group"] == "High_GDP"].copy()),
        ("Medium_GDP", df[df["GDP_Group"] == "Medium_GDP"].copy()),
        ("Low_GDP", df[df["GDP_Group"] == "Low_GDP"].copy()),
    ]

    figure_rows = []

    for access_col in access_cols:
        short = ACCESS_SHORT_NAME[access_col]

        for subset_name, subset_df in subset_specs:
            filename = (
                f"CPHI_Distance_{short}_{subset_name}.svg"
            )

            output_path = os.path.join(
                FIG_DIR,
                filename,
            )

            row = plot_cphi_panel(
                subset_df,
                access_col,
                subset_name,
                output_path,
            )

            if row is not None:
                figure_rows.append(row)

    summary = pd.DataFrame(figure_rows)

    summary.to_csv(
        os.path.join(TABLE_DIR, "CPHI_Distance_GAM_Summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    model_cols = [
        "Standard_Country",
        "Continent",
        "Total_Population",
        "GDP_per_capita_USD",
        "Urbanization_Rate",
        "Motor_Vehicles_Per_1000",
        "Log_GDP",
        "Log_Vehicle_Ownership",
        "Development_PC1",
        "GDP_Group",
        "CPHI_Distance",
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    available_cols = [
        c for c in model_cols
        if c in df.columns
    ]

    df[available_cols].to_csv(
        os.path.join(TABLE_DIR, "CPHI_Distance_Model_Data.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("\nCompleted.")
    print(f"Expected maximum figures: {len(access_cols) * len(subset_specs)}")
    print(f"Actually generated: {len(figure_rows)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行错误：{exc}")

        import traceback
        traceback.print_exc()
