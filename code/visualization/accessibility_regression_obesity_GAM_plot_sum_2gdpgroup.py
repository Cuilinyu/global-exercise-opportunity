"""
Obesity vs Accessibility — simplified CVD-style version with two GDP groups
==========================================================================
本版基于原始肥胖率脚本修改：
1. 仅保留主图结构：顶部 accessibility 直方图 + 主 GAM 图 + 右侧 obesity 直方图 + 底部 Development-PC1 颜色条。
2. 删除主图右侧的 adjusted-effect 相关性曲线图。
3. GDP 分组压缩为两组：
   - High_GDP: GDP per capita >= 13,845 USD
   - Low_GDP:  GDP per capita <  13,845 USD
4. 保留 All countries 总图。
5. 四类可达性（Composite / High / Medium / Low）均输出：
   - All countries
   - High GDP
   - Low GDP
   共 12 张图。
"""

import os
import re
import warnings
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
from pygam import LinearGAM, s

warnings.filterwarnings("ignore")


# =============================================================================
# 1. 配置
# =============================================================================

TARGET_YEAR = 2022
TARGET_GENDER = "Both sexes"

MIN_SAMPLE_SIZE_OVERALL = 30
MIN_SAMPLE_SIZE_SUBGROUP = 18

CV_FOLDS = 5
CV_RANDOM_STATE = 42

GDP_HIGH_THRESHOLD = 13845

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


# =============================================================================
# 2. 路径
# =============================================================================

PATH_OBESITY = (
    "/home/storageSDA1/fyz_zrh/experience/data/"
    "obesity_data.csv"
)

PATH_ACCESS = (
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "accessibility_colour/"
    "global_national_accessibility_combined(no grass).csv"
)

PATH_GDP = (
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "economy_data/GDP 数据(OSM).csv"
)

PATH_UNDERNOURISHMENT = (
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "FAO_data/2022年营养不足率.csv"
)

PATH_VEHICLE = (
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "vehicle_data/2022年人均机动车拥有量.csv"
)

PATH_URBAN = (
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "urban_data/2022年城市化率.csv"
)

OUTPUT_DIR = (
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "Regression Analysis/GAM/"
    "obesity_accessibility_cvd_style_vehicle_separated_2gdpgroup"
)

FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

for directory in [OUTPUT_DIR, FIG_DIR, TABLE_DIR]:
    os.makedirs(directory, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "font.size": 10,
})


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
        if any(key in text for key in keywords) and not any(key in text for key in exclude):
            return col
    return None


# =============================================================================
# 4. 数据读取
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

    z_columns = []

    print("\n构建综合可达性：")
    for column, weight in ACCESS_WEIGHTS.items():
        if column not in wide.columns:
            raise ValueError(f"缺少可达性列：{column}")

        log_values = np.log1p(pd.to_numeric(wide[column], errors="coerce"))
        mean_value = log_values.mean()
        std_value = log_values.std(ddof=0)

        if not np.isfinite(std_value) or std_value <= 0:
            raise ValueError(f"{column} 标准差无效。")

        z_col = f"{column}_Z"
        wide[z_col] = (log_values - mean_value) / std_value
        z_columns.append(z_col)

        print(
            f"  {column}: mean={mean_value:.6f}, "
            f"SD={std_value:.6f}, weight={weight:.6f}"
        )

    complete = wide[z_columns].notna().all(axis=1)
    wide["Composite_Accessibility"] = np.nan
    wide.loc[complete, "Composite_Accessibility"] = sum(
        weight * wide.loc[complete, f"{column}_Z"]
        for column, weight in ACCESS_WEIGHTS.items()
    )

    print(f"综合可达性有效国家数：{complete.sum()}")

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
# 5. PCA 与整合
# =============================================================================

def create_development_pc1(df):
    out = df.copy()

    out["Log_GDP"] = np.where(
        out["GDP_per_capita_USD"] > 0,
        np.log(out["GDP_per_capita_USD"]),
        np.nan,
    )

    # 关键修改：车辆拥有量不再进入 PC1
    out["Log_Vehicle_Ownership"] = np.where(
        out["Motor_Vehicles_Per_1000"].ge(0),
        np.log1p(out["Motor_Vehicles_Per_1000"]),
        np.nan,
    )

    pca_columns = [
        "Log_GDP",
        "Undernourishment_Rate",
        "Urbanization_Rate",
    ]

    complete = out[pca_columns].notna().all(axis=1)

    if complete.sum() < MIN_SAMPLE_SIZE_OVERALL:
        raise ValueError(f"Development-PC1 样本不足：N={complete.sum()}")

    standardized = StandardScaler().fit_transform(out.loc[complete, pca_columns])
    pca = PCA(n_components=1)
    scores = pca.fit_transform(standardized).ravel()
    loadings = pca.components_[0].copy()

    if loadings[pca_columns.index("Log_GDP")] < 0:
        scores *= -1
        loadings *= -1

    out.loc[complete, "Development_PC1"] = scores

    rows = [
        {
            "Section": "PCA",
            "Item": "Development_PC1_Explained_Variance",
            "Value": pca.explained_variance_ratio_[0],
            "N": int(complete.sum()),
        }
    ]

    for variable, loading in zip(pca_columns, loadings):
        rows.append(
            {
                "Section": "PCA_Loading",
                "Item": variable,
                "Value": loading,
                "N": int(complete.sum()),
            }
        )

    print("\nDevelopment-PC1：")
    print(f"  PC1 explained variance = {pca.explained_variance_ratio_[0]:.2%}")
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

    high_threshold = GDP_HIGH_THRESHOLD
    merged["GDP_Group"] = np.where(
        merged["GDP_per_capita_USD"] >= high_threshold,
        "High_GDP",
        "Low_GDP",
    )
    merged.loc[merged["GDP_per_capita_USD"].isna(), "GDP_Group"] = np.nan

    summary_rows.append(
        {
            "Section": "GDP_Grouping",
            "Item": "High_GDP_threshold_USD_per_capita",
            "Value": float(GDP_HIGH_THRESHOLD),
            "N": int(merged["GDP_per_capita_USD"].notna().sum()),
        }
    )
    for group, n in merged["GDP_Group"].value_counts(dropna=False).items():
        summary_rows.append(
            {
                "Section": "GDP_Group",
                "Item": str(group),
                "Value": n / len(merged) if len(merged) else np.nan,
                "N": int(n),
            }
        )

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
# 6. 建模工具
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
# 7. 独立贡献与共线性检查
# =============================================================================

def independent_contribution_rows(data, access_col, subset_name):
    x_access = raw_access_vector(data, access_col)
    development = data["Development_PC1"].to_numpy()
    vehicle = data["Log_Vehicle_Ownership"].to_numpy()
    y = data["Target_Y"].to_numpy()

    full_X = np.column_stack([x_access, development, vehicle])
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
        "Vehicle ownership",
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

    cols = ["Access_Var", "Development_PC1", "Log_Vehicle_Ownership"]
    tmp = tmp.dropna(subset=cols)

    if len(tmp) < 10:
        return []

    pearson = tmp[cols].corr(method="pearson")
    spearman = tmp[cols].corr(method="spearman")
    vif_df = compute_vif_table(tmp, cols)

    name_map = {
        "Access_Var": ACCESS_NAME_MAP[access_col],
        "Development_PC1": "Development-PC1",
        "Log_Vehicle_Ownership": "Vehicle ownership",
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
# 8. 绘图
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
    return 35 + (clipped - low) / (high - low) * 180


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
        "Low_GDP": "Low GDP",
    }

    if subset_name == "All_Countries":
        groups = ["High_GDP", "Low_GDP"]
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

    ncol = 2 if subset_name == "All_Countries" else 1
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
    header_indices = [0, 4] if ncol == 2 else [0]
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


def plot_mega_panel(df, access_col, subset_name, output_path, scheme_title):
    required = [
        "Target_Y",
        access_col,
        "Development_PC1",
        "Log_Vehicle_Ownership",
        "Motor_Vehicles_Per_1000",
        "Continent",
        "GDP_Group",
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
    y = data["Target_Y"].to_numpy()

    X = np.column_stack([x_access, development, vehicle_log])
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)

    data = data.loc[valid].copy()
    x_access = x_access[valid]
    development = development[valid]
    vehicle_log = vehicle_log[valid]
    y = y[valid]
    X = X[valid]

    if len(data) < min_n:
        print(f"有效样本不足，跳过：{access_col} | {subset_name} | N={len(data)}")
        return None, [], []

    gam = fit_gam_matrix(X, y)
    full_r2 = r2_score(y, gam.predict(X))
    cv_metrics = cross_validated_metrics(X, y)

    contribution_rows = independent_contribution_rows(data, access_col, subset_name)
    collinearity = collinearity_rows(data, access_col, subset_name)

    fig = plt.figure(figsize=(11.8, 7.8), dpi=300, facecolor="white")
    outer = GridSpec(
        2, 3,
        width_ratios=[7.3, 1.25, 0.02],
        height_ratios=[1.25, 8.0],
        wspace=0.18,
        hspace=0.18,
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
        "Low_GDP": "^",
    }
    groups = data["GDP_Group"].to_numpy()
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
        f"Full GAM $R^2$ = {full_r2:.2f}\nCV $R^2$ = {cv_metrics['CV_R2']:.2f}\n$N$ = {len(data)}",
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

    _, bins_x, patches_x = ax_hist_x.hist(
        x_access,
        bins=35,
        edgecolor="white",
        linewidth=0.5,
    )
    norm_x = mcolors.Normalize(vmin=bins_x.min(), vmax=bins_x.max())
    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(cm.turbo(norm_x(value)))
        patch.set_alpha(0.95)

    ax_hist_x.set_title(ACCESS_NAME_MAP[access_col], fontsize=11.5, fontweight="bold")
    ax_hist_x.set_xlabel(
        "Composite accessibility index" if access_col == "Composite_Accessibility" else "Log(Accessibility + 1)",
        fontsize=9,
    )
    ax_hist_x.set_ylabel("Country count", fontsize=9)
    ax_hist_x.spines["top"].set_visible(False)
    ax_hist_x.spines["right"].set_visible(False)

    _, bins_y, patches_y = ax_hist_y.hist(
        y,
        bins=35,
        orientation="horizontal",
        edgecolor="white",
        linewidth=0.5,
    )
    norm_y = mcolors.Normalize(vmin=bins_y.min(), vmax=bins_y.max())
    for value, patch in zip(bins_y, patches_y):
        patch.set_facecolor(cm.plasma(norm_y(value)))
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
        title = (
            f"Global Obesity and {ACCESS_NAME_MAP[access_col]}\n"
            f"{scheme_title}"
        )
    else:
        group_label = {
            "High_GDP": "High GDP countries",
            "Low_GDP": "Low GDP countries",
        }[subset_name]
        title = (
            f"Obesity and {ACCESS_NAME_MAP[access_col]}\n"
            f"{scheme_title} | {group_label}"
        )

    fig.suptitle(title, fontsize=16.0, fontweight="bold", y=0.975)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

    figure_row = {
        "Section": "Figure",
        "Figure_Name": os.path.basename(output_path),
        "Access_Type": ACCESS_SHORT_NAME[access_col],
        "Subset": subset_name,
        "N": len(data),
        "Full_GAM_R2_InSample": full_r2,
        "CV_R2": cv_metrics["CV_R2"],
        "CV_RMSE": cv_metrics["CV_RMSE"],
        "CV_MAE": cv_metrics["CV_MAE"],
        "Median_Log_Vehicle_Ownership": float(np.nanmedian(vehicle_log)),
    }

    return figure_row, contribution_rows, collinearity


# =============================================================================
# 9. 表格输出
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
            ["Figure_Name", "Access_Type", "Subset", "N", "Full_GAM_R2_InSample", "CV_R2", "CV_RMSE", "CV_MAE"],
            "Obesity figure summary",
            os.path.join(TABLE_DIR, "Figure_Summary.png"),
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
# 10. 主程序
# =============================================================================

def main():
    print("=" * 100)
    print("Obesity GAM with simplified CVD-style output")
    print("=" * 100)
    print(
        f"GDP grouping: High_GDP >= {GDP_HIGH_THRESHOLD:,} USD per capita; "
        f"Low_GDP < {GDP_HIGH_THRESHOLD:,} USD per capita"
    )

    df, summary_rows, pca, loadings, pca_columns = load_and_prepare()

    scheme_title = (
        "Model: Accessibility + Development-PC1 "
        "(GDP + Undernourishment + Urbanization) + Vehicle ownership"
    )

    figure_rows = []
    contribution_rows = []
    collinearity_all_rows = []

    all_access_cols = [
        "Composite_Accessibility",
        "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports_accessibility",
    ]

    gdp_groups = ["High_GDP", "Low_GDP"]

    for access_col in all_access_cols:
        short = ACCESS_SHORT_NAME[access_col]

        if access_col == "Composite_Accessibility":
            overall_filename = "Figure_00_Composite_All_Countries.png"
        else:
            overall_filename = f"Figure_{short}_All_Countries.png"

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

        for group in gdp_groups:
            subset_df = df[df["GDP_Group"] == group].copy()

            subgroup_path = os.path.join(FIG_DIR, f"Figure_{short}_{group}.png")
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
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"主图目录：{FIG_DIR}")
    print(f"表格目录：{TABLE_DIR}")
    print(f"成功生成主图数：{len(figure_rows)}（目标 12）")
    print(f"独立贡献记录数：{len(contribution_rows)}")
    print(f"共线性检查记录数：{len(collinearity_all_rows)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n运行错误：{exc}")
        import traceback
        traceback.print_exc()
