#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, warnings
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold
from pygam import LinearGAM, s

warnings.filterwarnings("ignore")

# =============================================================================
# 1. Configuration
# =============================================================================
PATH_ACCESS_DATA = r"D:\科研小组\数据\数据来源\global_national_accessibility_combined(no grass).csv"
PATH_CSEOA = r"D:\科研小组\数据\数据来源\national_accessibility_with_CSEOA.xlsx"
PATH_GDP_DATA = r"D:\科研小组\数据\数据来源\GDP 数据(OSM).csv"
PATH_URBANIZATION_DATA = r"D:\科研小组\数据\数据来源\2022年城市化率.csv"
PATH_VEHICLE_DATA = r"D:\科研小组\数据\数据来源\2022年人均机动车拥有量.csv"
OUTPUT_DIR = r"D:\科研小组\代码\画图\统一画图\accessibility_16plots_GAM"

TARGET_YEAR = "2022"
GDP_THRESHOLDS = [4466, 13845]
ENABLE_GDP_STRATIFICATION = True
MIN_SAMPLE_SIZE_OVERALL = 30
MIN_SAMPLE_SIZE_SUBGROUP = 15
CV_FOLDS = 5
CV_RANDOM_STATE = 42

ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}

SVG_FIGSIZE = (7.087, 5.20)
TOP_H, MAIN_H, MAIN_W, RHIST_W = 1.00, 4.25, 5.60, 1.00
SVG_DPI = 300
HIST_BINS = 35
FONT_FAMILY = "Arial"

# Urbanization colours for the main scatter plot and lower colour bar.
DEVELOPMENT_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "development",
    [
        "#2166AC",  # deep blue
        "#4F7BD9",  # blue
        "#7B7FE5",  # blue-violet
        "#B58BE2",  # lavender
        "#E58CC8",  # pink
        "#F49A9A",  # coral pink
        "#F0805A",  # coral orange
        "#D94A3A",  # red-orange
        "#9E1F2D",  # deep red
    ]
)
# Top GDP histogram: blue, cyan, light green, yellow, brown.
GDP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "gdp_hist",
    [
        "#3C6FA8",  # blue
        "#6885D6",  # soft blue
        "#928EE0",  # soft violet
        "#C29AD8",  # soft lavender-pink
        "#E8B0B8",  # pale pink
        "#F1AE88",  # soft peach
        "#E57D59",  # orange
        "#B64640",  # muted red
    ]
)

SEO_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "seo_hist",
    [
        "#4A86CF",  # blue
        "#6E8FE3",  # soft blue-violet
        "#9B9AE6",  # light violet
        "#D39ED8",  # soft pink-purple
        "#F0B3B3",  # light coral pink
        "#EE9A72",  # soft orange
        "#E47052",  # orange-red
        "#C63D3D",  # deep red
    ]
)
# Contribution-bar colours.
CONTRIB_COLORS = {
    "GDP per capita": "#4F7FA8",
    "Urbanization": "#E07A5F",
    "Vehicle ownership": "#6C5B7B",
}
# =============================================================================
# 3. Analysis definitions
# =============================================================================
ACCESSIBILITY_TARGETS = [
    {"column": "Composite_Accessibility", "short": "Composite",
     "label": "Composite Sports Accessibility Index", "title": "Composite Sports Accessibility"},
    {"column": "High_Intensity_Sports_accessibility_Z", "short": "High_Intensity",
     "label": "High-Intensity Sports Accessibility Index", "title": "High-Intensity Sports Accessibility"},
    {"column": "Medium_Intensity_Sports_accessibility_Z", "short": "Medium_Intensity",
     "label": "Medium-Intensity Sports Accessibility Index", "title": "Medium-Intensity Sports Accessibility"},
    {"column": "Low_Intensity_Sports_accessibility_Z", "short": "Low_Intensity",
     "label": "Low-Intensity Sports Accessibility Index", "title": "Low-Intensity Sports Accessibility"},
]

PREDICTOR_COLUMNS = ["Log_GDP", "Urbanization_Rate", "Log_Vehicle"]
PREDICTOR_LABELS = {
    "Log_GDP": "GDP per capita",
    "Urbanization_Rate": "Urbanization",
    "Log_Vehicle": "Vehicle ownership",
}

FACILITY_NAME_MAPPING = {
    "High_Intensity_Sports": "High_Intensity_Sports_accessibility",
    "Medium_Intensity_Sports": "Medium_Intensity_Sports_accessibility",
    "Low_Intensity_Sports": "Low_Intensity_Sports_accessibility",
    "Formal Sports Facilities": "High_Intensity_Sports_accessibility",
    "Sports Grounds & Fields": "Medium_Intensity_Sports_accessibility",
    "Public Open Exercise Space": "Low_Intensity_Sports_accessibility",
}

COUNTRY_NAME_MAPPING = {
    "bahamas, the": "Bahamas",
    "bolivia (plurinational state of)": "Bolivia",
    "bosnia_herzegovina": "Bosnia and Herzegovina",
    "brunei darussalam": "Brunei",
    "burkina_faso": "Burkina Faso",
    "cape_verde": "Cabo Verde",
    "central_african_republic": "Central African Republic",
    "china, hong kong sar": "Hong Kong",
    "china, macao sar": "Macao",
    "congo, dem. rep.": "Democratic Republic of the Congo",
    "congo, rep.": "Republic of the Congo",
    "costa_rica": "Costa Rica",
    "côte d'ivoire": "Cote d'Ivoire",
    "czech republic": "Czechia",
    "czechia": "Czechia",
    "egypt, arab rep.": "Egypt",
    "gambia, the": "Gambia",
    "hong kong sar, china": "Hong Kong",
    "iran (islamic republic of)": "Iran",
    "iran, islamic rep.": "Iran",
    "korea, dem. people's rep.": "Democratic People's Republic of Korea",
    "korea, rep.": "Republic of Korea",
    "kyrgyz republic": "Kyrgyzstan",
    "lao pdr": "Lao People's Democratic Republic",
    "macao sar, china": "Macao",
    "micronesia, fed. sts.": "Micronesia (Federated States of)",
    "republic of moldova": "Moldova",
    "russian federation": "Russia",
    "slovak republic": "Slovakia",
    "state of palestine": "Palestine",
    "syrian arab republic": "Syria",
    "timor-leste": "Timor Leste",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "united republic of tanzania": "Tanzania",
    "united states of america": "United States",
    "united kingdom of great britain and northern ireland": "United Kingdom",
    "venezuela (bolivarian republic of)": "Venezuela",
    "venezuela, rb": "Venezuela",
    "viet nam": "Vietnam",
    "yemen, rep.": "Yemen",
}

REGION_KEYWORDS = [
    "africa", "asia", "europe", "america", "income", "oecd", "world",
    "union", "region", "caribbean", "pacific", "middle east",
    "north africa", "sub-saharan", "small states", "least developed",
    "landlocked", "euro area", "ida", "ibrd", "not classified",
]

CONTINENT_COLOR_MAP = {
    "Europe": "#D55E00", "Africa": "#0072B2", "Asia": "#009E73",
    "North America": "#E69F00", "South America": "#CC79A7",
    "Oceania": "#56B4E9", "Central America": "#F0E442", "Unknown": "#999999",
}

GDP_MARKERS = {"High_GDP": "s", "Medium_GDP": "o", "Low_GDP": "^"}
GDP_LABELS = {"High_GDP": "High GDP", "Medium_GDP": "Medium GDP", "Low_GDP": "Low GDP"}

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "axes.unicode_minus": False,
    "font.size": 10,
    "svg.fonttype": "none",
})

# =============================================================================
# 4. SVG utilities
# =============================================================================
def flatten_svg_groups(svg_path):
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
            if set(child.attrib) - {"id"}:
                continue
            idx = list(parent).index(child)
            parent.remove(child)
            for grandchild in list(child):
                parent.insert(idx, grandchild)
                idx += 1

    walk(root)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)

def save_clean_svg(fig, path):
    fig.savefig(path, format="svg", dpi=SVG_DPI)
    plt.close(fig)
    try:
        flatten_svg_groups(path)
    except Exception as exc:
        print(f"SVG cleanup skipped: {exc}")

# =============================================================================
# 5. Output directory
# =============================================================================
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
for d in [OUTPUT_DIR, FIG_DIR, TABLE_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# 6. Shared utilities
# =============================================================================
def robust_read_csv(filepath, **kwargs):
    last_error = None
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(filepath, encoding=enc, **kwargs)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Cannot read file: {filepath}\n{last_error}")

def clean_country_name(name):
    if pd.isna(name):
        return None
    return re.sub(r"\s+", " ", str(name).strip().replace("_", " "))

def map_to_standard_country(country_name):
    if pd.isna(country_name) or not str(country_name).strip():
        return None
    original = clean_country_name(country_name)
    key = original.lower()
    if key in COUNTRY_NAME_MAPPING:
        return COUNTRY_NAME_MAPPING[key]
    best_match, best_ratio = None, 0.90
    for candidate, standard in COUNTRY_NAME_MAPPING.items():
        ratio = SequenceMatcher(None, key, candidate).ratio()
        if ratio > best_ratio:
            best_match, best_ratio = standard, ratio
    return best_match or original

def is_region(name):
    if pd.isna(name):
        return True
    lower = str(name).lower()
    return any(k in lower for k in REGION_KEYWORDS)

def parse_numeric_column(series):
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

# =============================================================================
# 7. Read data
# =============================================================================
def load_world_bank_2022(filepath, value_name):
    df = robust_read_csv(filepath, skiprows=4)
    year_col = TARGET_YEAR if TARGET_YEAR in df.columns else next((c for c in df.columns if str(c).strip() == TARGET_YEAR), None)
    if year_col is None:
        raise ValueError(f"{filepath} does not contain year {TARGET_YEAR}.")
    out = df[["Country Name", year_col]].copy()
    out.columns = ["Standard_Country", value_name]
    out["Standard_Country"] = out["Standard_Country"].apply(map_to_standard_country)
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")
    out = out[(~out["Standard_Country"].apply(is_region)) & out[value_name].notna()]
    return out.groupby("Standard_Country", as_index=False)[value_name].mean()

def load_urbanization(filepath):
    df = robust_read_csv(filepath)
    year_col = find_column(df, ["year", "time"])
    if year_col is not None:
        years = pd.to_numeric(df[year_col], errors="coerce")
        target = df[years == int(TARGET_YEAR)].copy()
        if not target.empty:
            df = target
    country_col = find_column(df, ["country", "nation", "entity", "area", "location"]) or df.columns[0]
    value_col = find_column(df, ["urbanization", "urban", "rate", "percent", "value"], exclude=["country", "code", "year"])
    if value_col is None:
        value_col = next(c for c in df.columns if c != country_col)
    out = df[[country_col, value_col]].copy()
    out.columns = ["Standard_Country", "Urbanization_Rate"]
    out["Standard_Country"] = out["Standard_Country"].apply(map_to_standard_country)
    out["Urbanization_Rate"] = parse_numeric_column(out["Urbanization_Rate"])
    out = out[out["Urbanization_Rate"].between(0, 100, inclusive="both")]
    return out.dropna().groupby("Standard_Country", as_index=False)["Urbanization_Rate"].mean()

def load_vehicle(filepath):
    df = robust_read_csv(filepath)
    country_col = find_column(df, ["country", "nation", "entity", "area"]) or df.columns[0]
    vehicle_col = find_column(df, ["vehicle", "motor", "car"], exclude=["country"])
    if vehicle_col is None:
        vehicle_col = next(c for c in df.columns if c != country_col)
    out = df[[country_col, vehicle_col]].copy()
    out.columns = ["Standard_Country", "Motor_Vehicles_Per_1000"]
    out["Standard_Country"] = out["Standard_Country"].apply(map_to_standard_country)
    out["Motor_Vehicles_Per_1000"] = parse_numeric_column(out["Motor_Vehicles_Per_1000"])
    out = out[out["Motor_Vehicles_Per_1000"].between(0, 2000, inclusive="both")]
    return out.dropna().groupby("Standard_Country", as_index=False)["Motor_Vehicles_Per_1000"].mean()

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
    selected["Standard_Country"] = selected["Standard_Country"].apply(map_to_standard_country)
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
    raw = robust_read_csv(PATH_ACCESS_DATA)
    cols = {str(c).lower().strip(): c for c in raw.columns}
    country_col = cols.get("country")
    type_col = cols.get("facility_type", cols.get("type"))
    value_col = cols.get("national_weighted_access", cols.get("value"))
    continent_col = cols.get("continent")
    if not all([country_col, type_col, value_col]):
        raise ValueError("Cannot identify country, facility type, or accessibility value columns.")

    selected = [country_col, type_col, value_col]
    names = ["Standard_Country", "Facility_Type", "Access_Value"]
    if continent_col:
        selected.append(continent_col)
        names.append("Continent")

    df = raw[selected].copy()
    df.columns = names
    if "Continent" not in df.columns:
        df["Continent"] = "Unknown"

    df["Standard_Country"] = df["Standard_Country"].apply(map_to_standard_country)
    df["Facility_Type"] = df["Facility_Type"].astype(str).str.strip().replace(FACILITY_NAME_MAPPING)
    df["Access_Value"] = pd.to_numeric(df["Access_Value"], errors="coerce")
    df = df[df["Access_Value"].ge(0)].dropna(subset=["Standard_Country", "Access_Value"])

    info = df.groupby("Standard_Country", as_index=False).agg(Continent=("Continent", "first"))
    wide = (
        df.pivot_table(index="Standard_Country", columns="Facility_Type", values="Access_Value", aggfunc="mean")
        .reset_index()
        .merge(info, on="Standard_Country", how="left")
    )
    wide.columns.name = None
    wide["Continent"] = wide["Continent"].fillna("Unknown")

    target_columns = ["Standard_Country", "Continent"]
    z_columns = []
    for column, weight in ACCESS_WEIGHTS.items():
        if column not in wide.columns:
            raise ValueError(f"Missing accessibility column: {column}")
        raw_value = pd.to_numeric(wide[column], errors="coerce")
        log_value = np.log1p(raw_value)
        std = log_value.std(ddof=0)
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid standard deviation for {column}.")
        log_col, z_col = f"{column}_Log1p", f"{column}_Z"
        wide[log_col] = log_value
        wide[z_col] = (log_value - log_value.mean()) / std
        target_columns.extend([column, log_col, z_col])
        z_columns.append(z_col)
        print(f"{column}: weight={weight:.6f}, mean={log_value.mean():.6f}, SD={std:.6f}")

    # Read country-level population-weighted CSEOA directly, retaining its original scale and negative values.
    wide["Composite_Accessibility"] = load_cseoa_from_table(wide["Standard_Country"])
    target_columns.append("Composite_Accessibility")
    return wide[target_columns]

def load_and_merge():
    access = load_accessibility()
    gdp = load_world_bank_2022(PATH_GDP_DATA, "GDP_per_capita_USD")
    urban = load_urbanization(PATH_URBANIZATION_DATA)
    vehicle = load_vehicle(PATH_VEHICLE_DATA)

    matching_rows = []
    access_set = set(access["Standard_Country"])
    for name, data in [("GDP", gdp), ("Urbanization", urban), ("Vehicle", vehicle)]:
        data_set = set(data["Standard_Country"])
        matched = access_set & data_set
        matching_rows.append({
            "Dataset": name,
            "Accessibility_Countries": len(access_set),
            "Matched_Countries": len(matched),
            "Matching_Rate": len(matched) / len(access_set) if access_set else np.nan,
            "Missing_Countries": "; ".join(sorted(access_set - data_set)),
        })

    merged = access.copy()
    for data in [gdp, urban, vehicle]:
        merged = merged.merge(data, on="Standard_Country", how="left")

    merged["Log_GDP"] = np.where(merged["GDP_per_capita_USD"] > 0, np.log(merged["GDP_per_capita_USD"]), np.nan)
    merged["Log_Vehicle"] = np.where(merged["Motor_Vehicles_Per_1000"] >= 0, np.log1p(merged["Motor_Vehicles_Per_1000"]), np.nan)

    low, high = GDP_THRESHOLDS
    merged["GDP_Group"] = np.select(
        [merged["GDP_per_capita_USD"] >= high, merged["GDP_per_capita_USD"] >= low],
        ["High_GDP", "Medium_GDP"],
        default="Low_GDP",
    )
    merged.loc[merged["GDP_per_capita_USD"].isna(), "GDP_Group"] = np.nan
    return merged, pd.DataFrame(matching_rows)

# =============================================================================
# 8. GAM
# =============================================================================
def build_gam_terms(n_features):
    terms = s(0, n_splines=8)
    for i in range(1, n_features):
        terms += s(i, n_splines=8)
    return terms

def fit_gam(X, y):
    return LinearGAM(build_gam_terms(X.shape[1]), lam=5.0, max_iter=300).fit(X, y)

def cross_validated_predictions(X, y):
    n_splits = min(CV_FOLDS, len(y))
    if n_splits < 3:
        return np.full(len(y), np.nan)
    predictions = np.full(len(y), np.nan)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    for train_idx, test_idx in splitter.split(X):
        model = fit_gam(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict(X[test_idx])
    return predictions

def model_metrics(y, prediction, cv_prediction, gam):
    statistics = gam.statistics_
    return {
        "N": len(y),
        "R2_InSample": r2_score(y, prediction),
        "CV_R2": r2_score(y, cv_prediction) if np.isfinite(cv_prediction).all() else np.nan,
        "RMSE": np.sqrt(mean_squared_error(y, prediction)),
        "MAE": mean_absolute_error(y, prediction),
        "AIC": statistics.get("AIC", np.nan),
        "Pseudo_R2_Explained_Deviance": statistics.get("pseudo_r2", {}).get("explained_deviance", np.nan),
        "Effective_DOF": statistics.get("edof", np.nan),
    }

def variable_contribution_by_drop_one(X, y, metrics, target, subset_name):
    full_r2 = metrics.get("R2_InSample", np.nan)
    full_cv_r2 = metrics.get("CV_R2", np.nan)
    rows = []

    for idx, term_name in enumerate(PREDICTOR_COLUMNS):
        reduced_X = np.delete(X, idx, axis=1)
        reduced_gam = fit_gam(reduced_X, y)
        reduced_pred = reduced_gam.predict(reduced_X)
        reduced_r2 = r2_score(y, reduced_pred)
        reduced_cv_pred = cross_validated_predictions(reduced_X, y)
        reduced_cv_r2 = r2_score(y, reduced_cv_pred) if np.isfinite(reduced_cv_pred).all() else np.nan

        r2_loss = full_r2 - reduced_r2 if np.isfinite(full_r2) else np.nan
        cv_r2_loss = full_cv_r2 - reduced_cv_r2 if np.isfinite(full_cv_r2) and np.isfinite(reduced_cv_r2) else np.nan

        rows.append({
            "Target": target["title"],
            "Target_Column": target["column"],
            "Target_Short": target["short"],
            "Subset": subset_name,
            "Term": term_name,
            "Term_Label": PREDICTOR_LABELS.get(term_name, term_name),
            "Full_R2": full_r2,
            "Reduced_R2_Without_Term": reduced_r2,
            "R2_Loss": r2_loss,
            "R2_Loss_Positive": max(r2_loss, 0) if np.isfinite(r2_loss) else np.nan,
            "Full_CV_R2": full_cv_r2,
            "Reduced_CV_R2_Without_Term": reduced_cv_r2,
            "CV_R2_Loss": cv_r2_loss,
            "CV_R2_Loss_Positive": max(cv_r2_loss, 0) if np.isfinite(cv_r2_loss) else np.nan,
        })

    total_loss = np.nansum([r["R2_Loss_Positive"] for r in rows])
    total_cv_loss = np.nansum([r["CV_R2_Loss_Positive"] for r in rows])

    for row in rows:
        row["Contribution_Percent"] = row["R2_Loss_Positive"] / total_loss * 100 if total_loss > 0 and np.isfinite(row["R2_Loss_Positive"]) else np.nan
        row["CV_Contribution_Percent"] = row["CV_R2_Loss_Positive"] / total_cv_loss * 100 if total_cv_loss > 0 and np.isfinite(row["CV_R2_Loss_Positive"]) else np.nan
    return rows

def term_statistics(gam, subset_name):
    p_values = gam.statistics_.get("p_values", [])
    edof_per_coef = np.asarray(gam.statistics_.get("edof_per_coef", []), dtype=float)
    rows, term_names, coef_start = [], ["Log_GDP", "Urbanization_Rate", "Log_Vehicle"], 0

    for term_index, (term, term_name) in enumerate(zip(gam.terms, term_names + ["Intercept"])):
        n_coef = term.n_coefs
        term_edf = float(np.nansum(edof_per_coef[coef_start:coef_start + n_coef])) if edof_per_coef.size else np.nan
        coef_start += n_coef
        if term_index >= 3:
            break
        rows.append({
            "Subset": subset_name,
            "Term": term_name,
            "EDF": term_edf,
            "P_Value": p_values[term_index] if term_index < len(p_values) else np.nan,
        })
    return rows

# =============================================================================
# 9. Plotting utilities
# =============================================================================
def size_map(values, reference_values=None):
    values = np.asarray(values, dtype=float)

    reference = (
        values
        if reference_values is None
        else np.asarray(reference_values, dtype=float)
    )

    reference = reference[np.isfinite(reference)]

    if reference.size == 0:
        return np.full(values.shape, 55.0)

    low, high = np.nanpercentile(reference, [5, 95])

    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.full(values.shape, 55.0)

    clipped = np.clip(values, low, high)

    return 24 + (clipped - low) / (high - low) * 120
def partial_curve(gam, term, y):
    grid = gam.generate_X_grid(term=term, n=200)
    effect, ci = gam.partial_dependence(term=term, X=grid, width=0.95)
    center = effect.mean()
    return grid[:, term], effect - center + y.mean(), ci[:, 0] - center + y.mean(), ci[:, 1] - center + y.mean()

def add_gdp_vehicle_legend(ax, subset_name, vehicle_reference):
    vehicle_reference = np.asarray(vehicle_reference, dtype=float)
    vehicle_reference = vehicle_reference[np.isfinite(vehicle_reference)]
    levels = np.nanpercentile(vehicle_reference, [25, 50, 75]) if vehicle_reference.size else np.array([100.0, 300.0, 600.0])
    areas = size_map(levels, reference_values=vehicle_reference)
    marker_sizes = np.sqrt(areas) * 0.70
    groups = ["Low_GDP", "Medium_GDP", "High_GDP"] if subset_name == "All_Countries" else [subset_name]
    handles = []

    for group in groups:
        handles.append(Line2D([], [], linestyle="none", marker="", label=GDP_LABELS[group]))
        for value, marker_size in zip(levels, marker_sizes):
            handles.append(Line2D(
                [0], [0],
                marker=GDP_MARKERS[group], linestyle="none",
                markerfacecolor="lightgray", markeredgecolor="black",
                markeredgewidth=0.8, markersize=marker_size, label=f"{value:.0f}"
            ))

    ncol = 3 if subset_name == "All_Countries" else 1
    legend = ax.legend(
        handles=handles, ncol=ncol, loc="lower right", bbox_to_anchor=(0.992, 0.018),
        frameon=True, title="GDP group / Vehicles per 1,000 people",
        title_fontproperties={"weight": "bold", "size": 8.6},
        fontsize=7.3, borderpad=0.55, handletextpad=0.45, columnspacing=1.25,
        labelspacing=0.65, handlelength=1.25, handleheight=1.6,
    )
    for idx in ([0, 4, 8] if ncol == 3 else [0]):
        if idx < len(legend.get_texts()):
            legend.get_texts()[idx].set_fontweight("bold")
    legend.get_frame().set_alpha(0.96)

# =============================================================================
# 10. Main figure
# =============================================================================
def plot_mega_panel(df, subset_name, vehicle_reference, target):

    target_col = target["column"]
    target_short = target["short"]
    target_label = target["label"]
    target_title = target["title"]

    required = [
        target_col,
        "Log_GDP",
        "Urbanization_Rate",
        "Log_Vehicle",
        "Motor_Vehicles_Per_1000",
        "Continent",
        "GDP_Group",
    ]

    valid = df.dropna(subset=required).copy()

    min_n = (
        MIN_SAMPLE_SIZE_OVERALL
        if subset_name == "All_Countries"
        else MIN_SAMPLE_SIZE_SUBGROUP
    )

    if len(valid) < min_n:
        print(f"Skipped {target_short} / {subset_name}: N={len(valid)} < {min_n}")
        return None, [], None, []

    # -------------------------------------------------------------------------
    # Data + model
    # -------------------------------------------------------------------------
    y = valid[target_col].to_numpy(dtype=float)
    X = valid[PREDICTOR_COLUMNS].to_numpy(dtype=float)

    x_gdp = X[:, 0]
    x_urban = X[:, 1]

    gam = fit_gam(X, y)
    prediction = gam.predict(X)
    cv_prediction = cross_validated_predictions(X, y)

    metrics = model_metrics(y, prediction, cv_prediction, gam)

    contribution_rows = variable_contribution_by_drop_one(
        X=X,
        y=y,
        metrics=metrics,
        target=target,
        subset_name=subset_name,
    )

    # -------------------------------------------------------------------------
    # Point size = vehicle ownership
    # Point colour = urbanization
    # -------------------------------------------------------------------------
    point_sizes = size_map(
        valid["Motor_Vehicles_Per_1000"],
        reference_values=vehicle_reference,
    )

    urban_norm = mcolors.Normalize(
        vmin=np.nanmin(x_urban),
        vmax=np.nanmax(x_urban),
    )

    urban_sm = cm.ScalarMappable(
        norm=urban_norm,
        cmap=DEVELOPMENT_CMAP,
    )
    urban_sm.set_array([])

    # -------------------------------------------------------------------------
    # Layout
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
        left=0.105, right=0.975, bottom=0.155, top=0.925,
        wspace=0.14, hspace=0.10,
        figure=fig,
    )

    ax_hist_x = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_hist_y = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # -------------------------------------------------------------------------
    # Main scatter
    # -------------------------------------------------------------------------
    for group, marker in GDP_MARKERS.items():
        mask = valid["GDP_Group"].to_numpy() == group

        if mask.any():
            ax_main.scatter(
                x_gdp[mask],
                y[mask],
                c=x_urban[mask],
                cmap=DEVELOPMENT_CMAP,
                norm=urban_norm,
                s=point_sizes[mask],
                marker=marker,
                alpha=0.82,
                edgecolors="white",
                linewidth=0.55,
                zorder=2,
            )

    # -------------------------------------------------------------------------
    # GAM curve
    # -------------------------------------------------------------------------
    curve_x, curve_y, lower, upper = partial_curve(gam, 0, y)

    ax_main.plot(
        curve_x,
        curve_y,
        color="black",
        linewidth=2.6,
        zorder=4,
    )

    ax_main.fill_between(
        curve_x,
        lower,
        upper,
        color="#BDBDBD",
        alpha=0.34,
        zorder=3,
    )

    # -------------------------------------------------------------------------
    # Model statistics
    # -------------------------------------------------------------------------
    ax_main.text(
        0.03, 0.97,
        f"GAM $R^2$={metrics['R2_InSample']:.2f}\n"
        f"CV $R^2$={metrics['CV_R2']:.2f}\n"
        f"$N$={len(valid)}",
        transform=ax_main.transAxes,
        ha="left",
        va="top",
        fontsize=11.5,
        fontweight="bold",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.95,
            pad=2.5,
        ),
    )

    # -------------------------------------------------------------------------
    # Main axes
    # -------------------------------------------------------------------------
    ax_main.set_xlabel(
        "Log(GDP per capita USD)",
        fontsize=12,
        fontweight="bold",
    )

    ax_main.set_ylabel(
        target_label,
        fontsize=12,
        fontweight="bold",
    )

    ax_main.grid(
        True,
        linestyle="--",
        linewidth=0.8,
        alpha=0.35,
        zorder=1,
    )

    ax_main.spines[["top", "right"]].set_visible(False)
    ax_main.tick_params(labelsize=9)

    # -------------------------------------------------------------------------
    # Top histogram — GDP
    # -------------------------------------------------------------------------
    _, bins_x, patches_x = ax_hist_x.hist(
        x_gdp,
        bins=HIST_BINS,
        edgecolor="white",
        linewidth=0.45,
    )

    norm_x = mcolors.Normalize(
        vmin=bins_x.min(),
        vmax=bins_x.max(),
    )

    for value, patch in zip(bins_x, patches_x):
        patch.set_facecolor(GDP_CMAP(norm_x(value)))
        patch.set_alpha(1.00)

    ax_hist_x.set_title(
        "Log(GDP per capita)",
        fontsize=10.5,
        fontweight="bold",
    )

    ax_hist_x.set_ylabel(
        "Country count",
        fontsize=9,
    )

    ax_hist_x.tick_params(labelsize=8.5)
    ax_hist_x.spines[["top", "right"]].set_visible(False)

    # -------------------------------------------------------------------------
    # Right histogram — accessibility
    # -------------------------------------------------------------------------
    _, bins_y, patches_y = ax_hist_y.hist(
        y,
        bins=HIST_BINS,
        orientation="horizontal",
        edgecolor="white",
        linewidth=0.45,
    )

    norm_y = mcolors.Normalize(
        vmin=bins_y.min(),
        vmax=bins_y.max(),
    )

    for value, patch in zip(bins_y, patches_y):
        patch.set_facecolor(SEO_CMAP(norm_y(value)))
        patch.set_alpha(1.00)

    ax_hist_y.set_title(
        target_title.replace(" ", "\n", 1),
        fontsize=9.5,
        fontweight="bold",
    )

    ax_hist_y.set_xlabel(
        "Country count",
        fontsize=8.5,
    )

    ax_hist_y.tick_params(axis="x", labelsize=8)
    ax_hist_y.tick_params(axis="y", left=False, labelleft=False)
    ax_hist_y.spines[["top", "right"]].set_visible(False)

    # -------------------------------------------------------------------------
    # GDP × vehicle legend
    # -------------------------------------------------------------------------
    add_gdp_vehicle_legend(
        ax_main,
        subset_name,
        vehicle_reference,
    )

    # -------------------------------------------------------------------------
    # Urbanization colour bar
    # -------------------------------------------------------------------------
    fig.canvas.draw()
    box = ax_main.get_position()

    cax = fig.add_axes([box.x0, 0.065, box.width, 0.010])

    cbar = fig.colorbar(
        urban_sm,
        cax=cax,
        orientation="horizontal",
    )

    cbar.set_label(
        "Urban population share (%)",
        fontsize=10,
        fontweight="bold",
    )

    cbar.ax.tick_params(labelsize=8.5)

    # -------------------------------------------------------------------------
    # Figure title
    # -------------------------------------------------------------------------
    subset_title = {
        "All_Countries": "All countries",
        "High_GDP": "High-GDP countries",
        "Medium_GDP": "Medium-GDP countries",
        "Low_GDP": "Low-GDP countries",
    }[subset_name]

    fig.suptitle(
        f"Global Driving Factors of {target_title} — {subset_title}",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # -------------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------------
    output_path = os.path.join(
        FIG_DIR,
        f"{target_short}_Accessibility_{TARGET_YEAR}_{subset_name}.svg",
    )

    save_clean_svg(fig, output_path)
    print(f"Saved: {output_path}")

    # -------------------------------------------------------------------------
    # Outputs
    # -------------------------------------------------------------------------
    summary_row = {
        "Target": target_title,
        "Target_Column": target_col,
        "Figure_Name": os.path.basename(output_path),
        "Subset": subset_name,
        **metrics,
        "Median_GDP_per_capita_USD":
            float(np.nanmedian(valid["GDP_per_capita_USD"])),
        "Median_Urbanization_Rate":
            float(np.nanmedian(valid["Urbanization_Rate"])),
        "Median_Vehicles_Per_1000":
            float(np.nanmedian(valid["Motor_Vehicles_Per_1000"])),
    }

    current_terms = term_statistics(gam, subset_name)

    for row in current_terms:
        row["Target"] = target_title
        row["Target_Column"] = target_col

    return summary_row, current_terms, valid, contribution_rows
# =============================================================================
# 11. Export tables
# =============================================================================
def save_dataframe_png(df, title, path, decimals=3):
    if df is None or df.empty:
        print(f"Skipped empty table PNG: {path}")
        return
    display = df.copy()
    for col in display.select_dtypes(include=[np.number]).columns:
        display[col] = display[col].map(lambda x: f"{x:.{decimals}f}" if pd.notna(x) else "")
    fig_height = max(3.8, 0.42 * (len(display) + 3))
    fig, ax = plt.subplots(figsize=(max(13, 1.35 * len(display.columns)), fig_height), dpi=300)
    ax.axis("off")
    table = ax.table(cellText=display.values, colLabels=display.columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.25)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8f2ec")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f7")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def save_contribution_bar_png(contribution_df, path):
    if contribution_df is None or contribution_df.empty:
        print(f"Skipped empty contribution bar chart: {path}")
        return

    plot_df = contribution_df.copy()
    subset_label = plot_df["Subset"].replace({
        "All_Countries": "All", "High_GDP": "High GDP",
        "Medium_GDP": "Middle GDP", "Low_GDP": "Low GDP",
    })
    plot_df["Model"] = plot_df["Target_Short"] + " | " + subset_label
    term_order = ["GDP per capita", "Urbanization", "Vehicle ownership"]

    pivot = (
        plot_df.pivot_table(index="Model", columns="Term_Label", values="Contribution_Percent", aggfunc="mean")
        .reindex(columns=term_order).fillna(0)
    )

    target_order = ["Composite", "High_Intensity", "Medium_Intensity", "Low_Intensity"]
    subset_order = ["All", "High GDP", "Middle GDP", "Low GDP"]
    ordered_index = [f"{t} | {s}" for t in target_order for s in subset_order if f"{t} | {s}" in pivot.index]
    if ordered_index:
        pivot = pivot.loc[ordered_index]

    fig_height = max(5.2, 0.42 * len(pivot) + 1.8)
    fig, ax = plt.subplots(figsize=(11.5, fig_height), dpi=300)
    left = np.zeros(len(pivot))

    for term in term_order:
        values = pivot[term].to_numpy(dtype=float)
        ax.barh(
            pivot.index, values, left=left, label=term,
            color=CONTRIB_COLORS.get(term), edgecolor="white", linewidth=0.6
        )
        for y_pos, value, left_value in zip(range(len(values)), values, left):
            if value >= 8:
                ax.text(left_value + value / 2, y_pos, f"{value:.0f}%",
                        ha="center", va="center", fontsize=7.5,
                        color="white", fontweight="bold")
        left += values

    ax.set_xlim(0, 100)
    ax.set_xlabel("Relative contribution to full-model R² (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("")
    ax.set_title("Variable contribution based on drop-one R² loss", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def save_contribution_summary_png(contribution_df, path):
    if contribution_df is None or contribution_df.empty:
        print(f"Skipped empty contribution table PNG: {path}")
        return
    out = contribution_df[[
        "Target_Short", "Subset", "Term_Label",
        "Contribution_Percent", "CV_Contribution_Percent",
        "R2_Loss", "CV_R2_Loss",
    ]].copy()
    out = out.rename(columns={
        "Target_Short": "Target",
        "Term_Label": "Variable",
        "Contribution_Percent": "Contribution_R2_Percent",
        "CV_Contribution_Percent": "Contribution_CV_R2_Percent",
    })
    save_dataframe_png(out, "Accessibility GAM — Variable Contribution", path, decimals=2)

def save_outputs(summary_rows, term_rows, contribution_rows, model_data_rows, matching_df):
    summary_df = pd.DataFrame(summary_rows)
    term_df = pd.DataFrame(term_rows)
    contribution_df = pd.DataFrame(contribution_rows)
    model_df = pd.concat(model_data_rows, ignore_index=True) if model_data_rows else pd.DataFrame()

    if not term_df.empty:
        ordered = [c for c in ["Target", "Target_Column", "Subset", "Term", "EDF", "P_Value"] if c in term_df.columns]
        term_df = term_df[ordered + [c for c in term_df.columns if c not in ordered]]

    summary_csv = os.path.join(TABLE_DIR, "Analysis_Summary_16plots.csv")
    term_csv = os.path.join(TABLE_DIR, "GAM_Term_Statistics_16plots.csv")
    contribution_csv = os.path.join(TABLE_DIR, "Variable_Contribution_16plots.csv")
    model_csv = os.path.join(TABLE_DIR, "Model_Data_16plots.csv")
    matching_csv = os.path.join(TABLE_DIR, "Country_Matching_Summary.csv")

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    term_df.to_csv(term_csv, index=False, encoding="utf-8-sig")
    contribution_df.to_csv(contribution_csv, index=False, encoding="utf-8-sig")
    model_df.to_csv(model_csv, index=False, encoding="utf-8-sig")
    matching_df.to_csv(matching_csv, index=False, encoding="utf-8-sig")

    save_dataframe_png(summary_df, "Accessibility GAM — Model Summary for 16 Figures",
                       os.path.join(TABLE_DIR, "Analysis_Summary_16plots.png"))
    save_dataframe_png(term_df, "Accessibility GAM — Term Statistics for 16 Figures",
                       os.path.join(TABLE_DIR, "GAM_Term_Statistics_16plots.png"))
    save_contribution_summary_png(contribution_df, os.path.join(TABLE_DIR, "Variable_Contribution_16plots.png"))
    save_contribution_bar_png(contribution_df, os.path.join(TABLE_DIR, "Variable_Contribution_BarChart_16plots.png"))

    for p in [summary_csv, term_csv, contribution_csv, model_csv, matching_csv]:
        print(f"Saved: {p}")

# =============================================================================
# 12. Main workflow
# =============================================================================
def main():
    print("=" * 80)
    print("Sports Accessibility Driving Factors GAM — 16 figures")
    print("=" * 80)

    df, matching_df = load_and_merge()
    base_required = ["Log_GDP", "Urbanization_Rate", "Log_Vehicle", "Motor_Vehicles_Per_1000", "GDP_Group", "Continent"]
    vehicle_reference = df.dropna(subset=base_required)["Motor_Vehicles_Per_1000"].to_numpy()

    summary_rows, term_rows, contribution_rows, model_data_rows = [], [], [], []

    for target in ACCESSIBILITY_TARGETS:
        target_required = base_required + [target["column"]]
        complete = df.dropna(subset=target_required).copy()

        if len(complete) < MIN_SAMPLE_SIZE_OVERALL:
            print(f"Skipped target {target['title']}: N={len(complete)} < {MIN_SAMPLE_SIZE_OVERALL}")
            continue

        subsets = [("All_Countries", complete)]
        if ENABLE_GDP_STRATIFICATION:
            subsets.extend((group, complete[complete["GDP_Group"] == group].copy()) for group in GDP_MARKERS)

        for subset_name, subset_df in subsets:
            summary_row, current_terms, model_data, current_contributions = plot_mega_panel(
                subset_df, subset_name, vehicle_reference, target
            )
            if summary_row is not None:
                summary_rows.append(summary_row)
                term_rows.extend(current_terms)
                contribution_rows.extend(current_contributions)

                data_export = model_data.copy()
                data_export.insert(0, "Analysis_Subset", subset_name)
                data_export.insert(0, "Target_Column", target["column"])
                data_export.insert(0, "Target", target["title"])
                model_data_rows.append(data_export)

    save_outputs(summary_rows, term_rows, contribution_rows, model_data_rows, matching_df)
    print(f"\nCompleted. Expected figures if no subgroup is skipped: {len(ACCESSIBILITY_TARGETS) * 4}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nExecution error: {exc}")
        import traceback
        traceback.print_exc()