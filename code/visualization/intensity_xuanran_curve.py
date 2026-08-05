import os
from pathlib import Path

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import box
import numpy as np


# ================= 配置区域 =================
BASE_DIR = Path("/home/storageSDA1/fyz_zrh/experience_new")
CLASSIFICATION_DIR = BASE_DIR / "classification(no grass)"
BOUNDARY_GPKG = BASE_DIR / "data/global_country_boundaries1.gpkg"

# 直接输出到原文件夹，覆盖原来的图和文件
OUTPUT_DIR = BASE_DIR / "result/ratio_maps/statistics_exceedance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AREA_CRS = "EPSG:6933"

INTENSITIES = {
    "Low": {
        "file": "Low_Intensity_Sports.geojson",
        "color": "#66BB6A"
    },
    "Medium": {
        "file": "Medium_Intensity_Sports.geojson",
        "color": "#4A90E2"
    },
    "High": {
        "file": "High_Intensity_Sports.geojson",
        "color": "#E45756"
    }
}

INTENSITY_ORDER = ["Low", "Medium", "High"]

# 平滑参数
SMOOTH_N_DENSE = 700
SMOOTH_WINDOW = 25

NAME_MAPPING = {
    "Bolivia": "Bolivia (Plurinational State of)",
    "Bosnia_Herzegovina": "Bosnia and Herzegovina",
    "Burkina_Faso": "Burkina Faso",
    "Cape_Verde": "Cabo Verde",
    "Central_African_Republic": "Central African Republic",
    "Comores": "Comoros",
    "Congo_Brazzaville": "Congo",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo",
    "Cook_Islands": "Cook Islands",
    "Costa_Rica": "Costa Rica",
    "Czech_Republic": "Czechia",
    "East_Timor": "Timor-Leste",
    "El_Salvador": "El Salvador",
    "Equatorial_Guinea": "Equatorial Guinea",
    "Faroe_Islands": "Faroe Islands",
    "Germany_Latest": "Germany",
    "Guinea_Bissau": "Guinea-Bissau",
    "Ile_De_Clipperton": "Clipperton Island",
    "Iran": "Iran (Islamic Republic Of)",
    "Isle_Of_Man": "Isle of Man",
    "Ivory_Coast": "Côte d'Ivoire",
    "Laos": "Lao People's Democratic Republic",
    "Macedonia": "North Macedonia",
    "Marshall_Islands": "Marshall Islands",
    "Micronesia": "Micronesia (Federated States of)",
    "Moldova": "Republic of Moldova",
    "Netherlands": "Netherlands (Kingdom of the)",
    "New_Caledonia": "New Caledonia",
    "New_Zealand": "New Zealand",
    "North_Korea": "Democratic People's Republic of Korea",
    "Papua_New_Guinea": "Papua New Guinea",
    "Pitcairn_Islands": "Pitcairn",
    "Polynesie_Francaise": "French Polynesia",
    "Russia": "Russian Federation",
    "Sao_Tome_And_Principe": "Sao Tome And Principe",
    "Sierra_Leone": "Sierra Leone",
    "Solomon_Islands": "Solomon Islands",
    "South_Africa": "South Africa",
    "South_Korea": "Republic Of Korea",
    "South_Sudan": "South Sudan",
    "Sri_Lanka": "Sri Lanka",
    "Syria": "Syrian Arab Republic",
    "Taiwan": "Taiwan Province of China",
    "Tanzania": "United Republic of Tanzania",
    "Turkey": "Türkiye",
    "United_Kingdom": "United Kingdom of Great Britain and Northern Ireland",
    "Us": "United States of America",
    "Venezuela": "Venezuela (Bolivarian Republic Of)",
    "Vietnam": "Viet Nam",
    "Swaziland": "Eswatini",
    "Wallis_Et_Futuna": "Wallis and Futuna Islands",
    "Saint_Helena_Ascension_And_Tristan_Da_Cunha": "Saint Helena",
    "American_Oceania": "American Samoa",
    "Azores": "Portugal",
    "Canary_Islands": "Spain",
    "Senegal_And_Gambia": "Senegal",
    "Malaysia_Singapore_Brunei": "Malaysia",
    "Israel_And_Palestine": "Israel",
    "Haiti_And_Domrep": "Haiti",
    "Ireland_And_Northern_Ireland": "Ireland",
    "Guernsey_Jersey": "Guernsey",
    "Gcc_States": "Saudi Arabia",
}


# ================= 全局美化 =================
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


# ================= 工具函数 =================
def clean_continent_name(name):
    name = str(name)
    name = name.replace("(no grass)", "")
    name = name.replace("_", " ")
    return name.strip()


def calculate_country_areas(boundary_path):
    print("1/5 正在加载并计算国家面积...")
    world = gpd.read_file(boundary_path)
    world["geometry"] = world.geometry.make_valid()
    world = world.clip(box(-179.999, -89.999, 179.999, 89.999))
    world["country_area_m2"] = world.to_crs(AREA_CRS).geometry.area

    world_dissolved = (
        world
        .dissolve(by="gaul0_name", aggfunc={"country_area_m2": "sum"})
        .reset_index()
    )

    return world_dissolved[["gaul0_name", "country_area_m2", "geometry"]]


def process_facility_areas(classification_dir, valid_countries):
    print("2/5 正在统计各国不同强度设施面积...")

    records = []

    if not classification_dir.exists():
        raise FileNotFoundError(f"找不到文件夹: {classification_dir}")

    for continent_dir in classification_dir.iterdir():
        if not continent_dir.is_dir():
            continue

        continent_name = clean_continent_name(continent_dir.name)

        for country_dir in continent_dir.iterdir():
            if not country_dir.is_dir():
                continue

            raw_name = country_dir.name
            mapped_name = NAME_MAPPING.get(raw_name, raw_name)

            if mapped_name not in valid_countries:
                continue

            for intensity, config in INTENSITIES.items():
                geojson_path = country_dir / config["file"]
                facility_area_m2 = 0.0

                if geojson_path.exists():
                    try:
                        gdf = gpd.read_file(geojson_path)
                        if not gdf.empty:
                            facility_area_m2 = gdf.to_crs(AREA_CRS).geometry.area.sum()
                    except Exception as e:
                        print(f"读取失败: {geojson_path} | {e}")
                        facility_area_m2 = 0.0

                records.append({
                    "Continent": continent_name,
                    "gaul0_name": mapped_name,
                    "Intensity": intensity,
                    "facility_area_m2": facility_area_m2
                })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("没有读取到任何设施面积数据，请检查 classification(no grass) 路径和 geojson 文件。")

    df = (
        df
        .groupby(["Continent", "gaul0_name", "Intensity"], as_index=False)
        .agg({"facility_area_m2": "sum"})
    )

    return df


def build_country_ratio_table(world, facility_df):
    print("3/5 正在构建国家层面的面积占比表...")

    country_area = world[["gaul0_name", "country_area_m2"]].copy()

    merged = facility_df.merge(country_area, on="gaul0_name", how="left")
    merged = merged.dropna(subset=["country_area_m2"]).copy()

    merged["ratio_pct"] = (
        merged["facility_area_m2"] / merged["country_area_m2"] * 100
    )

    merged["ratio_pct"] = merged["ratio_pct"].replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["ratio_pct"]).copy()

    out_long = OUTPUT_DIR / "sports_facility_area_ratio_country_long.csv"
    merged.to_csv(out_long, index=False, encoding="utf-8-sig")
    print(f"已覆盖国家长表: {out_long}")

    wide = merged.pivot_table(
        index=["Continent", "gaul0_name", "country_area_m2"],
        columns="Intensity",
        values=["facility_area_m2", "ratio_pct"],
        aggfunc="sum"
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    out_wide = OUTPUT_DIR / "sports_facility_area_ratio_country_wide.csv"
    wide.to_csv(out_wide, index=False, encoding="utf-8-sig")
    print(f"已覆盖国家宽表: {out_wide}")

    return merged, wide


def export_summary_table(long_df):
    print("4/5 输出统计汇总表...")

    rows = []
    for intensity in INTENSITY_ORDER:
        sub = long_df.loc[long_df["Intensity"] == intensity, "ratio_pct"].values
        sub = sub[np.isfinite(sub)]
        positive = sub[sub > 0]

        rows.append({
            "Intensity": intensity,
            "n_total": len(sub),
            "n_positive": len(positive),
            "share_positive_pct": 100 * len(positive) / len(sub) if len(sub) > 0 else np.nan,
            "mean_pct_all": np.mean(sub) if len(sub) > 0 else np.nan,
            "median_pct_all": np.median(sub) if len(sub) > 0 else np.nan,
            "mean_pct_positive": np.mean(positive) if len(positive) > 0 else np.nan,
            "median_pct_positive": np.median(positive) if len(positive) > 0 else np.nan,
            "q1_pct_positive": np.percentile(positive, 25) if len(positive) > 0 else np.nan,
            "q3_pct_positive": np.percentile(positive, 75) if len(positive) > 0 else np.nan,
            "p90_pct_positive": np.percentile(positive, 90) if len(positive) > 0 else np.nan,
            "p95_pct_positive": np.percentile(positive, 95) if len(positive) > 0 else np.nan,
            "p99_pct_positive": np.percentile(positive, 99) if len(positive) > 0 else np.nan,
            "max_pct_positive": np.max(positive) if len(positive) > 0 else np.nan
        })

    summary = pd.DataFrame(rows)

    out_csv = OUTPUT_DIR / "exceedance_curve_summary_table.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"已覆盖汇总表: {out_csv}")


def build_exceedance_table(long_df, n_thresholds=260):
    print("5/5 计算原始超越曲线数据...")

    all_positive = long_df.loc[long_df["ratio_pct"] > 0, "ratio_pct"].values
    all_positive = all_positive[np.isfinite(all_positive)]

    if len(all_positive) == 0:
        raise ValueError("所有国家的 ratio_pct 都 <= 0，无法绘制超越曲线。")

    xmin = np.min(all_positive)
    xmax = np.max(all_positive)

    thresholds = np.logspace(np.log10(xmin), np.log10(xmax), n_thresholds)

    rows = []

    for intensity in INTENSITY_ORDER:
        sub = long_df.loc[long_df["Intensity"] == intensity, "ratio_pct"].values
        sub = sub[np.isfinite(sub)]

        if len(sub) == 0:
            continue

        for th in thresholds:
            exceed_pct = 100.0 * np.mean(sub > th)

            rows.append({
                "Intensity": intensity,
                "threshold_pct": th,
                "exceedance_pct": exceed_pct,
                "n_countries": len(sub)
            })

    ex_df = pd.DataFrame(rows)

    out_csv = OUTPUT_DIR / "exceedance_curve_data.csv"
    ex_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"已覆盖原始超越曲线数据: {out_csv}")

    return ex_df


def smooth_exceedance_curve(x, y, n_dense=700, window=25):
    """
    显示层平滑：
    1. 在 log10(x) 空间插值；
    2. 对 y 做 rolling mean；
    3. 强制单调递减；
    4. 限制在 0–100。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x = x[mask]
    y = y[mask]

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    x_unique, idx = np.unique(x, return_index=True)
    y_unique = y[idx]

    x_log = np.log10(x_unique)
    x_log_dense = np.linspace(x_log.min(), x_log.max(), n_dense)
    x_dense = 10 ** x_log_dense

    y_dense = np.interp(x_log_dense, x_log, y_unique)

    y_smooth = (
        pd.Series(y_dense)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .values
    )

    # 超越曲线理论上应单调递减
    y_smooth = np.maximum.accumulate(y_smooth[::-1])[::-1]
    y_smooth = np.clip(y_smooth, 0, 100)

    return x_dense, y_smooth


def build_smoothed_exceedance_table(ex_df):
    rows = []

    for intensity in INTENSITY_ORDER:
        sub = ex_df[ex_df["Intensity"] == intensity].copy()

        if sub.empty:
            continue

        x_smooth, y_smooth = smooth_exceedance_curve(
            sub["threshold_pct"].values,
            sub["exceedance_pct"].values,
            n_dense=SMOOTH_N_DENSE,
            window=SMOOTH_WINDOW
        )

        for x, y in zip(x_smooth, y_smooth):
            rows.append({
                "Intensity": intensity,
                "threshold_pct": x,
                "exceedance_pct_smooth": y
            })

    smooth_df = pd.DataFrame(rows)

    out_csv = OUTPUT_DIR / "exceedance_curve_smoothed_data.csv"
    smooth_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"已覆盖平滑超越曲线数据: {out_csv}")

    return smooth_df


def plot_exceedance_curve_smooth(smooth_df):
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=300)

    for intensity in INTENSITY_ORDER:
        sub = smooth_df[smooth_df["Intensity"] == intensity].copy()

        if sub.empty:
            continue

        ax.plot(
            sub["threshold_pct"].values,
            sub["exceedance_pct_smooth"].values,
            linewidth=2.2,
            color=INTENSITIES[intensity]["color"],
            label=f"{intensity}-intensity"
        )

    ax.set_xscale("log")
    ax.set_xlim(smooth_df["threshold_pct"].min(), smooth_df["threshold_pct"].max())
    ax.set_ylim(0, 100)

    ax.set_xlabel("Sports facility area ratio (%)")
    ax.set_ylabel("Countries exceeding threshold (%)")

    ax.grid(axis="both", which="major", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper right",
        frameon=False
    )

    plt.tight_layout()

    out_png = OUTPUT_DIR / "Stat_D_exceedance_curve_facility_area_ratio.png"
    out_pdf = OUTPUT_DIR / "Stat_D_exceedance_curve_facility_area_ratio.pdf"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"已覆盖图片: {out_png}")
    print(f"已覆盖图片: {out_pdf}")


def main():
    for p in [CLASSIFICATION_DIR, BOUNDARY_GPKG]:
        if not p.exists():
            raise FileNotFoundError(p)

    world = calculate_country_areas(BOUNDARY_GPKG)
    valid_country_names = set(world["gaul0_name"].unique())

    facility_df = process_facility_areas(CLASSIFICATION_DIR, valid_country_names)
    long_df, wide_df = build_country_ratio_table(world, facility_df)

    export_summary_table(long_df)

    ex_df = build_exceedance_table(long_df, n_thresholds=260)
    smooth_df = build_smoothed_exceedance_table(ex_df)

    plot_exceedance_curve_smooth(smooth_df)

    print("\n全部完成！文件已输出并覆盖到：")
    print(OUTPUT_DIR)
    print(f"\n平滑参数：SMOOTH_N_DENSE={SMOOTH_N_DENSE}, SMOOTH_WINDOW={SMOOTH_WINDOW}")


if __name__ == "__main__":
    main()