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

OUTPUT_DIR = BASE_DIR / "result/accessibility_colour/global_distribution_map/test/"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AREA_CRS = "EPSG:6933"

INTENSITIES = {
    "Low": {
        "file": "Low_Intensity_Sports.geojson",
        "color": "#4A90E2"
    },
    "Medium": {
        "file": "Medium_Intensity_Sports.geojson",
        "color": "#66BB6A"
    },
    "High": {
        "file": "High_Intensity_Sports.geojson",
        "color": "#E45756"
    }
}

INTENSITY_ORDER = ["Low", "Medium", "High"]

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
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "legend.title_fontsize": 9.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


# ================= 数据处理 =================
def clean_continent_name(name):
    """
    清理大洲文件夹名，例如 Africa(no grass) -> Africa。
    """
    name = str(name)
    name = name.replace("(no grass)", "")
    name = name.replace("_", " ")
    return name.strip()


def calculate_country_areas(boundary_path):
    print("1/4 正在加载并计算国家面积...")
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
    print("2/4 正在统计各国不同强度设施面积...")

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
    print("3/4 正在构建国家层面的面积占比表...")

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
    print(f"已保存国家长表: {out_long}")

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
    print(f"已保存国家宽表: {out_wide}")

    return merged, wide


# ================= 表格：图1统计信息 =================
def export_country_distribution_summary(long_df):
    """
    输出图1需要写进论文/图注的统计信息：
    mean, median, q1, q3, min, max, p95, p99 等。
    """
    plot_df = long_df[long_df["ratio_pct"] > 0].copy()

    rows = []
    for intensity in INTENSITY_ORDER:
        sub = plot_df.loc[plot_df["Intensity"] == intensity, "ratio_pct"].values
        sub = sub[np.isfinite(sub) & (sub > 0)]

        if len(sub) == 0:
            rows.append({
                "Intensity": intensity,
                "n_countries_positive": 0,
                "mean_pct": np.nan,
                "median_pct": np.nan,
                "q1_pct": np.nan,
                "q3_pct": np.nan,
                "min_pct": np.nan,
                "max_pct": np.nan,
                "p95_pct": np.nan,
                "p99_pct": np.nan
            })
            continue

        rows.append({
            "Intensity": intensity,
            "n_countries_positive": len(sub),
            "mean_pct": np.mean(sub),
            "median_pct": np.median(sub),
            "q1_pct": np.percentile(sub, 25),
            "q3_pct": np.percentile(sub, 75),
            "min_pct": np.min(sub),
            "max_pct": np.max(sub),
            "p95_pct": np.percentile(sub, 95),
            "p99_pct": np.percentile(sub, 99)
        })

    summary = pd.DataFrame(rows)

    out_csv = OUTPUT_DIR / "Stat_A_country_distribution_summary.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"已保存图1统计信息表: {out_csv}")

    return summary


# ================= 图 A：国家分布 =================
def plot_country_distribution(long_df):
    """
    国家层面的运动设施面积占比分布：
    Low、Medium、High 三种强度的散点 + 箱型图。

    针对 Extended Data 多面板图进行优化：
    - 缩小源画布，增大字体相对比例；
    - 不显示图内标题；
    - 刻度和纵轴标题在组合缩放后仍保持清晰；
    - 不使用 bbox_inches='tight'，避免导出尺寸不统一。
    """
    print("4/4 绘制统计图 A：国家面积占比分布...")

    plot_df = long_df[
        long_df["ratio_pct"] > 0
    ].copy()

    fig, ax = plt.subplots(
        figsize=(4.25, 2.85),
        dpi=300
    )

    rng = np.random.default_rng(2026)
    positions = np.arange(
        len(INTENSITY_ORDER)
    )

    data_list = []

    for i, intensity in enumerate(
        INTENSITY_ORDER
    ):
        sub = plot_df.loc[
            plot_df["Intensity"] == intensity,
            "ratio_pct"
        ].to_numpy(dtype=float)

        sub = sub[
            np.isfinite(sub)
            & (sub > 0)
        ]

        data_list.append(sub)

        jitter = rng.normal(
            0,
            0.050,
            len(sub)
        )

        ax.scatter(
            np.full(
                len(sub),
                positions[i]
            ) + jitter,
            sub,
            s=10,
            alpha=0.32,
            color=INTENSITIES[intensity]["color"],
            edgecolor="none",
            zorder=2
        )

    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        zorder=3
    )

    for patch, intensity in zip(
        bp["boxes"],
        INTENSITY_ORDER
    ):
        patch.set_facecolor(
            INTENSITIES[intensity]["color"]
        )
        patch.set_alpha(0.48)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.9)

    for item in bp["medians"]:
        item.set_color("#111111")
        item.set_linewidth(1.25)

    for item in (
        bp["whiskers"]
        + bp["caps"]
    ):
        item.set_color("#444444")
        item.set_linewidth(0.85)

    ax.set_yscale("log")

    ax.set_xticks(positions)

    ax.set_xticklabels(
        INTENSITY_ORDER,
        fontsize=10.5
    )

    ax.set_ylabel(
        "Sports facility area ratio (%)",
        fontsize=11.5,
        labelpad=7
    )

    ax.set_xlabel("")
    ax.set_title("")

    ax.tick_params(
        axis="x",
        labelsize=10.5,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=10.0,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.grid(
        axis="y",
        which="major",
        linestyle="--",
        linewidth=0.55,
        alpha=0.30
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.subplots_adjust(
        left=0.20,
        right=0.985,
        top=0.97,
        bottom=0.20
    )

    out_png = (
        OUTPUT_DIR
        / "Stat_A_country_distribution_facility_area_ratio_no_title.png"
    )

    out_pdf = (
        OUTPUT_DIR
        / "Stat_A_country_distribution_facility_area_ratio_no_title.pdf"
    )

    fig.savefig(
        out_png,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        out_pdf,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"已保存: {out_png}")
    print(f"已保存: {out_pdf}")


# ================= 图 B：大洲 profile 折线图 =================
def plot_continent_profile(long_df):
    """
    各洲 Low、Medium、High 三种强度的
    面积加权运动设施面积占比折线图。

    针对多面板组合图优化：
    - 提高刻度、轴标题和图例字号；
    - 缩小画布以提高字体相对比例；
    - 图例放在图内右上角；
    - 不设置图内标题。
    """
    print(
        "绘制统计图 B："
        "大洲面积加权 profile line chart..."
    )

    summary = (
        long_df
        .groupby(
            ["Continent", "Intensity"],
            as_index=False
        )
        .agg({
            "facility_area_m2": "sum",
            "country_area_m2": "sum",
            "gaul0_name": "nunique"
        })
        .rename(
            columns={
                "gaul0_name": "n_countries"
            }
        )
    )

    summary[
        "area_weighted_ratio_pct"
    ] = (
        summary["facility_area_m2"]
        / summary["country_area_m2"]
        * 100
    )

    out_csv = (
        OUTPUT_DIR
        / "sports_facility_area_ratio_continent_profile.csv"
    )

    summary.to_csv(
        out_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"已保存大洲汇总表: {out_csv}"
    )

    wide = summary.pivot_table(
        index="Continent",
        columns="Intensity",
        values="area_weighted_ratio_pct",
        aggfunc="first"
    )

    for col in INTENSITY_ORDER:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = (
        wide[INTENSITY_ORDER]
        .dropna(how="all")
    )

    wide = wide[
        (
            wide[INTENSITY_ORDER]
            > 0
        ).any(axis=1)
    ].copy()

    fig, ax = plt.subplots(
        figsize=(4.25, 2.85),
        dpi=300
    )

    x = np.arange(
        len(INTENSITY_ORDER)
    )

    for continent, row in wide.iterrows():
        y = (
        row[INTENSITY_ORDER]
        .to_numpy(dtype=float, copy=True)
    )

        y[y <= 0] = np.nan

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=1.55,
            markersize=4.4,
            alpha=0.90,
            label=continent
        )

    ax.set_yscale("log")

    ax.set_xticks(x)

    ax.set_xticklabels(
        INTENSITY_ORDER,
        fontsize=10.5
    )

    ax.set_ylabel(
        "Area-weighted facility\narea ratio (%)",
        fontsize=10.8,
        labelpad=6,
        linespacing=0.92
    )

    ax.set_xlabel("")
    ax.set_title("")

    ax.tick_params(
        axis="x",
        labelsize=10.5,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=9.8,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.grid(
        axis="y",
        which="major",
        linestyle="--",
        linewidth=0.55,
        alpha=0.30
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    leg = ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.00, 1.00),
    frameon=True,
    framealpha=0.92,
    facecolor="white",
    edgecolor="none",
    title="Continent",
    fontsize=8.0,
    title_fontsize=8.5,
    handlelength=1.25,
    handletextpad=0.35,
    borderpad=0.30,
    labelspacing=0.22,
    columnspacing=0.5
)

    fig.subplots_adjust(
        left=0.23,
        right=0.78,
        top=0.97,
        bottom=0.20
    )

    for text in leg.get_texts():
        text.set_alpha(0.92)

    fig.subplots_adjust(
        left=0.23,
        right=0.985,
        top=0.97,
        bottom=0.20
    )

    out_png = (
        OUTPUT_DIR
        / "Stat_B_continent_profile_facility_area_ratio_no_title.png"
    )

    out_pdf = (
        OUTPUT_DIR
        / "Stat_B_continent_profile_facility_area_ratio_no_title.pdf"
    )

    fig.savefig(
        out_png,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        out_pdf,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"已保存: {out_png}")
    print(f"已保存: {out_pdf}")


# ================= 主程序 =================
def main():
    for p in [CLASSIFICATION_DIR, BOUNDARY_GPKG]:
        if not p.exists():
            raise FileNotFoundError(p)

    world = calculate_country_areas(BOUNDARY_GPKG)
    valid_country_names = set(world["gaul0_name"].unique())

    facility_df = process_facility_areas(CLASSIFICATION_DIR, valid_country_names)
    long_df, wide_df = build_country_ratio_table(world, facility_df)

    # 输出图1统计信息表，包括 median
    export_country_distribution_summary(long_df)

    # 图1：去标题、去 median 文字
    plot_country_distribution(long_df)

    # 图2：去标题、图例放图内右上角
    plot_continent_profile(long_df)

    print("\n全部完成！输出目录：")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()