# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ============================================================
# 0. Paths
# ============================================================

BASE_DIR = Path("/home/storageSDA1/fyz_zrh/experience_new/result")

GINI_FILES = {
    "Africa": BASE_DIR / "country_gini_Africa_summary_new(no grass).txt",
    "Asia": BASE_DIR / "country_gini_Asia_summary_new(no grass).txt",
    "Central America": BASE_DIR / "country_gini_Central America_summary_new(no grass).txt",
    "Europe": BASE_DIR / "country_gini_Europe_summary_new(no grass).txt",
    "North America": BASE_DIR / "country_gini_North America_summary_new(no grass).txt",
    "Oceania": BASE_DIR / "country_gini_Oceania_summary_new(no grass).txt",
    "South America": BASE_DIR / "country_gini_South America_summary_new(no grass).txt",
}

OUT_DIR = BASE_DIR / "country_gini_global_nature_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG_A = OUT_DIR / "Fig_A_global_gini_by_intensity.png"
OUT_FIG_B = OUT_DIR / "Fig_B_regional_gini_by_intensity.png"
OUT_FIG_C = OUT_DIR / "Fig_C_global_composite_gini.png"
OUT_FIG_D = OUT_DIR / "Fig_D_regional_composite_gini.png"
OUT_TABLE = OUT_DIR / "country_gini_summary_for_paper.xlsx"


# ============================================================
# 1. Plot style
# ============================================================

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 10
mpl.rcParams["axes.linewidth"] = 0.9
mpl.rcParams["xtick.major.width"] = 0.8
mpl.rcParams["ytick.major.width"] = 0.8
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

INTENSITY_ORDER = [
    "Low_Intensity_Sports",
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
]

INTENSITY_LABELS = {
    "Low_Intensity_Sports": "Low-intensity",
    "Medium_Intensity_Sports": "Medium-intensity",
    "High_Intensity_Sports": "High-intensity",
}

REGION_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "Central America",
    "South America",
    "Oceania",
]
# Retain colours for the three intensity classes.
COLORS = {
    "Low_Intensity_Sports": "#4DA3FF",
    "Medium_Intensity_Sports": "#66BB6A",
    "High_Intensity_Sports": "#E45756",
}

MARKERS = {
    "Low_Intensity_Sports": "o",
    "Medium_Intensity_Sports": "s",
    "High_Intensity_Sports": "^",
}

# Seven regional colours for panel D.
REGION_COLORS = {
    "Africa": "#4E79A7",           # blue
    "Asia": "#F28E2B",             # orange
    "Europe": "#59A14F",           # green
    "North America": "#E15759",    # red
    "Central America": "#B07AA1",  # purple
    "South America": "#76B7B2",    # teal
    "Oceania": "#EDC948",          # yellow
}

# Single composite colour for panel C.
COMPOSITE_COLOR = "#8F7CC1"

# Weight composite Gini values using normalized CSEOA PCA weights (high/medium/low).
COMPOSITE_WEIGHTS = {
    "High_Intensity_Sports": 0.337002,
    "Medium_Intensity_Sports": 0.333600,
    "Low_Intensity_Sports": 0.329398,
}


# ============================================================
# 2. Read one regional file
# ============================================================

def read_one_gini_file(region, path):
    if not path.exists():
        print(f"[跳过] 文件不存在: {path}")
        return None

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    required_cols = ["国家", "设施类别", "全国基尼系数"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"{path} 缺少必要列: {missing}")

    df = df[required_cols].copy()
    df["Region"] = region

    df["国家"] = df["国家"].astype(str).str.strip()
    df["设施类别"] = df["设施类别"].astype(str).str.strip()
    df["全国基尼系数"] = pd.to_numeric(df["全国基尼系数"], errors="coerce")

    df = df.dropna(subset=["国家", "设施类别", "全国基尼系数"])

    # Keep the last record for each country-facility combination.
    df = df.drop_duplicates(
        subset=["国家", "设施类别"],
        keep="last"
    )

    return df


# ============================================================
# 3. Merge seven regional files
# ============================================================

all_df = []

for region, path in GINI_FILES.items():
    tmp = read_one_gini_file(region, path)
    if tmp is not None and len(tmp) > 0:
        all_df.append(tmp)

if len(all_df) == 0:
    raise RuntimeError("没有成功读取任何文件，请检查路径。")

df = pd.concat(all_df, ignore_index=True)

# Deduplicate globally to avoid countries appearing in multiple regional files.
df = df.drop_duplicates(
    subset=["国家", "设施类别"],
    keep="last"
)

df = df.rename(columns={
    "国家": "Country",
    "设施类别": "Intensity",
    "全国基尼系数": "Gini"
})

df = df[df["Intensity"].isin(INTENSITY_ORDER)].copy()

df["Intensity"] = pd.Categorical(
    df["Intensity"],
    categories=INTENSITY_ORDER,
    ordered=True
)

df["Region"] = pd.Categorical(
    df["Region"],
    categories=REGION_ORDER,
    ordered=True
)

df = df.sort_values(["Region", "Country", "Intensity"]).reset_index(drop=True)


# ============================================================
# 4. Plotting utilities
# ============================================================

rng = np.random.default_rng(2026)

def style_axis(ax):
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def draw_box_scatter(
    ax,
    vals,
    pos,
    color,
    marker="o",
    box_width=0.55,
    jitter=0.075,
    scatter_size=17,
    scatter_alpha=0.32,
    label=None
):
    """Plot pale observations behind more saturated boxes. Suppress default outlier markers
    and retain clear medians and box outlines.
    """
    vals = np.asarray(
        vals,
        dtype=float
    )

    vals = vals[
        np.isfinite(vals)
    ]

    if len(vals) == 0:
        return

    # Box plot.
    ax.boxplot(
        vals,
        positions=[pos],
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(
            color="#222222",
            linewidth=1.15
        ),
        boxprops=dict(
            facecolor=color,
            edgecolor="#555555",
            linewidth=0.9,
            alpha=0.44
        ),
        whiskerprops=dict(
            color="#555555",
            linewidth=0.85
        ),
        capprops=dict(
            color="#555555",
            linewidth=0.85
        ),
        zorder=1
    )

    # Scatter plot.
    x = rng.normal(
        pos,
        jitter,
        size=len(vals)
    )

    ax.scatter(
        x,
        vals,
        s=scatter_size,
        color=color,
        alpha=scatter_alpha,
        edgecolor="none",
        linewidth=0,
        marker=marker,
        zorder=3,
        label=label
    )

def q25(x):
    return np.nanpercentile(x, 25)


def q75(x):
    return np.nanpercentile(x, 75)


# ============================================================
# 5. Panel A: global Gini distributions by intensity
# ============================================================

fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=300)

positions = np.arange(len(INTENSITY_ORDER))

for i, inten in enumerate(INTENSITY_ORDER):
    vals = df.loc[df["Intensity"] == inten, "Gini"].dropna().values

    draw_box_scatter(
        ax=ax,
        vals=vals,
        pos=i,
        color=COLORS[inten],
        marker="o",
        box_width=0.55,
        jitter=0.075,
        scatter_size=24,
        scatter_alpha=0.38
    )

ax.set_xticks(positions)
ax.set_xticklabels(
    [INTENSITY_LABELS[i] for i in INTENSITY_ORDER],
    rotation=25,
    ha="right"
)

ax.set_ylabel("National Gini coefficient")
ax.set_title(
    "A  Global distribution by sport intensity",
    loc="left",
    fontsize=13,
    fontweight="bold"
)

style_axis(ax)

fig.tight_layout()
fig.savefig(OUT_FIG_A, dpi=600, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 6. Panel B: regional heterogeneity
# ============================================================

fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)

region_positions = np.arange(len(REGION_ORDER))

offsets = {
    "Low_Intensity_Sports": -0.24,
    "Medium_Intensity_Sports": 0.00,
    "High_Intensity_Sports": 0.24,
}

for inten in INTENSITY_ORDER:
    for j, region in enumerate(REGION_ORDER):
        vals = df.loc[
            (df["Region"] == region) &
            (df["Intensity"] == inten),
            "Gini"
        ].dropna().values

        if len(vals) == 0:
            continue

        pos = j + offsets[inten]

        draw_box_scatter(
            ax=ax,
            vals=vals,
            pos=pos,
            color=COLORS[inten],
            marker=MARKERS[inten],
            box_width=0.20,
            jitter=0.028,
            scatter_size=20,
            scatter_alpha=0.40,
            label=INTENSITY_LABELS[inten] if j == 0 else None
        )

ax.set_xticks(region_positions)
ax.set_xticklabels(REGION_ORDER, rotation=35, ha="right")

ax.set_ylabel("National Gini coefficient")
ax.legend(
    frameon=False,
    fontsize=9,
    loc="lower left",
    handletextpad=0.5
)

ax.set_title(
    "B  Regional heterogeneity",
    loc="left",
    fontsize=13,
    fontweight="bold"
)

style_axis(ax)

fig.tight_layout()
fig.savefig(OUT_FIG_B, dpi=600, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 7. Generate country-level composite Gini values
# ============================================================

country_wide = (
    df.pivot_table(
        index=["Country", "Region"],
        columns="Intensity",
        values="Gini",
        aggfunc="mean",
        observed=True
    )
    .reset_index()
)

for inten in INTENSITY_ORDER:
    if inten not in country_wide.columns:
        country_wide[inten] = np.nan

# Calculate the weighted sum.
country_wide["Composite_Gini"] = (
    country_wide["High_Intensity_Sports"] * COMPOSITE_WEIGHTS["High_Intensity_Sports"] +
    country_wide["Medium_Intensity_Sports"] * COMPOSITE_WEIGHTS["Medium_Intensity_Sports"] +
    country_wide["Low_Intensity_Sports"] * COMPOSITE_WEIGHTS["Low_Intensity_Sports"]
)

country_wide["Mean_Gini_3_Intensities"] = country_wide[INTENSITY_ORDER].mean(axis=1)
country_wide["Max_Gini_3_Intensities"] = country_wide[INTENSITY_ORDER].max(axis=1)
country_wide["Min_Gini_3_Intensities"] = country_wide[INTENSITY_ORDER].min(axis=1)
country_wide["Range_Gini_3_Intensities"] = (
    country_wide["Max_Gini_3_Intensities"] -
    country_wide["Min_Gini_3_Intensities"]
)
country_wide["N_available_intensities"] = country_wide[INTENSITY_ORDER].notna().sum(axis=1)

country_wide = country_wide.sort_values(
    "Composite_Gini",
    ascending=False
).reset_index(drop=True)

df_composite = country_wide[["Country", "Region", "Composite_Gini"]].dropna().copy()
df_composite["Region"] = pd.Categorical(
    df_composite["Region"],
    categories=REGION_ORDER,
    ordered=True
)


# ============================================================
# 8. Panel C: global composite Gini distribution
# ============================================================

def plot_global_composite_gini(
    dataframe,
    out_path
):
    """Plot country-level composite Gini values globally using scatter and box plots. Use a
    compact canvas, legible text, no internal title and pale observations behind the box
    for multipanel assembly.
    """
    fig, ax = plt.subplots(
        figsize=(4.00, 3.00),
        dpi=300
    )

    vals = (
        dataframe["Composite_Gini"]
        .dropna()
        .to_numpy(dtype=float)
    )

    draw_box_scatter(
        ax=ax,
        vals=vals,
        pos=0,
        color=COMPOSITE_COLOR,
        marker="o",
        box_width=0.28,
        jitter=0.050,
        scatter_size=17,
        scatter_alpha=0.32
    )

    # --------------------------------------------------------
    # Axes.
    # --------------------------------------------------------
    ax.set_xticks([0])

    ax.set_xticklabels(
        ["Composite"],
        fontsize=10.5
    )

    ax.set_ylabel(
        "Composite Gini coefficient",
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
        pad=4
    )

    ax.tick_params(
        axis="y",
        labelsize=10.0,
        length=3.5,
        width=0.9,
        pad=3
    )

    # --------------------------------------------------------
    # Axis limits and grid.
    # --------------------------------------------------------
    ax.set_ylim(
        0,
        1.03
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.50,
        alpha=0.28
    )

    ax.set_axisbelow(True)

    # --------------------------------------------------------
    # Spines.
    # --------------------------------------------------------
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    # Reduce horizontal whitespace around the box plot.
    ax.set_xlim(
        -0.55,
        0.55
    )

    # --------------------------------------------------------
    # Layout.
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.23,
        right=0.97,
        top=0.97,
        bottom=0.20
    )

    fig.savefig(
        out_path,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"Fig. C 已保存：{out_path}")

plot_global_composite_gini(
    dataframe=df_composite,
    out_path=OUT_FIG_C
)
# ============================================================
# 9. Panel D: regional composite Gini distributions
# ============================================================

def plot_regional_composite_gini(
    dataframe,
    out_path
):
    """Plot country-level composite Gini values across seven regions using scatter and box
    plots. Use legible labels, a compact wide canvas, pale observations and no internal
    title for multipanel assembly.
    """
    fig, ax = plt.subplots(
        figsize=(6.40, 3.00),
        dpi=300
    )

    region_positions = np.arange(
        len(REGION_ORDER)
    )

    for j, region in enumerate(
        REGION_ORDER
    ):
        vals = dataframe.loc[
            dataframe["Region"] == region,
            "Composite_Gini"
        ].dropna().to_numpy(dtype=float)

        if len(vals) == 0:
            continue

        draw_box_scatter(
            ax=ax,
            vals=vals,
            pos=j,
            color=REGION_COLORS[region],
            marker="o",
            box_width=0.42,
            jitter=0.030,
            scatter_size=15,
            scatter_alpha=0.34
        )

    # --------------------------------------------------------
    # Axes.
    # --------------------------------------------------------
    ax.set_xticks(
        region_positions
    )

    ax.set_xticklabels(
        REGION_ORDER,
        rotation=28,
        ha="right",
        rotation_mode="anchor",
        fontsize=9.5
    )

    ax.set_ylabel(
        "Composite Gini coefficient",
        fontsize=11.0,
        labelpad=7
    )

    ax.set_xlabel("")
    ax.set_title("")

    ax.tick_params(
        axis="x",
        labelsize=9.5,
        length=3.2,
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

    # --------------------------------------------------------
    # Axis limits and grid.
    # --------------------------------------------------------
    ax.set_ylim(
        0,
        1.03
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.50,
        alpha=0.28
    )

    ax.set_axisbelow(True)

    # --------------------------------------------------------
    # Spines.
    # --------------------------------------------------------
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    # --------------------------------------------------------
    # Layout.
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        top=0.97,
        bottom=0.30
    )

    fig.savefig(
        out_path,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"Fig. D 已保存：{out_path}")

plot_regional_composite_gini(
    dataframe=df_composite,
    out_path=OUT_FIG_D
)
# ============================================================
# 10. Export manuscript summary statistics
# ============================================================

# 10.1 Global statistics by intensity
global_by_intensity = (
    df.groupby("Intensity", observed=True)
      .agg(
          N_countries=("Country", "nunique"),
          N_records=("Gini", "count"),
          Mean_Gini=("Gini", "mean"),
          Median_Gini=("Gini", "median"),
          SD_Gini=("Gini", "std"),
          Q25_Gini=("Gini", q25),
          Q75_Gini=("Gini", q75),
          Min_Gini=("Gini", "min"),
          Max_Gini=("Gini", "max")
      )
      .reset_index()
)
global_by_intensity["Intensity_Label"] = global_by_intensity["Intensity"].map(INTENSITY_LABELS)

# 10.2 Region-by-intensity statistics
region_by_intensity = (
    df.groupby(["Region", "Intensity"], observed=True)
      .agg(
          N_countries=("Country", "nunique"),
          N_records=("Gini", "count"),
          Mean_Gini=("Gini", "mean"),
          Median_Gini=("Gini", "median"),
          SD_Gini=("Gini", "std"),
          Q25_Gini=("Gini", q25),
          Q75_Gini=("Gini", q75),
          Min_Gini=("Gini", "min"),
          Max_Gini=("Gini", "max")
      )
      .reset_index()
)
region_by_intensity["Intensity_Label"] = region_by_intensity["Intensity"].map(INTENSITY_LABELS)

# 10.3 Regional statistics pooled across intensities
region_overall = (
    df.groupby("Region", observed=True)
      .agg(
          N_countries=("Country", "nunique"),
          N_records=("Gini", "count"),
          Mean_Gini=("Gini", "mean"),
          Median_Gini=("Gini", "median"),
          SD_Gini=("Gini", "std"),
          Q25_Gini=("Gini", q25),
          Q75_Gini=("Gini", q75),
          Min_Gini=("Gini", "min"),
          Max_Gini=("Gini", "max")
      )
      .reset_index()
      .sort_values("Mean_Gini", ascending=False)
)

# 10.4 Country composite rankings
top20_countries = country_wide.head(20).copy()

# 10.5 Highest and lowest countries for each intensity
extreme_countries = []

for inten in INTENSITY_ORDER:
    sub = df[df["Intensity"] == inten].dropna(subset=["Gini"]).copy()

    if len(sub) == 0:
        continue

    max_row = sub.loc[sub["Gini"].idxmax()]
    min_row = sub.loc[sub["Gini"].idxmin()]

    extreme_countries.append({
        "Intensity": inten,
        "Intensity_Label": INTENSITY_LABELS[inten],
        "Type": "Highest",
        "Country": max_row["Country"],
        "Region": max_row["Region"],
        "Gini": max_row["Gini"],
    })

    extreme_countries.append({
        "Intensity": inten,
        "Intensity_Label": INTENSITY_LABELS[inten],
        "Type": "Lowest",
        "Country": min_row["Country"],
        "Region": min_row["Region"],
        "Gini": min_row["Gini"],
    })

extreme_countries = pd.DataFrame(extreme_countries)

# 10.6 Global composite statistics
composite_global = pd.DataFrame([{
    "N_countries": df_composite["Country"].nunique(),
    "N_records": df_composite["Composite_Gini"].count(),
    "Mean_Composite_Gini": df_composite["Composite_Gini"].mean(),
    "Median_Composite_Gini": df_composite["Composite_Gini"].median(),
    "SD_Composite_Gini": df_composite["Composite_Gini"].std(),
    "Q25_Composite_Gini": q25(df_composite["Composite_Gini"]),
    "Q75_Composite_Gini": q75(df_composite["Composite_Gini"]),
    "Min_Composite_Gini": df_composite["Composite_Gini"].min(),
    "Max_Composite_Gini": df_composite["Composite_Gini"].max(),
}])

# 10.7 Regional composite statistics
composite_by_region = (
    df_composite.groupby("Region", observed=True)
    .agg(
        N_countries=("Country", "nunique"),
        N_records=("Composite_Gini", "count"),
        Mean_Composite_Gini=("Composite_Gini", "mean"),
        Median_Composite_Gini=("Composite_Gini", "median"),
        SD_Composite_Gini=("Composite_Gini", "std"),
        Q25_Composite_Gini=("Composite_Gini", q25),
        Q75_Composite_Gini=("Composite_Gini", q75),
        Min_Composite_Gini=("Composite_Gini", "min"),
        Max_Composite_Gini=("Composite_Gini", "max")
    )
    .reset_index()
)

# 10.8 Retain four decimal places
tables = {
    "global_by_intensity": global_by_intensity,
    "region_by_intensity": region_by_intensity,
    "region_overall": region_overall,
    "country_composite_gini": country_wide,
    "top20_highest_countries": top20_countries,
    "extreme_countries": extreme_countries,
    "composite_global": composite_global,
    "composite_by_region": composite_by_region,
}

for _, table in tables.items():
    num_cols = table.select_dtypes(include=[np.number]).columns
    table[num_cols] = table[num_cols].round(4)


# ============================================================
# 11. Export Excel summaries
# ============================================================

with pd.ExcelWriter(OUT_TABLE, engine="openpyxl") as writer:
    global_by_intensity.to_excel(writer, sheet_name="global_by_intensity", index=False)
    region_by_intensity.to_excel(writer, sheet_name="region_by_intensity", index=False)
    region_overall.to_excel(writer, sheet_name="region_overall", index=False)
    country_wide.to_excel(writer, sheet_name="country_composite_gini", index=False)
    top20_countries.to_excel(writer, sheet_name="top20_highest_countries", index=False)
    extreme_countries.to_excel(writer, sheet_name="extreme_countries", index=False)
    composite_global.to_excel(writer, sheet_name="composite_global", index=False)
    composite_by_region.to_excel(writer, sheet_name="composite_by_region", index=False)


# ============================================================
# 12. Print results
# ============================================================

print("\n完成！本次输出四张 PNG 图和一张汇总表。")
print(f"Fig. A: {OUT_FIG_A}")
print(f"Fig. B: {OUT_FIG_B}")
print(f"Fig. C: {OUT_FIG_C}")
print(f"Fig. D: {OUT_FIG_D}")
print(f"汇总表: {OUT_TABLE}")

print("\n全球三种强度统计：")
print(global_by_intensity)

print("\nComposite 全球统计：")
print(composite_global)

print("\nComposite 分地区统计：")
print(composite_by_region[["Region", "N_countries", "Mean_Composite_Gini", "Median_Composite_Gini"]])

print("\nComposite Gini 最高的前10个国家：")
print(
    country_wide[
        ["Country", "Region", "Composite_Gini", "Max_Gini_3_Intensities"]
    ].head(10)
)
