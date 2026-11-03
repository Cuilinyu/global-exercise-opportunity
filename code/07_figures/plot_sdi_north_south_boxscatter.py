# -*- coding: utf-8 -*-

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths
# ============================================================

INPUT_CSV = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/"
    "FigD_National_Weighted_Deviation.csv"
)

GDP_CSV = Path(
    "/mnt/orico2/fyz_zrh/experience_new/data/economy_data/"
    "GDP 数据(OSM).csv"
)

OUTPUT_DIR = INPUT_CSV.parent / "north_south_SDI_GDP2022"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. GDP threshold
# ============================================================

GDP_YEAR = "2022"
GDP_THRESHOLD = 13845.0

# North: GDP per capita > 13,845 USD
# South: GDP per capita <= 13,845 USD


# ============================================================
# 3. SDI PCA weights
# ============================================================

PCA_WEIGHTS = {
    "High_Intensity_Sports": 0.338806,
    "Medium_Intensity_Sports": 0.334024,
    "Low_Intensity_Sports": 0.327170,
}

INTENSITIES = list(PCA_WEIGHTS.keys())


# ============================================================
# 4. Figure settings
# ============================================================

NORTH_COLOR = "#D73027"
SOUTH_COLOR = "#2C5BD7"

INSET_FIGSIZE = (1.02, 1.28)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "Liberation Sans",
        "DejaVu Sans"
    ],
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.2,

    "axes.linewidth": 0.65,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,

    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


# ============================================================
# 5. Country-name matching
# ============================================================

def normalize_country_name(x):
    """
    Normalize country names for matching between SDI and WDI GDP tables.
    """
    if pd.isna(x):
        return np.nan

    x = str(x).strip()
    x = x.replace("_", " ")
    x = x.replace("-", " ")
    x = re.sub(r"\s+", " ", x)

    return x.lower()


# Common name differences between project files and World Bank WDI
COUNTRY_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "united states of america": "united states",

    "south korea": "korea, rep.",
    "korea south": "korea, rep.",
    "republic of korea": "korea, rep.",

    "north korea": "korea, dem. people's rep.",
    "democratic people's republic of korea":
        "korea, dem. people's rep.",

    "russia": "russian federation",

    "iran": "iran, islamic rep.",
    "iran islamic republic of": "iran, islamic rep.",

    "egypt": "egypt, arab rep.",

    "venezuela": "venezuela, rb",

    "bolivia": "bolivia",

    "laos": "lao pdr",
    "lao people's democratic republic": "lao pdr",

    "vietnam": "viet nam",

    "syria": "syrian arab republic",

    "slovakia": "slovak republic",

    "brunei": "brunei darussalam",

    "cape verde": "cabo verde",

    "ivory coast": "cote d'ivoire",
    "cote d ivoire": "cote d'ivoire",

    "congo": "congo, rep.",
    "republic of the congo": "congo, rep.",

    "democratic republic of the congo":
        "congo, dem. rep.",
    "dr congo": "congo, dem. rep.",

    "gambia": "gambia, the",

    "bahamas": "bahamas, the",

    "yemen": "yemen, rep.",

    "kyrgyzstan": "kyrgyz republic",

    "micronesia": "micronesia, fed. sts.",

    "hong kong": "hong kong sar, china",
    "hong kong sar": "hong kong sar, china",

    "macao": "macao sar, china",
    "macau": "macao sar, china",

    "taiwan": "taiwan, china",

    "turkiye": "turkiye",
    "turkey": "turkiye",
}


def apply_alias(name):
    name = normalize_country_name(name)

    if pd.isna(name):
        return name

    return COUNTRY_ALIASES.get(name, name)


# ============================================================
# 6. Plot helper
# ============================================================

def q95_normalize(series):
    """
    Display-only scaling to 0-1.
    Divide by 95th percentile and cap at 1.
    """
    s = pd.to_numeric(series, errors="coerce")

    q95 = s.quantile(0.95)

    if not np.isfinite(q95) or q95 <= 0:
        raise ValueError(
            "95th percentile is invalid; cannot normalize."
        )

    return (s / q95).clip(lower=0, upper=1)


def draw_boxplot(ax, north_values, south_values):

    common = dict(
        vert=True,
        widths=0.52,
        whis=1.5,
        patch_artist=True,
        showfliers=False,

        medianprops=dict(
            color="black",
            linewidth=0.85
        ),

        whiskerprops=dict(
            color="black",
            linewidth=0.65
        ),

        capprops=dict(
            color="black",
            linewidth=0.65
        ),
    )

    ax.boxplot(
        [north_values],
        positions=[1],
        boxprops=dict(
            facecolor=NORTH_COLOR,
            edgecolor="black",
            linewidth=0.65
        ),
        **common
    )

    ax.boxplot(
        [south_values],
        positions=[2],
        boxprops=dict(
            facecolor=SOUTH_COLOR,
            edgecolor="black",
            linewidth=0.65
        ),
        **common
    )


def format_axis(ax):

    ax.set_ylim(-0.025, 1.025)

    ax.set_yticks([
        0,
        0.5,
        1.0
    ])

    ax.set_yticklabels([
        "0",
        "0.5",
        "1.0"
    ])

    ax.set_ylabel(
        "Spatial deviation index",
        labelpad=2.2
    )

    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        "N",
        "S"
    ])

    ax.tick_params(
        axis="x",
        pad=1.6
    )

    ax.tick_params(
        axis="y",
        pad=1.4
    )

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color("black")


def save_boxplot(df, value_col, filename):

    north = (
        df.loc[
            df["NS"] == "N",
            value_col
        ]
        .dropna()
        .to_numpy(dtype=float)
    )

    south = (
        df.loc[
            df["NS"] == "S",
            value_col
        ]
        .dropna()
        .to_numpy(dtype=float)
    )

    print(
        f"{filename}: "
        f"North n={len(north)}, "
        f"South n={len(south)}"
    )

    fig, ax = plt.subplots(
        figsize=INSET_FIGSIZE
    )

    draw_boxplot(
        ax,
        north,
        south
    )

    format_axis(ax)

    fig.subplots_adjust(
        left=0.34,
        right=0.965,
        bottom=0.19,
        top=0.97
    )

    out = OUTPUT_DIR / filename

    fig.savefig(
        out,
        format="svg",
        transparent=True
    )

    plt.close(fig)

    print(f"Saved: {out}")


# ============================================================
# 7. Read SDI table
# ============================================================

df = pd.read_csv(INPUT_CSV)

required = {
    "Continent",
    "Country",
    "Intensity",
    "Spatial_Category",
    "Deviation_Index",
    "Zone_Population"
}

missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing SDI columns: {sorted(missing)}"
    )

df["Deviation_Index"] = pd.to_numeric(
    df["Deviation_Index"],
    errors="coerce"
)

df["Zone_Population"] = pd.to_numeric(
    df["Zone_Population"],
    errors="coerce"
)

df = df[
    df["Intensity"].isin(INTENSITIES)
].copy()

df = df.dropna(
    subset=[
        "Country",
        "Continent",
        "Intensity",
        "Deviation_Index",
        "Zone_Population"
    ]
)

df = df[
    df["Zone_Population"] > 0
].copy()


# ============================================================
# 8. Population-weighted national SDI
# ============================================================

df["Weighted_SDI"] = (
    df["Deviation_Index"]
    * df["Zone_Population"]
)

national = (
    df.groupby(
        [
            "Country",
            "Continent",
            "Intensity"
        ],
        as_index=False
    )
    .agg(
        Weighted_SDI_sum=(
            "Weighted_SDI",
            "sum"
        ),

        Population_sum=(
            "Zone_Population",
            "sum"
        )
    )
)

national["National_SDI"] = (
    national["Weighted_SDI_sum"]
    /
    national["Population_sum"]
)


# ============================================================
# 9. Convert H / M / L into columns
# ============================================================

wide = (
    national.pivot_table(
        index=[
            "Country",
            "Continent"
        ],
        columns="Intensity",
        values="National_SDI",
        aggfunc="mean"
    )
    .reset_index()
)

for intensity in INTENSITIES:

    if intensity not in wide.columns:
        raise ValueError(
            f"Missing intensity: {intensity}"
        )


# ============================================================
# 10. Composite SDI
# ============================================================

wide["Composite_SDI"] = (
      PCA_WEIGHTS["High_Intensity_Sports"]
      * wide["High_Intensity_Sports"]

    + PCA_WEIGHTS["Medium_Intensity_Sports"]
      * wide["Medium_Intensity_Sports"]

    + PCA_WEIGHTS["Low_Intensity_Sports"]
      * wide["Low_Intensity_Sports"]
)


# ============================================================
# 11. Read 2022 GDP per capita
# ============================================================

# The WDI file has four metadata/header lines before the real header.
gdp = pd.read_csv(
    GDP_CSV,
    skiprows=4
)

required_gdp = {
    "Country Name",
    "Country Code",
    GDP_YEAR
}

missing_gdp = required_gdp - set(gdp.columns)

if missing_gdp:
    raise ValueError(
        f"Missing GDP columns: {sorted(missing_gdp)}"
    )

gdp = gdp[
    [
        "Country Name",
        "Country Code",
        GDP_YEAR
    ]
].copy()

gdp = gdp.rename(
    columns={
        "Country Name": "GDP_Country",
        GDP_YEAR: "GDP_2022"
    }
)

gdp["GDP_2022"] = pd.to_numeric(
    gdp["GDP_2022"],
    errors="coerce"
)

# Remove aggregate regions and observations without names/GDP
gdp = gdp.dropna(
    subset=[
        "GDP_Country",
        "GDP_2022"
    ]
).copy()

gdp["Country_key"] = (
    gdp["GDP_Country"]
    .apply(apply_alias)
)


# ============================================================
# 12. Match SDI countries with GDP table
# ============================================================

wide["Country_key"] = (
    wide["Country"]
    .apply(apply_alias)
)

wide = wide.merge(
    gdp[
        [
            "Country_key",
            "GDP_Country",
            "Country Code",
            "GDP_2022"
        ]
    ],
    on="Country_key",
    how="left"
)


# ============================================================
# 13. North / South by 2022 GDP
# ============================================================

wide["NS"] = np.where(
    wide["GDP_2022"] > GDP_THRESHOLD,
    "N",
    "S"
)

# Countries without GDP should NOT automatically become South
wide.loc[
    wide["GDP_2022"].isna(),
    "NS"
] = np.nan


# ============================================================
# 14. Check unmatched countries
# ============================================================

unmatched = (
    wide.loc[
        wide["GDP_2022"].isna(),
        [
            "Country",
            "Continent"
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "Continent",
            "Country"
        ]
    )
)

if len(unmatched) > 0:

    print("\nWARNING: countries without 2022 GDP:")
    print(
        unmatched.to_string(
            index=False
        )
    )

    unmatched.to_csv(
        OUTPUT_DIR /
        "countries_without_2022_GDP.csv",
        index=False
    )


# ============================================================
# 15. Keep countries with GDP classification
# ============================================================

plot_df = wide.dropna(
    subset=[
        "GDP_2022",
        "NS"
    ]
).copy()


# ============================================================
# 16. Display normalization
# ============================================================

plot_df["High_plot"] = q95_normalize(
    plot_df["High_Intensity_Sports"]
)

plot_df["Medium_plot"] = q95_normalize(
    plot_df["Medium_Intensity_Sports"]
)

plot_df["Low_plot"] = q95_normalize(
    plot_df["Low_Intensity_Sports"]
)

plot_df["Composite_plot"] = q95_normalize(
    plot_df["Composite_SDI"]
)


# ============================================================
# 17. Export four SVG figures
# ============================================================

save_boxplot(
    plot_df,
    "Composite_plot",
    "ns_composite_spatial_deviation.svg"
)

save_boxplot(
    plot_df,
    "High_plot",
    "ns_high_intensity_spatial_deviation.svg"
)

save_boxplot(
    plot_df,
    "Medium_plot",
    "ns_medium_intensity_spatial_deviation.svg"
)

save_boxplot(
    plot_df,
    "Low_plot",
    "ns_low_intensity_spatial_deviation.svg"
)


# ============================================================
# 18. Export classification table
# ============================================================

classification = (
    plot_df[
        [
            "Country",
            "Continent",
            "GDP_Country",
            "Country Code",
            "GDP_2022",
            "NS",
            "High_Intensity_Sports",
            "Medium_Intensity_Sports",
            "Low_Intensity_Sports",
            "Composite_SDI"
        ]
    ]
    .sort_values(
        [
            "NS",
            "GDP_2022"
        ],
        ascending=[
            True,
            False
        ]
    )
)

classification.to_csv(
    OUTPUT_DIR /
    "north_south_classification_GDP2022.csv",
    index=False
)


# ============================================================
# 19. Summary
# ============================================================

print("\n" + "=" * 60)
print("GDP-based North/South classification")
print("=" * 60)

print(
    f"Year       : {GDP_YEAR}"
)

print(
    f"Threshold  : ${GDP_THRESHOLD:,.0f}"
)

print(
    "North      : GDP per capita > $13,845"
)

print(
    "South      : GDP per capita <= $13,845"
)

print()

print(
    "North countries:",
    int(
        (plot_df["NS"] == "N").sum()
    )
)

print(
    "South countries:",
    int(
        (plot_df["NS"] == "S").sum()
    )
)

print("\nGDP summary:")

print(
    plot_df.groupby("NS")["GDP_2022"]
    .agg(
        [
            "count",
            "min",
            "median",
            "mean",
            "max"
        ]
    )
)

print("\nComposite SDI summary:")

print(
    plot_df.groupby("NS")["Composite_SDI"]
    .agg(
        [
            "count",
            "mean",
            "median",
            "std"
        ]
    )
)

print(
    f"\nOutput directory:\n{OUTPUT_DIR}"
)

print("\nDone.")