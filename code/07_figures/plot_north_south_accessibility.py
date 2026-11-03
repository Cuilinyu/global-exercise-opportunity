# -*- coding: utf-8 -*-

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths
# ============================================================

ACCESS_CSV = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "accessibility_colour/"
    "global_national_accessibility_combined(no grass).csv"
)

GDP_CSV = Path(
    "/mnt/orico2/fyz_zrh/experience_new/data/economy_data/"
    "GDP 数据(OSM).csv"
)

OUTPUT_DIR = (
    ACCESS_CSV.parent /
    "north_south_accessibility_GDP2022"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. GDP North / South definition
# ============================================================

GDP_YEAR = "2022"
GDP_THRESHOLD = 13845.0

# North: GDP per capita > 13,845 USD
# South: GDP per capita <= 13,845 USD


# ============================================================
# 3. Accessibility PCA weights
# ============================================================

PCA_WEIGHTS = {
    "High_Intensity_Sports": 0.337002,
    "Medium_Intensity_Sports": 0.333600,
    "Low_Intensity_Sports": 0.329398,
}

INTENSITIES = [
    "High_Intensity_Sports",
    "Medium_Intensity_Sports",
    "Low_Intensity_Sports",
]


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
# 5. Country-name normalization
# ============================================================

def normalize_country_name(x):

    if pd.isna(x):
        return np.nan

    x = str(x).strip()

    x = x.replace("_", " ")
    x = x.replace("-", " ")

    x = re.sub(
        r"\s+",
        " ",
        x
    )

    return x.lower()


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
    "iran islamic republic of":
        "iran, islamic rep.",

    "egypt": "egypt, arab rep.",

    "venezuela": "venezuela, rb",

    "laos": "lao pdr",
    "lao people's democratic republic":
        "lao pdr",

    "vietnam": "viet nam",

    "syria": "syrian arab republic",

    "slovakia": "slovak republic",

    "brunei": "brunei darussalam",

    "cape verde": "cabo verde",

    "ivory coast": "cote d'ivoire",
    "cote d ivoire": "cote d'ivoire",

    "congo": "congo, rep.",
    "republic of the congo":
        "congo, rep.",

    "democratic republic of the congo":
        "congo, dem. rep.",

    "dr congo":
        "congo, dem. rep.",

    "gambia": "gambia, the",

    "bahamas": "bahamas, the",

    "yemen": "yemen, rep.",

    "kyrgyzstan": "kyrgyz republic",

    "micronesia":
        "micronesia, fed. sts.",

    "hong kong":
        "hong kong sar, china",

    "hong kong sar":
        "hong kong sar, china",

    "macao":
        "macao sar, china",

    "macau":
        "macao sar, china",

    "taiwan":
        "taiwan, china",

    "turkey":
        "turkiye",

    "turkiye":
        "turkiye",
}


def apply_alias(name):

    name = normalize_country_name(name)

    if pd.isna(name):
        return name

    return COUNTRY_ALIASES.get(
        name,
        name
    )


# ============================================================
# 6. Plot helpers
# ============================================================

def q95_normalize(series):
    """
    log-transformed accessibility is divided by the
    95th percentile and capped to [0, 1].
    """

    s = pd.to_numeric(
        series,
        errors="coerce"
    )

    q95 = s.quantile(0.95)

    if (
        not np.isfinite(q95)
        or q95 <= 0
    ):
        raise ValueError(
            "Invalid 95th percentile."
        )

    return (
        s / q95
    ).clip(
        lower=0,
        upper=1
    )


def robust_01(
    series,
    q_low=0.01,
    q_high=0.99
):
    """
    Robust display rescaling for composite score.
    """

    s = pd.to_numeric(
        series,
        errors="coerce"
    )

    lo, hi = s.quantile(
        [q_low, q_high]
    )

    if (
        not np.isfinite(lo)
        or not np.isfinite(hi)
        or hi <= lo
    ):
        raise ValueError(
            "Cannot robustly rescale composite."
        )

    return (
        (
            s.clip(lo, hi) - lo
        )
        /
        (hi - lo)
    ).clip(
        0,
        1
    )


def draw_boxplot(
    ax,
    north_values,
    south_values
):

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

    ax.set_ylim(
        -0.025,
        1.025
    )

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
        "Accessibility",
        labelpad=2.2
    )

    ax.set_xticks([
        1,
        2
    ])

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

        spine.set_linewidth(
            0.65
        )

        spine.set_color(
            "black"
        )


def save_boxplot(
    df,
    value_col,
    filename
):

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

    out = (
        OUTPUT_DIR /
        filename
    )

    fig.savefig(
        out,
        format="svg",
        transparent=True
    )

    plt.close(fig)

    print(
        f"Saved: {out}"
    )


# ============================================================
# 7. Read accessibility table
# ============================================================

df = pd.read_csv(
    ACCESS_CSV
)

required = {
    "Continent",
    "Country",
    "Type",
    "Value"
}

missing = (
    required -
    set(df.columns)
)

if missing:

    raise ValueError(
        f"Missing accessibility columns: "
        f"{sorted(missing)}"
    )


# ============================================================
# 8. Convert intensity records into columns
# ============================================================

wide = (
    df.pivot_table(
        index=[
            "Country",
            "Continent"
        ],

        columns="Type",

        values="Value",

        aggfunc="mean"
    )
    .reset_index()
)

for intensity in INTENSITIES:

    if intensity not in wide.columns:

        raise ValueError(
            f"Missing intensity: "
            f"{intensity}"
        )


# ============================================================
# 9. Read 2022 GDP
# ============================================================

gdp = pd.read_csv(
    GDP_CSV,
    skiprows=4
)

required_gdp = {
    "Country Name",
    "Country Code",
    GDP_YEAR
}

missing_gdp = (
    required_gdp -
    set(gdp.columns)
)

if missing_gdp:

    raise ValueError(
        f"Missing GDP columns: "
        f"{sorted(missing_gdp)}"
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
        "Country Name":
            "GDP_Country",

        GDP_YEAR:
            "GDP_2022"
    }
)


gdp["GDP_2022"] = pd.to_numeric(
    gdp["GDP_2022"],
    errors="coerce"
)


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
# 10. Match accessibility countries with GDP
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
# 11. GDP-based North / South
# ============================================================

wide["NS"] = np.where(
    wide["GDP_2022"] >
    GDP_THRESHOLD,

    "N",
    "S"
)


# Missing GDP must remain unclassified
wide.loc[
    wide["GDP_2022"].isna(),
    "NS"
] = np.nan


# ============================================================
# 12. Check unmatched countries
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

    print(
        "\nWARNING: countries "
        "without 2022 GDP:"
    )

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


plot_df = wide.dropna(
    subset=[
        "GDP_2022",
        "NS"
    ]
).copy()


# ============================================================
# 13. Intensity-specific plotting values
#
# log1p → q95 normalization → cap at 1
# ============================================================

for intensity in INTENSITIES:

    logged = np.log1p(
        pd.to_numeric(
            plot_df[intensity],
            errors="coerce"
        )
    )

    plot_df[
        f"{intensity}_plot"
    ] = q95_normalize(
        logged
    )


# ============================================================
# 14. Composite accessibility
#
# log1p → z-score → PCA-weighted composite
# ============================================================

for intensity in INTENSITIES:

    logged = np.log1p(
        pd.to_numeric(
            plot_df[intensity],
            errors="coerce"
        )
    )

    sd = logged.std(
        ddof=1
    )

    if (
        not np.isfinite(sd)
        or sd == 0
    ):
        raise ValueError(
            f"No usable spread in "
            f"{intensity}"
        )

    plot_df[
        f"{intensity}_log_z"
    ] = (
        logged - logged.mean()
    ) / sd


plot_df["Composite_raw"] = sum(

    PCA_WEIGHTS[intensity]
    *
    plot_df[
        f"{intensity}_log_z"
    ]

    for intensity
    in INTENSITIES
)


# Display-only 0-1 scaling
plot_df["Composite_plot"] = (
    robust_01(
        plot_df["Composite_raw"],
        0.01,
        0.99
    )
)


# ============================================================
# 15. Export four SVG figures
# ============================================================

save_boxplot(
    plot_df,
    "Composite_plot",
    "ns_composite_accessibility.svg"
)


save_boxplot(
    plot_df,
    "High_Intensity_Sports_plot",
    "ns_high_intensity_accessibility.svg"
)


save_boxplot(
    plot_df,
    "Medium_Intensity_Sports_plot",
    "ns_medium_intensity_accessibility.svg"
)


save_boxplot(
    plot_df,
    "Low_Intensity_Sports_plot",
    "ns_low_intensity_accessibility.svg"
)


# ============================================================
# 16. Export country classification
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

            "Composite_raw",
            "Composite_plot"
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
    "north_south_accessibility_GDP2022.csv",

    index=False
)


# ============================================================
# 17. Summary
# ============================================================

print(
    "\n" +
    "=" * 60
)

print(
    "GDP-based North/South accessibility analysis"
)

print(
    "=" * 60
)

print(
    f"Year      : {GDP_YEAR}"
)

print(
    f"Threshold : "
    f"${GDP_THRESHOLD:,.0f}"
)

print(
    "North     : "
    "GDP per capita > $13,845"
)

print(
    "South     : "
    "GDP per capita <= $13,845"
)

print()


print(
    "North countries:",
    int(
        (
            plot_df["NS"] == "N"
        ).sum()
    )
)


print(
    "South countries:",
    int(
        (
            plot_df["NS"] == "S"
        ).sum()
    )
)


print(
    "\nGDP summary:"
)

print(
    plot_df
    .groupby("NS")["GDP_2022"]
    .agg([
        "count",
        "min",
        "median",
        "mean",
        "max"
    ])
)


print(
    "\nComposite accessibility summary:"
)

print(
    plot_df
    .groupby("NS")["Composite_raw"]
    .agg([
        "count",
        "mean",
        "median",
        "std"
    ])
)


print(
    f"\nOutput directory:\n"
    f"{OUTPUT_DIR}"
)

print(
    "\nDone."
)