# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# =============================================================================
# 1. Paths
# =============================================================================

GDP_CSV = r"D:\科研小组\数据\数据来源\GDP 数据(OSM).csv"
VEHICLE_CSV = r"D:\科研小组\数据\数据来源\2022年人均机动车拥有量.csv"

OUTPUT_DIR = r"D:\科研小组\代码\画图\统一画图"

GDP_OUTPUT = os.path.join(OUTPUT_DIR, "GDP_histogram.svg")
VEHICLE_OUTPUT = os.path.join(OUTPUT_DIR, "vehicle_histogram.svg")


# =============================================================================
# 2. Parameters
# =============================================================================

TARGET_YEAR = "2022"
HIST_BINS = 35
FIG_SIZE = (7.087, 1.65)
DPI = 300

plt.rcParams.update({
    "font.family": "Arial",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
})


# =============================================================================
# 3. Colours
# =============================================================================

# GDP: blue-purple sequential colours.
# Use a wider luminance range to retain contrast at high values.
GDP_COLORS = [
    "#555FC7",
    "#6E76D7",
    "#888EE3",
    "#A2A7EB",
    "#BCC0F2",
    "#D6D8F7",
    "#EEEFFD",
]

GDP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "gdp_lavender",
    GDP_COLORS
)


# Vehicle ownership: orange-red sequential colours.
VEHICLE_COLORS = [
    "#9E3F35",
    "#B95343",
    "#CE6B55",
    "#DE866D",
    "#EAA38D",
    "#F2C2B0",
    "#F8E0D5",
]

VEHICLE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "vehicle_coral",
    VEHICLE_COLORS
)


# =============================================================================
# 4. Read data
# =============================================================================

def read_csv(path, **kwargs):
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception:
            pass
    raise ValueError(f"Cannot read: {path}")


def load_gdp(path):
    """Read 2022 World Bank GDP and apply ln(GDP), as in the development analysis."""

    df = read_csv(path, skiprows=4)

    if TARGET_YEAR not in df.columns:
        raise ValueError(f"Cannot find {TARGET_YEAR} in GDP file.")

    # Exclude World Bank regional aggregates.
    region_words = [
        "world", "income", "oecd", "euro area", "european union",
        "arab world", "small states", "least developed", "ida", "ibrd",
        "sub-saharan", "middle east", "latin america", "east asia",
        "south asia", "pacific", "caribbean", "not classified"
    ]

    df = df[["Country Name", TARGET_YEAR]].copy()
    df.columns = ["Country", "GDP"]

    df["GDP"] = pd.to_numeric(df["GDP"], errors="coerce")

    df = df[
        df["GDP"].gt(0)
        & ~df["Country"].str.lower().apply(
            lambda x: any(k in str(x) for k in region_words)
        )
    ]

    return np.log(df["GDP"].to_numpy())


def load_vehicle(path):
    """Read vehicle ownership data."""

    df = read_csv(path)

    keywords = ["vehicle", "motor", "car", "机动车", "车辆"]

    col = next(
        (
            c for c in df.columns
            if any(k in str(c).lower() for k in keywords)
        ),
        None
    )

    if col is None:
        print(df.columns.tolist())
        raise ValueError("Cannot find vehicle column.")

    values = pd.to_numeric(
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False),
        errors="coerce"
    )

    return values[
        values.notna()
        & values.between(0, 2000)
    ].to_numpy()


# =============================================================================
# 5. Plot
# =============================================================================

def plot_hist(values, cmap, xlabel, output, left=None):

    fig, ax = plt.subplots(
        figsize=FIG_SIZE,
        dpi=DPI
    )

    counts, edges, patches = ax.hist(
        values,
        bins=HIST_BINS,
        edgecolor="white",
        linewidth=0.55
    )

    # Vary colours from left to right by bin centre.
    centers = (edges[:-1] + edges[1:]) / 2
    norm = mcolors.Normalize(
        vmin=centers.min(),
        vmax=centers.max()
    )

    for center, patch in zip(centers, patches):
        patch.set_facecolor(cmap(norm(center)))
        patch.set_alpha(1.0)

    ax.set_xlabel(
        xlabel,
        fontsize=12,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Country count",
        fontsize=12,
        fontweight="bold"
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        width=1.2,
        length=4
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    ax.grid(False)
    ax.set_ylim(bottom=0)

    if left is not None:
        ax.set_xlim(left=left)

    plt.tight_layout()

    fig.savefig(
        output,
        format="svg",
        dpi=DPI,
        bbox_inches="tight"
    )

    # Also save PNG previews.
    fig.savefig(
        os.path.splitext(output)[0] + ".png",
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output}")


# =============================================================================
# 6. Main
# =============================================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    gdp = load_gdp(GDP_CSV)
    vehicle = load_vehicle(VEHICLE_CSV)

    print(
        f"GDP: N={len(gdp)}, "
        f"range={gdp.min():.2f}-{gdp.max():.2f}"
    )

    print(
        f"Vehicle: N={len(vehicle)}, "
        f"range={vehicle.min():.2f}-{vehicle.max():.2f}"
    )

    plot_hist(
        gdp,
        GDP_CMAP,
        "Log(GDP per capita USD)",
        GDP_OUTPUT
    )

    plot_hist(
        vehicle,
        VEHICLE_CMAP,
        "Motor vehicles per 1,000 people",
        VEHICLE_OUTPUT,
        left=0
    )


if __name__ == "__main__":
    main()