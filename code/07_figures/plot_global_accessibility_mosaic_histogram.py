#!/usr/bin/env python3
"""
Country composition across accessibility classes
Horizontal bar chart
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ==========================
# Paths.
# ==========================

BASE_DIR = Path("/home/storageSDA1/fyz_zrh")

COUNTS_CSV = (
    BASE_DIR /
    "experience_new/result/accessibility_colour/"
    "global_national_accessibility_label_counts.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "experience_new/result/accessibility_colour/"
    "global_distribution_map/test"
)

OUTPUT_DIR.mkdir(
    exist_ok=True,
    parents=True
)

OUT_PNG = OUTPUT_DIR / "accessibility_class_composition.png"
OUT_PDF = OUTPUT_DIR / "accessibility_class_composition.pdf"



# ==========================
# Colours.
# Use the country-classification map colours.
# ==========================

COLOR_MAP = {

    "H-H-H": "#ff0000",

    "H-H-M": "#d73027",
    "H-M-H": "#fc8d59",
    "H-M-M": "#fdae61",

    "M-M-M": "#fdb863",

    "M-M-L": "#91bfdb",
    "M-L-M": "#4575b4",
    "M-L-L": "#313695",

    "L-L-L": "#542788",
    "L-L-M": "#8073ac",
    "L-M-M": "#998ec3",
    "L-M-L": "#5e3c99",

}



# ==========================
# Read data.
# ==========================

df = pd.read_csv(COUNTS_CSV)


# Retain combinations with non-zero counts.
df = df[df["count"] > 0].copy()


# Sort by count.
df = df.sort_values(
    "count",
    ascending=True
)


# ==========================
# Plot.
# ==========================

def plot_accessibility_class_composition(
    dataframe,
    out_png,
    out_pdf
):
    """Plot horizontal country counts by accessibility class. Use common figure dimensions,
    legible category/tick/count labels, no internal title and sufficient space for
    bar-end counts for multipanel assembly.
    """
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.2,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    plot_df = dataframe.copy()

    plot_df = plot_df[
        plot_df["count"] > 0
    ].copy()

    plot_df = plot_df.sort_values(
        "count",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(4.25, 2.85),
        dpi=300
    )

    colors = [
        COLOR_MAP.get(
            label,
            "#999999"
        )
        for label in plot_df["country_label"]
    ]

    bars = ax.barh(
        plot_df["country_label"],
        plot_df["count"],
        color=colors,
        height=0.62,
        edgecolor="none"
    )

    max_count = plot_df["count"].max()

    # Bar-end counts.
    for bar, value in zip(
        bars,
        plot_df["count"]
    ):
        ax.text(
            value + max_count * 0.018,
            bar.get_y()
            + bar.get_height() / 2,
            str(int(value)),
            va="center",
            ha="left",
            fontsize=9.5,
            color="#222222"
        )

    # Horizontal-axis title.
    ax.set_xlabel(
        "Number of countries",
        fontsize=11.0,
        labelpad=6
    )

    ax.set_ylabel("")
    ax.set_title("")

    # Tick-label font size.
    ax.tick_params(
        axis="x",
        labelsize=9.5,
        length=3.2,
        width=0.9,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=9.5,
        length=0,
        width=0.9,
        pad=3
    )

    # Spines.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    # Reserve space for bar-end counts.
    ax.set_xlim(
        0,
        max_count * 1.16
    )

    # Hide the grid.
    ax.grid(False)

    # Use common margins.
    fig.subplots_adjust(
        left=0.22,
        right=0.985,
        top=0.97,
        bottom=0.22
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

    print("Saved:")
    print(out_png)
    print(out_pdf)

plot_accessibility_class_composition(
    dataframe=df,
    out_png=OUT_PNG,
    out_pdf=OUT_PDF
)