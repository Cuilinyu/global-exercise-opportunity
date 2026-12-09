# -*- coding: utf-8 -*-

'SDI panels showing population shares, mean SDI and log SD. Use the current four-interval palette, connect the three settlement types within each continent, retain black text and outlines, and separate continent and settlement labels. Stacked bars have borders and short ticks at segment boundaries.'

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# =========================================================
# 1. Paths
# =========================================================
INPUT_CSV = (
    repository_path('inputs/archive/reference_data/数据/偏离指数总图数据/continent_settlement_sdi_statistics.csv')
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sdi_horizontal_nature"
)

TARGET_METRIC = "Composite"


# =========================================================
# 2. Display order
# =========================================================
REGION_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
    "Global",
]

SETTLEMENT_ORDER = ["Urban", "Suburban", "Rural"]


# =========================================================
# 3. Colour palette
# =========================================================
COLORS = {
    "lt_0_5": "#4f6aa7",
    "0_5_to_1_0": "#86c4a4",
    "1_0_to_1_2": "#edbd6a",
    "gt_1_2": "#d07170",
    "black": "#000000",
}


# =========================================================
# 4. Global parameters
# =========================================================
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.2,
    "axes.labelsize": 7.4,
    "axes.titlesize": 8.2,
    "axes.linewidth": 0.60,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "svg.fonttype": "none",
    "text.color": COLORS["black"],
    "axes.labelcolor": COLORS["black"],
    "axes.edgecolor": COLORS["black"],
    "xtick.color": COLORS["black"],
    "ytick.color": COLORS["black"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

FIG_W = 7.087
FIG_H = 5.10


# =========================================================
# 5. Read data.
# =========================================================
def load_data():
    df = pd.read_csv(INPUT_CSV)
    df = df[df["Metric"] == TARGET_METRIC].copy()
    df = df[
        df["Region"].isin(REGION_ORDER)
        & df["Settlement_type"].isin(SETTLEMENT_ORDER)
    ].copy()

    df["Region"] = pd.Categorical(df["Region"], categories=REGION_ORDER, ordered=True)
    df["Settlement_type"] = pd.Categorical(
        df["Settlement_type"], categories=SETTLEMENT_ORDER, ordered=True
    )

    df = df.sort_values(["Region", "Settlement_type"]).reset_index(drop=True)
    return df


# =========================================================
# 6. Population shares in four SDI intervals
# =========================================================
def build_distribution(df):
    out = df.copy()

    lt05 = out["Population_share_SDI_lt_0.5_pct"].astype(float)
    lt10 = out["Population_share_SDI_lt_1.0_pct"].astype(float)
    gt12 = out["Population_share_SDI_gt_1.2_pct"].astype(float)

    out["share_lt_0_5"] = lt05
    out["share_0_5_to_1_0"] = lt10 - lt05
    out["share_1_0_to_1_2"] = 100.0 - lt10 - gt12
    out["share_gt_1_2"] = gt12

    return out


# =========================================================
# 7. Axis styling
# =========================================================
def style_axis(ax, show_left=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if show_left:
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(COLORS["black"])
        ax.spines["left"].set_linewidth(0.60)
    else:
        ax.spines["left"].set_visible(False)

    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(COLORS["black"])
    ax.spines["bottom"].set_linewidth(0.60)

    ax.tick_params(axis="x", length=2.8, width=0.60, pad=2.3, color=COLORS["black"])
    ax.tick_params(axis="y", length=0, width=0.0, pad=2.0, color=COLORS["black"])
    ax.set_axisbelow(True)


def draw_group_separators(ax_list, ys):
    'Draw group separators only in the bar, mean and log panels, avoiding the continent labels in the separate label panel.'
    for i in range(len(REGION_ORDER) - 1):
        separator = (ys[3 * i + 2] + ys[3 * i + 3]) / 2.0

        for ax in ax_list:
            ax.axhline(
                separator,
                color=COLORS["black"],
                linewidth=0.35,
                zorder=0,
            )


# =========================================================
# 8. Line panels on the right
# =========================================================
def plot_metric_lines(ax, values, ys, title, xlim, xticks, ref_line=None):
    'Connect Urban, Suburban and Rural with a three-point line within each continent.'
    for i in range(len(REGION_ORDER)):
        start = i * 3
        end = start + 3
        ax.plot(
            values[start:end],
            ys[start:end],
            color=COLORS["black"],
            linewidth=0.75,
            marker="o",
            markersize=2.8,
            markerfacecolor=COLORS["black"],
            markeredgecolor=COLORS["black"],
            markeredgewidth=0.45,
            zorder=3,
            clip_on=False,
        )

    if ref_line is not None:
        ax.axvline(
            ref_line,
            color=COLORS["black"],
            linestyle=(0, (2, 2)),
            linewidth=0.55,
            zorder=0,
        )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(ys[-1] + 0.62, -0.62)
    ax.tick_params(axis="y", left=False, labelleft=False)

    style_axis(ax, show_left=False)
    ax.set_title(title, fontsize=8.2, fontweight="normal", pad=5.5)

    xmin, xmax = xlim
    xrng = xmax - xmin

    for yy, value in zip(ys, values):
        if value <= xmin + 0.22 * xrng:
            offset = 3.0
            ha = "left"
        else:
            offset = -3.0
            ha = "right"

        ax.annotate(
            f"{value:.2f}",
            xy=(value, yy),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6.45,
            color=COLORS["black"],
            annotation_clip=False,
        )


# =========================================================
# 9. Label panel on the left
# =========================================================
def add_left_label_panel(fig, ax_ref, ys):
    'Draw a separate left label panel with a continent heading and the Urban, Suburban and Rural rows below it.'
    pos = ax_ref.get_position()

    # Use a slightly wider label panel; the single-column layout reduces total width.
    ax_lab = fig.add_axes(
        [0.03, pos.y0, 0.135, pos.height],
        frameon=False
    )

    ax_lab.set_xlim(0, 1)
    ax_lab.set_ylim(ax_ref.get_ylim())
    ax_lab.set_xticks([])
    ax_lab.set_yticks([])

    for spine in ax_lab.spines.values():
        spine.set_visible(False)

    # Settlement-label positions
    x_settlement = 0.02

    # Position region labels on separate rows.
    x_region = 0.12

    # Start and end positions of the line beside each region label
    x_line_start = 0.46
    x_line_end = 0.98

    # Vertical offset of the region heading relative to the Urban row
    region_y_offset = 0.62

    for i, region in enumerate(REGION_ORDER):
        start = i * 3
        group_ys = ys[start:start + 3]

        # Place the continent heading above the Urban row.
        y_region = group_ys[0] - region_y_offset

        # Continent labels
        ax_lab.text(
            x_region,
            y_region,
            region,
            ha="left",
            va="center",
            fontsize=7.15,
            fontweight="bold" if region == "Global" else "normal",
            color=COLORS["black"],
            clip_on=False
        )

        # Horizontal rules after continent labels
        ax_lab.hlines(
            y_region,
            x_line_start,
            x_line_end,
            colors=COLORS["black"],
            linewidth=0.40,
            zorder=1
        )

        # Three rows: Urban, Suburban and Rural
        for yy, settlement in zip(group_ys, SETTLEMENT_ORDER):
            ax_lab.text(
                x_settlement,
                yy,
                settlement,
                ha="left",
                va="center",
                fontsize=7.0,
                fontweight="normal",
                color=COLORS["black"],
                clip_on=False
            )

    return ax_lab


# =========================================================
# 10. Main plotting routine
# =========================================================
def plot_final(df_plot):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------------------------------
    # Reindex the data to the required display order.
    # -----------------------------------------------------
    rows = []
    for region in REGION_ORDER:
        for settlement in SETTLEMENT_ORDER:
            sub = df_plot[
                (df_plot["Region"] == region)
                & (df_plot["Settlement_type"] == settlement)
            ]
            if len(sub) != 1:
                raise ValueError(f"Missing or duplicate row: {region} / {settlement}")
            rows.append(sub.iloc[0])

    ordered = pd.DataFrame(rows).reset_index(drop=True)

    keys = [
        "share_lt_0_5",
        "share_0_5_to_1_0",
        "share_1_0_to_1_2",
        "share_gt_1_2",
    ]

    shares = ordered[keys].to_numpy(float)
    means = ordered["Population_weighted_mean_SDI"].to_numpy(float)
    logsd = ordered["Population_weighted_log_SD"].to_numpy(float)

    # -----------------------------------------------------
    # Data checks
    # -----------------------------------------------------
    if not np.isfinite(shares).all():
        raise ValueError("Non-finite SDI shares found.")
    if not np.isfinite(means).all():
        raise ValueError("Non-finite mean SDI found.")
    if not np.isfinite(logsd).all():
        raise ValueError("Non-finite log SD found.")
    if not np.allclose(shares.sum(axis=1), 100, atol=1e-5):
        raise ValueError("SDI class shares do not sum to 100%.")

    # -----------------------------------------------------
    # Figure
    # -----------------------------------------------------
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    BOTTOM = 0.085
    TOP = 0.845
    HEIGHT = TOP - BOTTOM

    # Adjust the layout:
    # Use a separate label panel so the main plot can move left with consistent alignment.
    ax_bar = fig.add_axes([0.17, BOTTOM, 0.41, HEIGHT])
    ax_mean = fig.add_axes([0.635, BOTTOM, 0.11, HEIGHT], sharey=ax_bar)
    ax_log = fig.add_axes([0.785, BOTTOM, 0.11, HEIGHT], sharey=ax_bar)

    # -----------------------------------------------------
    # Y coordinates
    # -----------------------------------------------------
    # Reserve group spacing for a separate continent-heading row.
    GAP_BETWEEN_REGIONS = 0.90

    ys = []
    y = 0.0
    for _ in REGION_ORDER:
        ys.extend([y, y + 1.0, y + 2.0])
        y += 3.0 + GAP_BETWEEN_REGIONS

    ys = np.asarray(ys)

    # Reserve extra space above the first continent heading.
    ylim = (ys[-1] + 0.62, -1.05)

    # -----------------------------------------------------
    # Left-hand 100% stacked bars
    # -----------------------------------------------------
    BAR_HEIGHT = 0.68

    bar_colors = [
        COLORS["lt_0_5"],
        COLORS["0_5_to_1_0"],
        COLORS["1_0_to_1_2"],
        COLORS["gt_1_2"],
    ]

    left = np.zeros(len(ordered))
    for i, color in enumerate(bar_colors):
        ax_bar.barh(
            ys,
            shares[:, i],
            left=left,
            height=BAR_HEIGHT,
            color=color,
            edgecolor=COLORS["black"],
            linewidth=0.55,
            zorder=2
        )
        left += shares[:, i]

    # Short vertical ticks at segment boundaries
    cumulative = np.cumsum(shares, axis=1)
    for row_idx, yy in enumerate(ys):
        for boundary in cumulative[row_idx, :-1]:
            ax_bar.vlines(
                boundary,
                yy - BAR_HEIGHT / 2.0,
                yy + BAR_HEIGHT / 2.0,
                color=COLORS["black"],
                linewidth=0.60,
                zorder=4
            )

    ax_bar.set_xlim(0, 100)
    ax_bar.set_xticks([0, 50, 100])
    ax_bar.set_ylim(*ylim)
    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels([""] * len(ys))

    style_axis(ax_bar, show_left=False)

    ax_bar.set_title(
        "Population share (%)",
        fontsize=8.2,
        fontweight="normal",
        pad=5.5
    )

    # -----------------------------------------------------
    # Final left-hand label panel
    # -----------------------------------------------------
    ax_lab = add_left_label_panel(fig, ax_bar, ys)

    # -----------------------------------------------------
    # Mean SDI: connect the three settlement types within each continent.
    # -----------------------------------------------------
    for i in range(len(REGION_ORDER)):
        start = i * 3
        end = start + 3

        ax_mean.plot(
            means[start:end],
            ys[start:end],
            color=COLORS["black"],
            linewidth=0.75,
            marker="o",
            markersize=2.8,
            markerfacecolor=COLORS["black"],
            markeredgecolor=COLORS["black"],
            markeredgewidth=0.45,
            zorder=3,
            clip_on=False,
        )

    ax_mean.axvline(
        1.0,
        color=COLORS["black"],
        linestyle=(0, (2, 2)),
        linewidth=0.55,
        zorder=0
    )

    ax_mean.set_xlim(0, max(1.04, means.max() * 1.07))
    ax_mean.set_xticks([0, 0.5, 1.0])
    ax_mean.set_ylim(*ylim)
    ax_mean.tick_params(axis="y", left=False, labelleft=False)

    style_axis(ax_mean, show_left=False)

    ax_mean.set_title(
        "Mean SDI",
        fontsize=8.2,
        fontweight="normal",
        pad=5.5
    )

    xmin, xmax = ax_mean.get_xlim()
    xrng = xmax - xmin

    for yy, value in zip(ys, means):
        if value <= xmin + 0.22 * xrng:
            offset = 3.0
            ha = "left"
        else:
            offset = -3.0
            ha = "right"

        ax_mean.annotate(
            f"{value:.2f}",
            xy=(value, yy),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6.45,
            color=COLORS["black"],
            annotation_clip=False
        )

    # -----------------------------------------------------
    # Log SD: connect the three settlement types within each continent.
    # -----------------------------------------------------
    for i in range(len(REGION_ORDER)):
        start = i * 3
        end = start + 3

        ax_log.plot(
            logsd[start:end],
            ys[start:end],
            color=COLORS["black"],
            linewidth=0.75,
            marker="o",
            markersize=2.8,
            markerfacecolor=COLORS["black"],
            markeredgecolor=COLORS["black"],
            markeredgewidth=0.45,
            zorder=3,
            clip_on=False,
        )

    log_max = max(4.05, float(np.max(logsd)) * 1.06)
    ax_log.set_xlim(0, log_max)
    ax_log.set_xticks([0, 2, 4])
    ax_log.set_ylim(*ylim)
    ax_log.tick_params(axis="y", left=False, labelleft=False)

    style_axis(ax_log, show_left=False)

    ax_log.set_title(
        "Log SD",
        fontsize=8.2,
        fontweight="normal",
        pad=5.5
    )

    xmin, xmax = ax_log.get_xlim()
    xrng = xmax - xmin

    for yy, value in zip(ys, logsd):
        if value <= xmin + 0.18 * xrng:
            offset = 3.0
            ha = "left"
        else:
            offset = -3.0
            ha = "right"

        ax_log.annotate(
            f"{value:.2f}",
            xy=(value, yy),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6.45,
            color=COLORS["black"],
            annotation_clip=False
        )

    # -----------------------------------------------------
    # Separators between groups in the main panel
    # -----------------------------------------------------
    draw_group_separators([ax_bar, ax_mean, ax_log], ys)

    # -----------------------------------------------------
    # Legend at the top
    # -----------------------------------------------------
    legend_labels = [
        "SDI < 0.5",
        "0.5 ≤ SDI < 1.0",
        "1.0 ≤ SDI ≤ 1.2",
        "SDI > 1.2",
    ]

    legend_handles = [
        Patch(
            facecolor=bar_colors[i],
            edgecolor=COLORS["black"],
            linewidth=0.55,
            label=legend_labels[i]
        )
        for i in range(4)
    ]

    fig.legend(
        handles=legend_handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.455, 0.985),
        frameon=False,
        fontsize=7.0,
        handlelength=1.05,
        handleheight=0.72,
        handletextpad=0.36,
        columnspacing=1.10,
        labelspacing=0.28,
        borderaxespad=0
    )

    # -----------------------------------------------------
    # Outputs
    # -----------------------------------------------------
    stem = f"SDI_{TARGET_METRIC}_E_Nature_refined_line"

    svg_path = os.path.join(OUTPUT_DIR, f"{stem}.svg")
    png_path = os.path.join(OUTPUT_DIR, f"{stem}.png")

    fig.savefig(
        svg_path,
        format="svg",
        facecolor="white"
    )

    fig.savefig(
        png_path,
        dpi=450,
        format="png",
        facecolor="white"
    )

    plt.close(fig)

    ordered.to_csv(
        os.path.join(OUTPUT_DIR, f"plotted_data_{TARGET_METRIC}.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:")
    print(svg_path)
    print(png_path)
# =========================================================
# 11. main
# =========================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data()
    df_plot = build_distribution(df)

    print(
        df_plot[[
            "Region",
            "Settlement_type",
            "Population_weighted_mean_SDI",
            "Population_weighted_log_SD",
            "share_lt_0_5",
            "share_0_5_to_1_0",
            "share_1_0_to_1_2",
            "share_gt_1_2",
        ]]
    )

    plot_final(df_plot)

    print("\nDone.")


if __name__ == "__main__":
    main()