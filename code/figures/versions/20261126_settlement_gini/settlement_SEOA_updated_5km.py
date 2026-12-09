
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerPatch

# ============================================================
# Parameters
# ============================================================
from pathlib import Path
import argparse
ap = argparse.ArgumentParser(description="Render saved updated 5km settlement SEOA values")
ap.add_argument('--input', type=Path, default=Path(repository_path('inputs/archive/reference_data/Codex工作区/2026-11-26_城乡与Gini重绘/data/settlement_SEOA_updated_5km.csv')))
ap.add_argument('--output-dir', type=Path, default=Path(repository_path('inputs/archive/reference_data/Codex工作区/2026-11-26_城乡与Gini重绘/outputs')))
args = ap.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
CSV_PATH = str(args.input)
OUT_PATH = str(args.output_dir / "region_accessibility_nested_bars_updated_5km.svg")

FIG_SIZE = (8.0, 3.8)

REGION_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "Oceania",
    "South America",
    "Global"
]

METRIC_ORDER = ["High", "Medium", "Low"]

# Optional settings:
# "nature_soft"
# "nature_vivid"
# "earth"
# "cool"
PALETTE_NAME = "nature_soft"

# Bar-width scale factor
BAR_SCALE = 0.85

# Horizontal-spacing scale factor
GAP_SCALE = 0.85

# Preserve the 8:5:2 bar-width ratio across settlement types.
WIDTH_URBAN = 0.40 
WIDTH_SUBURBAN = 0.25 
WIDTH_RURAL = 0.10 * BAR_SCALE

# Spacing within a continent
INTENSITY_GAP = 0.55 * GAP_SCALE

# Additional spacing between continents
REGION_GAP = 0.20 * GAP_SCALE

# Bar outlines
EDGE_COLOR = "black"
EDGE_WIDTH = 0.65

# Fonts
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["svg.fonttype"] = "none"

# ============================================================
# Colour palette
# ============================================================
PALETTES = {
    "nature_soft": {
        "High": {
            "Urban": "#F4B6B2",
            "Suburban": "#E77B73",
            "Rural": "#B9403A"
        },
        "Medium": {
            "Urban": "#CFE5B7",
            "Suburban": "#90C978",
            "Rural": "#4D9A48"
        },
        "Low": {
            "Urban": "#B9D7F0",
            "Suburban": "#6FA8DC",
            "Rural": "#2F75B5"
        }
    },

    "nature_vivid": {
        "High": {
            "Urban": "#F7B4AE",
            "Suburban": "#E66B61",
            "Rural": "#B9342B"
        },
        "Medium": {
            "Urban": "#C7E9B4",
            "Suburban": "#78C679",
            "Rural": "#238443"
        },
        "Low": {
            "Urban": "#BFDDF3",
            "Suburban": "#6BAED6",
            "Rural": "#2171B5"
        }
    },

    "earth": {
        "High": {
            "Urban": "#F2C4B3",
            "Suburban": "#D9826B",
            "Rural": "#A84A3A"
        },
        "Medium": {
            "Urban": "#D8E2B6",
            "Suburban": "#A8BF6A",
            "Rural": "#657E32"
        },
        "Low": {
            "Urban": "#BFD4E5",
            "Suburban": "#789CBC",
            "Rural": "#416B91"
        }
    },

    "cool": {
        "High": {
            "Urban": "#EFB6BD",
            "Suburban": "#D9707D",
            "Rural": "#A73F4F"
        },
        "Medium": {
            "Urban": "#C4DED3",
            "Suburban": "#7EB7A2",
            "Rural": "#3D806A"
        },
        "Low": {
            "Urban": "#C5D5EE",
            "Suburban": "#779ACB",
            "Rural": "#405F9E"
        }
    }
}

COLORS = PALETTES[PALETTE_NAME]

# ============================================================
# Read data.
# ============================================================
df = pd.read_csv(CSV_PATH)

required_cols = [
    "Region",
    "Metric",
    "Urban_mean",
    "Suburban_mean",
    "Rural_mean"
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"CSV缺少字段: {missing}")

df = df[df["Metric"].isin(METRIC_ORDER)].copy()

df["Region"] = pd.Categorical(
    df["Region"],
    categories=REGION_ORDER,
    ordered=True
)

df["Metric"] = pd.Categorical(
    df["Metric"],
    categories=METRIC_ORDER,
    ordered=True
)

df = df.sort_values(["Region", "Metric"])

# ============================================================
# Calculate x coordinates.
# ============================================================
x_positions = {}
region_centers = {}

current_x = 0.0

for region in REGION_ORDER:
    xs = []

    for metric in METRIC_ORDER:
        x_positions[(region, metric)] = current_x
        xs.append(current_x)
        current_x += INTENSITY_GAP

    region_centers[region] = sum(xs) / len(xs)
    current_x += REGION_GAP

# ============================================================
# Plotting
# ============================================================
fig, ax = plt.subplots(figsize=FIG_SIZE)

for _, row in df.iterrows():
    region = row["Region"]
    metric = row["Metric"]

    x = x_positions[(region, metric)]

    # Urban: draw the widest bars first.
    ax.bar(
        x,
        row["Urban_mean"],
        width=WIDTH_URBAN,
        color=COLORS[metric]["Urban"],
        edgecolor=EDGE_COLOR,
        linewidth=EDGE_WIDTH,
        zorder=2
    )

    # Suburban: use intermediate bar width.
    ax.bar(
        x,
        row["Suburban_mean"],
        width=WIDTH_SUBURBAN,
        color=COLORS[metric]["Suburban"],
        edgecolor=EDGE_COLOR,
        linewidth=EDGE_WIDTH,
        zorder=3
    )

    # Rural: draw the narrowest bars last.
    ax.bar(
        x,
        row["Rural_mean"],
        width=WIDTH_RURAL,
        color=COLORS[metric]["Rural"],
        edgecolor=EDGE_COLOR,
        linewidth=EDGE_WIDTH,
        zorder=4
    )

# ============================================================
# X axis: continent names
# ============================================================
xticks = [region_centers[r] for r in REGION_ORDER]

xticklabels = [
    "Africa",
    "Asia",
    "Europe",
    "North\nAmerica",
    "Oceania",
    "South\nAmerica",
    "Global"
]

ax.set_xticks(xticks)
ax.set_xticklabels(xticklabels, fontsize=9)

# ============================================================
# High, Medium and Low labels beneath each group
# ============================================================
# Intensity labels are already given in the legend; avoid duplicate labels over continent names.

# ============================================================
# Y axis
# ============================================================
ax.set_ylabel("SEOA", fontsize=12)

max_value = df[["Urban_mean", "Suburban_mean", "Rural_mean"]].max().max()

ymax = max_value * 1.12
ax.set_ylim(0, ymax)

ax.tick_params(
    axis="y",
    labelsize=9,
    width=0.8,
    length=3.5
)

ax.tick_params(
    axis="x",
    width=0.8,
    length=3.5
)

# Horizontal grid lines
ax.yaxis.grid(
    True,
    linestyle="--",
    linewidth=0.55,
    alpha=0.25,
    zorder=0
)

ax.xaxis.grid(False)

# ============================================================
# Hide the top and right spines.
# ============================================================
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# ============================================================
# Separators between continents
# ============================================================
for i in range(len(REGION_ORDER) - 1):
    r1 = REGION_ORDER[i]
    r2 = REGION_ORDER[i + 1]

    right1 = x_positions[(r1, "Low")]
    left2 = x_positions[(r2, "High")]

    sep = (right1 + left2) / 2

    ax.axvline(
        sep,
        ymin=0.0,
        ymax=0.035,
        color="#BFBFBF",
        linewidth=0.7,
        clip_on=False
    )

# ============================================================
# Legend 1: activity intensity
# Use medium-depth colours for the three activity intensities.
# ============================================================
intensity_handles = [
    Patch(
        facecolor=COLORS["High"]["Suburban"],
        edgecolor="black",
        linewidth=0.65,
        label="High"
    ),
    Patch(
        facecolor=COLORS["Medium"]["Suburban"],
        edgecolor="black",
        linewidth=0.65,
        label="Medium"
    ),
    Patch(
        facecolor=COLORS["Low"]["Suburban"],
        edgecolor="black",
        linewidth=0.65,
        label="Low"
    )
]

legend1 = ax.legend(
    handles=intensity_handles,
    title=None,
    ncol=3,
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0.0, 1.0),
    fontsize=9,
    title_fontsize=9,
    handlelength=1.3,
    handleheight=0.9,
    columnspacing=1.5
)

ax.add_artist(legend1)

# ============================================================
# Legend 2: settlement type
# Use rectangles of different widths for Urban, Suburban and Rural.
# ============================================================
class WidthRect(Rectangle):
    pass


class HandlerWidthRect(HandlerPatch):
    def __init__(self, width_ratio=1.0, **kwargs):
        super().__init__(**kwargs)
        self.width_ratio = width_ratio

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans
    ):
        w = width * self.width_ratio
        x = xdescent + (width - w) / 2

        p = Rectangle(
            (x, ydescent),
            w,
            height,
            facecolor=orig_handle.get_facecolor(),
            edgecolor=orig_handle.get_edgecolor(),
            linewidth=orig_handle.get_linewidth(),
            transform=trans
        )

        return [p]


urban_handle = WidthRect(
    (0, 0),
    1,
    1,
    facecolor="#D9D9D9",
    edgecolor="black",
    linewidth=0.65
)

suburban_handle = WidthRect(
    (0, 0),
    1,
    1,
    facecolor="#D9D9D9",
    edgecolor="black",
    linewidth=0.65
)

rural_handle = WidthRect(
    (0, 0),
    1,
    1,
    facecolor="#D9D9D9",
    edgecolor="black",
    linewidth=0.65
)

legend2 = ax.legend(
    handles=[urban_handle, suburban_handle, rural_handle],
    labels=["Urban", "Suburban", "Rural"],
    title=None,
    ncol=3,
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0.0, 0.89),
    fontsize=9,
    title_fontsize=9,
    handlelength=1.6,
    handleheight=0.9,
    columnspacing=1.5,
    handler_map={
        urban_handle: HandlerWidthRect(width_ratio=1.00),
        suburban_handle: HandlerWidthRect(width_ratio=0.68),
        rural_handle: HandlerWidthRect(width_ratio=0.36)
    }
)

# ============================================================
# Boundaries
# ============================================================
all_x = list(x_positions.values())

ax.set_xlim(
    min(all_x) - 0.32,
    max(all_x) + 0.32
)

plt.subplots_adjust(
    left=0.10,
    right=0.99,
    bottom=0.16,
    top=0.96
)

# ============================================================
# Save outputs.
# ============================================================
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

plt.savefig(
    OUT_PATH,
    format="svg",
    bbox_inches="tight",
    transparent=False
)

plt.savefig(str(Path(OUT_PATH).with_suffix('.pdf')), bbox_inches='tight', facecolor='white')
plt.savefig(str(Path(OUT_PATH).with_suffix('.png')), bbox_inches='tight', facecolor='white', dpi=300)
plt.close(fig)

print(f"已保存：{OUT_PATH}")