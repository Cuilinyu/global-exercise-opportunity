
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ============================================================
# 0. Configure paths for the local environment.
# ============================================================
import argparse
ap = argparse.ArgumentParser(description="Render saved updated 5km national Gini; never recompute composite weights")
ap.add_argument('--input', type=Path, default=Path(repository_path('inputs/archive/reference_data/Codex工作区/2026-11-26_城乡与Gini重绘/data/country_gini_updated_5km.csv')))
ap.add_argument('--output-dir', type=Path, default=Path(repository_path('inputs/archive/reference_data/Codex工作区/2026-11-26_城乡与Gini重绘/outputs')))
args = ap.parse_args()
INPUT_CSV = args.input
OUT_DIR = args.output_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_COMPOSITE_PNG = OUT_DIR / "Composite_Gini_Global_6Regions.png"
OUT_COMPOSITE_SVG = OUT_DIR / "Composite_Gini_Global_6Regions.svg"

OUT_INTENSITY_PNG = OUT_DIR / "Intensity_Gini_Global_6Regions.png"
OUT_INTENSITY_SVG = OUT_DIR / "Intensity_Gini_Global_6Regions.svg"

# ============================================================
# 1. Basic settings
# ============================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 10
mpl.rcParams["axes.linewidth"] = 1.0
mpl.rcParams["xtick.major.width"] = 0.9
mpl.rcParams["ytick.major.width"] = 0.9
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"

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

# Plot the six continents first and the global group last.
PLOT_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
    "Global",
]

# Display labels with line breaks for long names
PLOT_LABELS = {
    "Africa": "Africa",
    "Asia": "Asia",
    "Europe": "Europe",
    "North America": "North\nAmerica",
    "South America": "South\nAmerica",
    "Oceania": "Oceania",
    "Global": "Global",
}

# Use darker colours for the three activity intensities.
INTENSITY_COLORS = {
    "Low_Intensity_Sports": "#3F78B5",      # blue
    "Medium_Intensity_Sports": "#4D9658",   # green
    "High_Intensity_Sports": "#BF4B48",     # red
}

INTENSITY_MARKERS = {
    "Low_Intensity_Sports": "o",
    "Medium_Intensity_Sports": "s",
    "High_Intensity_Sports": "^",
}

# Use slightly darker region colours in the composite panel.
REGION_COLORS = {
    "Africa": "#3E6FB1",         # blue
    "Asia": "#D08235",           # orange
    "Europe": "#5AAA4A",         # green
    "North America": "#E05A5A",  # red
    "South America": "#67C9C6",  # teal
    "Oceania": "#E3C66B",        # yellow
    "Global": "#6F58A8",         # purple
}

# Composite_Gini is read directly from the saved updated 5km result.
rng = np.random.default_rng(2026)

# ============================================================
# 2. Read country-level data.
# ============================================================
if not INPUT_CSV.exists():
    raise FileNotFoundError(f"找不到输入文件：{INPUT_CSV}")

country_wide = pd.read_csv(INPUT_CSV)
country_wide.columns = country_wide.columns.str.strip()

required_cols = [
    "Country", "Region", "Composite_Gini",
    "Low_Intensity_Sports",
    "Medium_Intensity_Sports",
    "High_Intensity_Sports"
]
missing = [c for c in required_cols if c not in country_wide.columns]
if missing:
    raise ValueError(f"sheet 'country_composite_gini' 缺少必要列：{missing}")

country_wide = country_wide[required_cols].copy()
country_wide["Country"] = country_wide["Country"].astype(str).str.strip()
country_wide["Region"] = country_wide["Region"].astype(str).str.strip()

for c in INTENSITY_ORDER:
    country_wide[c] = pd.to_numeric(country_wide[c], errors="coerce")

assert len(country_wide) == 186 and country_wide.Country.nunique() == 186, "Expected 186 unique reviewed countries"

# ============================================================
# 3. Combine Central America with North America.
# ============================================================
country_wide["Region"] = country_wide["Region"].replace({
    "Central America": "North America"
})

valid_regions = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]
country_wide = country_wide[country_wide["Region"].isin(valid_regions)].copy()

# ============================================================
# 4. Generate long-format data for the intensity panels.
# ============================================================
df = country_wide.melt(
    id_vars=["Country", "Region"],
    value_vars=INTENSITY_ORDER,
    var_name="Intensity",
    value_name="Gini"
)

df["Gini"] = pd.to_numeric(df["Gini"], errors="coerce")
df = df.dropna(subset=["Country", "Region", "Intensity", "Gini"]).copy()

# ============================================================
# 5. Generate the composite indicator.
# ============================================================
country_wide["N_available_intensities"] = country_wide[INTENSITY_ORDER].notna().sum(axis=1)

assert country_wide["Composite_Gini"].notna().all(), "Missing saved composite Gini"

df_composite = country_wide[["Country", "Region", "Composite_Gini"]].dropna().copy()

# ============================================================
# 6. Plotting helpers
# ============================================================
def style_axis(ax, ylabel):
    ax.set_ylim(0, 1.03)
    ax.set_ylabel(ylabel, fontsize=12, color="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, color="black", alpha=0.18)
    ax.set_axisbelow(True)

    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("black")
        ax.spines[spine].set_linewidth(1.0)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(axis="both", colors="black", width=0.9, labelcolor="black")

def draw_box_scatter(
    ax,
    vals,
    pos,
    color,
    marker="o",
    box_width=0.50,
    jitter=0.06,
    scatter_size=18,
    scatter_alpha=0.38,
    label=None
):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return

    ax.boxplot(
        vals,
        positions=[pos],
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.2),
        boxprops=dict(facecolor=color, edgecolor="black", linewidth=0.95, alpha=0.55),
        whiskerprops=dict(color="black", linewidth=0.9),
        capprops=dict(color="black", linewidth=0.9),
        zorder=2
    )

    x = rng.normal(pos, jitter, size=len(vals))
    ax.scatter(
        x, vals,
        s=scatter_size,
        c=color,
        alpha=scatter_alpha,
        edgecolors="none",
        marker=marker,
        zorder=3,
        label=label
    )

def save_both(fig, png_path, svg_path):
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white", edgecolor="none")
    fig.savefig(svg_path, dpi=600, bbox_inches="tight", facecolor="white", edgecolor="none")
    fig.savefig(Path(svg_path).with_suffix(".pdf"), bbox_inches="tight", facecolor="white", edgecolor="none")

# ============================================================
# 7. Composite panel: global results and six continents
# ============================================================
fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)

positions = np.arange(len(PLOT_ORDER))

for i, region in enumerate(PLOT_ORDER):
    if region == "Global":
        vals = df_composite["Composite_Gini"].dropna().values
    else:
        vals = df_composite.loc[df_composite["Region"] == region, "Composite_Gini"].dropna().values

    draw_box_scatter(
        ax=ax,
        vals=vals,
        pos=i,
        color=REGION_COLORS[region],
        marker="o",
        box_width=0.36,
        jitter=0.05 if region != "Global" else 0.06,
        scatter_size=20,
        scatter_alpha=0.42
    )

ax.set_xticks(positions)
ax.set_xticklabels([PLOT_LABELS[r] for r in PLOT_ORDER], fontsize=10, color="black")
style_axis(ax, "Composite Spatial Gini Coefficient")
ax.set_xlim(-0.5, len(PLOT_ORDER) - 0.5)

fig.tight_layout()
save_both(fig, OUT_COMPOSITE_PNG, OUT_COMPOSITE_SVG)
plt.close(fig)

# ============================================================
# 8. Intensity panels: global results and six continents
# ============================================================
fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=300)

positions = np.arange(len(PLOT_ORDER))
offsets = {
    "Low_Intensity_Sports": -0.24,
    "Medium_Intensity_Sports": 0.00,
    "High_Intensity_Sports": 0.24,
}

for inten in INTENSITY_ORDER:
    for i, region in enumerate(PLOT_ORDER):
        if region == "Global":
            vals = df.loc[df["Intensity"] == inten, "Gini"].dropna().values
        else:
            vals = df.loc[
                (df["Region"] == region) &
                (df["Intensity"] == inten),
                "Gini"
            ].dropna().values

        draw_box_scatter(
            ax=ax,
            vals=vals,
            pos=i + offsets[inten],
            color=INTENSITY_COLORS[inten],
            marker=INTENSITY_MARKERS[inten],
            box_width=0.20,
            jitter=0.025,
            scatter_size=14,
            scatter_alpha=0.35,
            label=INTENSITY_LABELS[inten] if i == 0 else None
        )

ax.set_xticks(positions)
ax.set_xticklabels([PLOT_LABELS[r] for r in PLOT_ORDER], fontsize=10, color="black")
style_axis(ax, "Spatial Gini Coefficient")
ax.set_xlim(-0.55, len(PLOT_ORDER) - 0.45)

leg = ax.legend(
    frameon=False,
    fontsize=9,
    loc="lower left",
    handletextpad=0.5,
    ncol=1
)
for txt in leg.get_texts():
    txt.set_color("black")

fig.tight_layout()
save_both(fig, OUT_INTENSITY_PNG, OUT_INTENSITY_SVG)
plt.close(fig)

# ============================================================
# 9. Report output locations.
# ============================================================
print("\n完成！只输出两张图：")
print("Composite PNG:", OUT_COMPOSITE_PNG)
print("Composite SVG:", OUT_COMPOSITE_SVG)
print("Intensity PNG:", OUT_INTENSITY_PNG)
print("Intensity SVG:", OUT_INTENSITY_SVG)

# Check country counts after combining the North American groups.
na_n = country_wide.loc[country_wide["Region"] == "North America", "Country"].nunique()
print(f"\nNorth America merged country count = {na_n}")

# Country counts by region
print("\nCountry count by region:")
print(country_wide.groupby("Region")["Country"].nunique().sort_index())