
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

ACC_PATH = repository_path('inputs/archive/reference_data/数据/数据来源/global_national_accessibility_combined(no grass).csv')
GDP_PATH = repository_path('inputs/archive/reference_data/数据/数据来源/GDP 数据(OSM).csv')
OUT_PNG = repository_path('inputs/archive/reference_data/数据/数据来源/one_circle_gdp_groups_v5.png')
OUT_SVG = repository_path('inputs/archive/reference_data/数据/数据来源/one_circle_gdp_groups_v5.svg')

COUNTRY_ABBR = {
    "United Arab Emirates": "UAE",
    "Ireland And Northern Ireland": "Ireland & NI",
    "Central African Republic": "Central African Rep",
    "Congo Democratic Republic": "Congo (DRC)",
    "Bosnia Herzegovina": "Bosnia & Herz",
    "Papua New Guinea": "PNG",
    "Sao Tome And Principe": "ST & Principe",
    "Dominican Republic": "Dominican Rep",
    "Equatorial Guinea": "Equat. Guinea",
    "Marshall Islands": "Marshall Is.",
    "Solomon_Islands": "Solomon Islands"
}

MANUAL_GDP_KEY = {
    "egypt, arab rep.": "egypt",
    "gambia, the": "gambia",
    "bahamas, the": "bahamas",
    "czechia": "czech republic",
    "kyrgyz republic": "kyrgyzstan",
    "slovak republic": "slovakia",
    "turkiye": "turkey",
    "viet nam": "vietnam",
    "yemen, rep.": "yemen",
    "congo, dem. rep.": "congo democratic republic",
    "congo, rep.": "congo",
    "iran, isl. rep.": "iran",
    "lao pdr": "laos",
    "st. kitts and nevis": "saint kitts and nevis",
    "st. lucia": "saint lucia",
    "st. vincent and the grenadines": "saint vincent and the grenadines",
    "syrian arab republic": "syria",
    "brunei darussalam": "brunei darussalam",
    "russian federation": "russia",
    "micronesia, fed. sts.": "micronesia",
    "venezuela, rb": "venezuela",
    "west bank and gaza": "palestine",
    "north macedonia": "macedonia",
    "eswatini": "swaziland"
}

GROUP_ORDER = ["High GDP", "Medium GDP", "Low GDP"]
INNER_R = 5.35
OPENING = 0.06
SMALL_GAP_FACTOR = 0.12
OUTER_LABEL_PAD = 0.34
BAR_WIDTH_RATIO = 0.92
VISUAL_MIN, VISUAL_MAX = 2.6, 5.4
FIGSIZE = (12.6, 12.6)
DPI = 240

CMAP_RED = LinearSegmentedColormap.from_list("m_red", ["#FCAE91", "#FB6A4A", "#EF3B2C", "#CB181D", "#99000D"])
CMAP_GREEN = LinearSegmentedColormap.from_list("m_green", ["#A1D99B", "#74C476", "#41AB5D", "#238B45", "#005A32"])
CMAP_BLUE = LinearSegmentedColormap.from_list("m_blue", ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#084594"])
GROUP_CMAPS = {"High GDP": CMAP_RED, "Medium GDP": CMAP_GREEN, "Low GDP": CMAP_BLUE}


def build_key(series):
    return (series.astype(str).str.replace("_", " ", regex=False).str.strip().str.lower().str.replace(r"\s+", " ", regex=True))


def clean_label(name):
    name = str(name).replace("_", " ").strip()
    name = COUNTRY_ABBR.get(name, name)
    return name if len(name) <= 18 else name[:16] + ".."


def tangent_style(theta):
    screen = 90 - np.degrees(theta)
    rotation = screen
    if screen < -90 or screen > 90:
        rotation += 180
        ha = "right"
    else:
        ha = "left"
    return rotation, ha


def load_data():
    acc = pd.read_csv(ACC_PATH)
    acc.columns = acc.columns.astype(str).str.strip()
    acc = acc.rename(columns={"Type": "Facility_Type", "Value": "Access_Value"})
    acc["Facility_Type"] = acc["Facility_Type"].map({
        "High_Intensity_Sports": "High_Intensity_Sports_accessibility",
        "Medium_Intensity_Sports": "Medium_Intensity_Sports_accessibility",
        "Low_Intensity_Sports": "Low_Intensity_Sports_accessibility"
    })
    acc = acc.dropna(subset=["Facility_Type"]).copy()
    wide = acc.pivot_table(index="Country", columns="Facility_Type", values="Access_Value", aggfunc="mean").reset_index()
    target = ["High_Intensity_Sports_accessibility", "Medium_Intensity_Sports_accessibility", "Low_Intensity_Sports_accessibility"]
    for col in target:
        wide[f"Z_{col}"] = (wide[col] - wide[col].mean()) / wide[col].std(ddof=0)
    wide["Composite_Accessibility"] = (
        0.337002 * wide["Z_High_Intensity_Sports_accessibility"] +
        0.333600 * wide["Z_Medium_Intensity_Sports_accessibility"] +
        0.329398 * wide["Z_Low_Intensity_Sports_accessibility"]
    )
    wide["Merge_Key"] = build_key(wide["Country"])

    gdp = pd.read_csv(GDP_PATH, skiprows=4)
    gdp.columns = [str(c).strip() for c in gdp.columns]
    year_col = "2022" if "2022" in gdp.columns else [c for c in gdp.columns if str(c).strip() == "2022"][0]
    gdp = gdp[["Country Name", year_col]].copy().rename(columns={"Country Name": "Country", year_col: "GDP_per_capita_USD"})
    gdp["GDP_per_capita_USD"] = pd.to_numeric(gdp["GDP_per_capita_USD"], errors="coerce")
    gdp = gdp.dropna(subset=["GDP_per_capita_USD"]).copy()
    gdp["Merge_Key"] = build_key(gdp["Country"]).replace(MANUAL_GDP_KEY)

    df = wide.merge(gdp[["Merge_Key", "GDP_per_capita_USD"]], on="Merge_Key", how="left")
    df = df.dropna(subset=["GDP_per_capita_USD"]).copy()

    def assign_group(v):
        if v >= 13845:
            return "High GDP"
        if v >= 4466:
            return "Medium GDP"
        return "Low GDP"

    df["GDP_Group"] = df["GDP_per_capita_USD"].apply(assign_group)
    df["GroupOrder"] = df["GDP_Group"].map({g: i for i, g in enumerate(GROUP_ORDER)})
    df = df.sort_values(["GroupOrder", "Composite_Accessibility"], ascending=[True, True]).copy()

    vals = df["Composite_Accessibility"].to_numpy(float)
    raw_min = np.nanmin(vals)
    smoothed = np.log1p(vals - raw_min)
    df["V_Len"] = VISUAL_MIN + (smoothed - smoothed.min()) / (smoothed.max() - smoothed.min()) * (VISUAL_MAX - VISUAL_MIN)
    return df


def build_norms(df):
    norms = {}
    for g in GROUP_ORDER:
        arr = df.loc[df["GDP_Group"] == g, "GDP_per_capita_USD"].to_numpy(float)
        gmin = max(np.nanmin(arr), np.finfo(float).tiny)
        gmax = np.nanmax(arr)
        if np.isclose(gmin, gmax):
            gmax = gmin * 1.001
        bounds = np.logspace(np.log10(gmin), np.log10(gmax), 8)
        norms[g] = (BoundaryNorm(bounds, GROUP_CMAPS[g].N), bounds)
    return norms


def build_layout(df):
    counts = [(df["GDP_Group"] == g).sum() for g in GROUP_ORDER]
    small_gaps = sum(c // 8 for c in counts)
    units = sum(counts) + SMALL_GAP_FACTOR * small_gaps + 1.5
    rad = (2 * np.pi - OPENING) / units
    sector_gap = 0.75 * rad
    cur = OPENING / 2
    layout = []
    for g, cnt in zip(GROUP_ORDER, counts):
        sub = df[df["GDP_Group"] == g].copy().reset_index(drop=True)
        angles = [cur + i * rad + (i // 8) * SMALL_GAP_FACTOR * rad for i in range(cnt)]
        used = cnt * rad + (cnt // 8) * SMALL_GAP_FACTOR * rad
        layout.append((g, sub, angles, cur, cur + used))
        cur += used + sector_gap
    return layout, rad


def plot_one_circle(df):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "axes.unicode_minus": False
    })
    norms = build_norms(df)
    layout, rad = build_layout(df)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = plt.subplot(111, projection="polar")
    ax.set_theta_direction(-1)
    ax.set_theta_offset(np.pi / 2)
    ax.set_axis_off()
    ax.set_aspect("equal")

    for g, sub, angles, start, end in layout:
        mid = (start + end) / 2
        ax.bar(mid, 0.36, width=(end - start) * 0.99, bottom=INNER_R - 0.42,
               color=GROUP_CMAPS[g](0.65), alpha=0.10, edgecolor="none", zorder=0)

    for g, sub, angles, start, end in layout:
        cmap = GROUP_CMAPS[g]
        norm, bounds = norms[g]
        for ang, (_, row) in zip(angles, sub.iterrows()):
            base = cmap(norm(row["GDP_per_capita_USD"]))
            steps = np.linspace(0, row["V_Len"], 7)
            for j in range(6):
                h0, h1 = steps[j], steps[j + 1]
                alpha = 0.35 + (j / 6) * 0.65
                ax.bar(ang, h1 - h0, width=rad * BAR_WIDTH_RATIO, bottom=INNER_R + h0,
                       color=base, alpha=alpha, edgecolor="white", linewidth=0.28, zorder=2)

    for g, sub, angles, start, end in layout:
        for ang, (_, row) in zip(angles, sub.iterrows()):
            rot, ha = tangent_style(ang)
            rr = INNER_R + row["V_Len"] + OUTER_LABEL_PAD
            ax.text(ang, rr, clean_label(row["Country"]), rotation=rot, rotation_mode="anchor",
                    ha=ha, va="center", fontsize=7.2, fontweight="normal", color="#111111", zorder=10)

    for g, sub, angles, start, end in layout:
        mid = (start + end) / 2
        n = len(sub)
        avg_gdp = sub["GDP_per_capita_USD"].mean()
        avg_access = sub["Composite_Accessibility"].mean()
        ax.text(mid, INNER_R - 0.82, g, ha="center", va="center", fontsize=12.0, fontweight="normal", color="#111111", zorder=20)
        ax.text(mid, INNER_R - 1.60, f"N = {n}\nAvg GDP: ${avg_gdp:,.0f}\nAvg Access: {avg_access:.2f}",
                ha="center", va="center", fontsize=8.0, fontweight="normal", linespacing=1.35, color="#222222", zorder=20)

    fig.text(0.50, 0.495, "Composite Accessibility\nby GDP Group", ha="center", va="center", fontsize=19.5, fontweight="normal", color="#111111")
    fig.text(0.50, 0.428, f"Total countries = {len(df)}\nGDP thresholds: 4,466 and 13,845 USD",
             ha="center", va="center", fontsize=9.7, fontweight="normal", linespacing=1.35, color="#333333")

    for left, right in zip(layout[:-1], layout[1:]):
        boundary = (left[4] + right[3]) / 2
        ax.plot([boundary, boundary], [INNER_R - 0.05, INNER_R + 0.55], color="#8a8a8a", linewidth=1.2, zorder=5)

    positions = [0.08, 0.39, 0.70]
    widths = [0.22, 0.22, 0.22]
    labels = ["High GDP per capita (USD)", "Medium GDP per capita (USD)", "Low GDP per capita (USD)"]
    for x, w, g, lab in zip(positions, widths, GROUP_ORDER, labels):
        norm, bounds = norms[g]
        cax = fig.add_axes([x, 0.050, w, 0.012])
        sm = plt.cm.ScalarMappable(cmap=GROUP_CMAPS[g], norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        ticks = bounds[::2] if len(bounds) > 5 else bounds
        cb.set_ticks(ticks)
        cb.ax.set_xticklabels([f"{int(v):,}" for v in ticks], fontsize=6.6, fontweight="normal", rotation=18)
        cb.ax.tick_params(axis="x", length=3.0, width=0.45, pad=1)
        cb.outline.set_linewidth(0.4)
        cb.set_label(lab, fontsize=7.6, fontweight="normal", labelpad=1.5)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.985, bottom=0.095)
    fig.savefig(OUT_PNG, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_SVG, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved PNG: {OUT_PNG}")
    print(f"Saved SVG: {OUT_SVG}")


if __name__ == "__main__":
    df = load_data()
    plot_one_circle(df)
