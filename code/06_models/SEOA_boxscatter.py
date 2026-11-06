# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ============================================================
# Paths.
# ============================================================

INPUT_CSV = r"D:\科研小组\数据\数据来源\global_national_accessibility_combined(no grass).csv"
OUTPUT_DIR = r"D:\科研小组\代码\画图\统一画图\SEO_histogram_palettes"

HIST_BINS = 35
DPI = 300

ACCESS_WEIGHTS = {
    "High_Intensity_Sports_accessibility": 0.337002,
    "Medium_Intensity_Sports_accessibility": 0.333600,
    "Low_Intensity_Sports_accessibility": 0.329398,
}

FACILITY_MAP = {
    "High_Intensity_Sports": "High_Intensity_Sports_accessibility",
    "Medium_Intensity_Sports": "Medium_Intensity_Sports_accessibility",
    "Low_Intensity_Sports": "Low_Intensity_Sports_accessibility",
    "Formal Sports Facilities": "High_Intensity_Sports_accessibility",
    "Sports Grounds & Fields": "Medium_Intensity_Sports_accessibility",
    "Public Open Exercise Space": "Low_Intensity_Sports_accessibility",
}

# ============================================================
# Candidate colours.
# Low SEOA: dark; high SEOA: light.
# ============================================================

PALETTES = {
    "01_vivid_purple": [
        "#6338C7", "#7B50D8", "#9569E5", "#AE83ED",
        "#C49EF3", "#DABAF8", "#EEDDFC",
    ],

    "02_magenta": [
        "#A72BB8", "#BA43C8", "#CA5DD6", "#D878E1",
        "#E394EA", "#EDB5F1", "#F7DCF8",
    ],

    "03_vivid_rose": [
        "#C42F75", "#D14889", "#DE629D", "#E77DB0",
        "#EF9BC2", "#F5BDD4", "#FBE1E9",
    ],

    "04_bright_teal": [
        "#078C8C", "#20A3A1", "#42B9B4", "#68CCC5",
        "#91DDD5", "#BCECE5", "#E1F7F3",
    ],

    "05_cyan": [
        "#128AC5", "#2FA2D2", "#4FB7DD", "#72CBE6",
        "#99DCED", "#C1EBF4", "#E3F7FA",
    ],

    "06_orchid": [
        "#8A3FC1", "#A055D0", "#B66DDE", "#C887E7",
        "#D9A4EE", "#E7C2F4", "#F4E2FA",
    ],
}

TARGETS = {
    "Composite": "Composite_Accessibility",
    "High_Intensity": "High_Intensity_Sports_accessibility_Z",
    "Medium_Intensity": "Medium_Intensity_Sports_accessibility_Z",
    "Low_Intensity": "Low_Intensity_Sports_accessibility_Z",
}

plt.rcParams.update({
    "font.family": "Arial",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
})


# ============================================================
# Data.
# ============================================================

def read_csv(path):
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    raise ValueError(f"Cannot read: {path}")


def load_data():

    df = read_csv(INPUT_CSV)
    cols = {str(c).lower().strip(): c for c in df.columns}

    country = cols["country"]
    ftype = cols.get("facility_type", cols.get("type"))
    value = cols.get("national_weighted_access", cols.get("value"))

    df = df[[country, ftype, value]].copy()
    df.columns = ["Country", "Type", "Value"]

    df["Type"] = df["Type"].astype(str).str.strip().replace(FACILITY_MAP)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df[df["Value"].ge(0)]

    wide = df.pivot_table(
        index="Country",
        columns="Type",
        values="Value",
        aggfunc="mean"
    ).reset_index()

    wide.columns.name = None

    zcols = []

    for col in ACCESS_WEIGHTS:
        x = np.log1p(wide[col])
        zcol = col + "_Z"
        wide[zcol] = (x - x.mean()) / x.std(ddof=0)
        zcols.append(zcol)

    valid = wide[zcols].notna().all(axis=1)

    wide["Composite_Accessibility"] = np.nan
    wide.loc[valid, "Composite_Accessibility"] = sum(
        ACCESS_WEIGHTS[c] * wide.loc[valid, c + "_Z"]
        for c in ACCESS_WEIGHTS
    )

    return wide


# ============================================================
# Use the development figure's right-hand histogram settings.
# ============================================================

def plot_hist(values, colors, output, gamma=0.45):
    """Plot a horizontal SEOA histogram using the existing bins and layout. values contains
    observations; colors runs from dark to light; output is the SVG path. Gamma <1
    increases the light-colour share; the suggested range is 0.45-0.65.
    """
    fig, ax = plt.subplots(figsize=(1.0, 4.25), dpi=DPI)

    _, bins_y, patches_y = ax.hist(
        values,
        bins=HIST_BINS,
        orientation="horizontal",
        edgecolor="white",
        linewidth=0.45,
    )

    cmap = mcolors.LinearSegmentedColormap.from_list("seo", colors)

    norm_y = mcolors.Normalize(
        vmin=bins_y.min(),
        vmax=bins_y.max(),
    )

    # Retain the source colour mapping and add a gamma transformation.
    for value, patch in zip(bins_y, patches_y):
        t = norm_y(value)
        t = t ** gamma          # Gamma <1 shifts colours towards lighter values.
        patch.set_facecolor(cmap(t))
        patch.set_alpha(1.00)

    ax.set_xlabel("Country count", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", left=False, labelleft=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.15)

    fig.savefig(
        output,
        format="svg",
        dpi=DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        output.replace(".svg", ".png"),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# Output.
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data()

    for palette, colors in PALETTES.items():

        folder = os.path.join(OUTPUT_DIR, palette)
        os.makedirs(folder, exist_ok=True)

        for name, col in TARGETS.items():

            values = (
                df[col]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .to_numpy()
            )

            plot_hist(
                values,
                colors,
                os.path.join(folder, f"{name}.svg")
            )

    print(f"Completed: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()