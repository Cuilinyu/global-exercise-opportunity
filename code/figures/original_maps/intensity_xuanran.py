
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import numpy as np
import rasterio
from rasterio.enums import Resampling
import geopandas as gpd
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# Configuration
PATH_HIGH = Path(repository_path('inputs/raw/result/distribution_map_corrected/Global_High_Intensity_Sports_accessibility.tif'))
PATH_MEDIUM = Path(repository_path('inputs/raw/result/distribution_map_corrected/Global_Medium_Intensity_Sports_accessibility.tif'))
PATH_LOW = Path(repository_path('inputs/raw/result/distribution_map_corrected/Global_Low_Intensity_Sports_accessibility.tif'))

BOUNDARY_GPKG = Path(repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg'))

OUT_DIR = Path(repository_path('inputs/raw/result/accessibility_colour/global_nature_vivid'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_DPI = 300

# 180 mm × 96.5 mm
FIG_SIZE = (7.087, 3.80)

FONT_FAMILY = "Arial"

COLORBAR_LABEL_SIZE = 7.0
COLORBAR_TICK_SIZE = 6.0
COLORBAR_LINEWIDTH = 0.5

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "svg.fonttype": "none",   # Preserve editable text in SVG output.
})

# Colour-distribution settings.
# Keep zeros blue; map positive values to warmer colours.
POSITIVE_BASE = 0.12   # Start positive values at colour-map position 0.12.
WARM_GAMMA = 0.55      # Values below 1 shift more observations towards warm colours.

# Global quantile knots for positive values only.
Q_LEVELS = np.array([0.00, 0.01, 0.05, 0.15, 0.35, 0.60, 0.82, 0.94, 0.99, 1.00], dtype=np.float32)
Q_POS = np.linspace(0, 1, len(Q_LEVELS), dtype=np.float32)

# Basemap style.
OCEAN_COLOR = "#EEF5FA"
LAND_COLOR = "#D9D9D9"
COASTLINE_COLOR = "#8F8F8F"
FRAME_COLOR = "#777777"
BORDER_COLOR = "#FFFFFF"
# ==========================================


def get_blue_red_cmap():
    colors = [
        (0.00, "#0A92F3"),  # Blue.
        (0.18, "#4DD0E1"),  # Cyan.
        (0.35, "#AED581"),  # Light green.
        (0.53, "#FFFF00"),  # Yellow.
        (0.72, "#FF9800"),  # Orange.
        (1.00, "#D32F2F")   # Red.
    ]
    return mcolors.LinearSegmentedColormap.from_list("blue_red_unified", colors)


def load_boundaries():
    world = gpd.read_file(BOUNDARY_GPKG)
    if world.crs is None:
        world = world.set_crs("EPSG:4326")
    elif world.crs.to_string().upper() != "EPSG:4326":
        world = world.to_crs("EPSG:4326")

    world = world[world.geometry.notna() & ~world.geometry.is_empty].copy()
    bad = ~world.geometry.is_valid
    if bad.any():
        world.loc[bad, "geometry"] = world.loc[bad, "geometry"].buffer(0)
    return world


def transform_values(arr):
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (out >= 0)
    out[valid] = np.log1p(out[valid])
    return out


def sample_positive_values(path, target_size=1200):
    with rasterio.open(path) as src:
        scale = min(target_size / src.width, target_size / src.height, 1.0)
        h = max(1, int(src.height * scale))
        w = max(1, int(src.width * scale))

        data = src.read(
            1,
            out_shape=(h, w),
            resampling=Resampling.nearest
        ).astype(np.float32)

        if src.nodata is not None:
            data[np.isclose(data, src.nodata)] = np.nan

    data = transform_values(data)
    return data[np.isfinite(data) & (data > 0)]


def build_global_knots(paths):
    print("估计三张图共同的全球分位数节点...")
    pooled = np.concatenate([sample_positive_values(p) for p in paths])

    knots = np.quantile(pooled, Q_LEVELS).astype(np.float32)

    # Ensure adjacent knots are distinct.
    for i in range(1, len(knots)):
        if knots[i] <= knots[i - 1]:
            knots[i] = knots[i - 1] + np.finfo(np.float32).eps

    print("log1p 全局分位节点：")
    print(knots)
    return knots


def process_raster(path, value_knots):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        meta = src.meta.copy()

        if src.nodata is not None:
            nodata = np.isclose(data, src.nodata)
        else:
            nodata = np.zeros(data.shape, dtype=bool)

        valid = (~nodata) & np.isfinite(data) & (data >= 0)
        zero_mask = valid & (data == 0)
        pos_mask = valid & (data > 0)

        transformed = transform_values(data)
        norm = np.zeros(data.shape, dtype=np.float32)

        # Map positive quantile ranks to the warm-colour range.
        if np.any(pos_mask):
            qrank = np.interp(
                transformed[pos_mask],
                value_knots,
                Q_POS,
                left=0.0,
                right=1.0
            )

            # Shift positive values towards warmer colours.
            norm[pos_mask] = POSITIVE_BASE + (1.0 - POSITIVE_BASE) * np.power(qrank, WARM_GAMMA)

        # Keep true zeros at the blue endpoint.
        norm[zero_mask] = 0.0

        return norm, valid, meta


def get_extent(meta):
    t = meta["transform"]
    left = t.c
    top = t.f
    right = left + t.a * meta["width"]
    bottom = top + t.e * meta["height"]
    return (
        min(left, right),
        max(left, right),
        min(bottom, top),
        max(bottom, top)
    )


def render_global(
    data_norm,
    valid_mask,
    out_path,
    meta,
    world
):
    'Plot global sports-facility accessibility using a Robinson projection, Arial text,\n    no internal title, and common figure dimensions and colour-bar settings.\n    '
    cmap = get_blue_red_cmap()

    # ========================================================
    # 1. Generate an accessibility colour layer with transparency.
    # ========================================================
    rgba = (
        cmap(data_norm) * 255
    ).astype(np.uint8)

    rgba[..., 3] = np.where(
        valid_mask,
        255,
        0
    ).astype(np.uint8)

    # ========================================================
    # 2. Create the figure canvas.
    # ========================================================
    fig = plt.figure(
        figsize=FIG_SIZE,
        dpi=PNG_DPI,
        facecolor="white"
    )

    ax = fig.add_subplot(
        1,
        1,
        1,
        projection=ccrs.Robinson()
    )

    ax.set_global()
    ax.set_facecolor(OCEAN_COLOR)

    # ========================================================
    # 3. Rasterization strategy
    # ========================================================
    # Combine map objects below zorder 10 into a raster layer in the SVG.
    # The Robinson frame uses zorder 20 and therefore remains a vector object.
    ax.set_rasterization_zorder(10)

    # ========================================================
    # 4. Place all map layers below zorder 10.
    # ========================================================

    # Ocean background
    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor=OCEAN_COLOR,
        edgecolor="none",
        zorder=0
    )

    # Land.
    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor=LAND_COLOR,
        edgecolor="none",
        zorder=1
    )

    # Accessibility raster.
    ax.imshow(
        rgba,
        origin="upper",
        extent=get_extent(meta),
        transform=ccrs.PlateCarree(),

        # Nearest-neighbour interpolation avoids additional blurring of colour boundaries
        # and reduces some SVG rendering compatibility issues.
        interpolation="nearest",

        # A 1200-pixel sampling grid is usually adequate for a 180-mm-wide figure.
        # This produces a smaller file than 1800-pixel sampling.
        regrid_shape=1200,

        zorder=2
    )

    # Rasterize country boundaries.
    if world is not None:
        ax.add_geometries(
            world.geometry,
            crs=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor=BORDER_COLOR,
            linewidth=0.22,
            alpha=0.80,
            zorder=3
        )

    # Rasterize coastlines.
    ax.coastlines(
        resolution="110m",
        color=COASTLINE_COLOR,
        linewidth=0.35,
        zorder=4
    )

    # ========================================================
    # 5. Keep the Robinson projection frame as a vector object.
    # ========================================================
    try:
        geo_spine = ax.spines["geo"]

        geo_spine.set_edgecolor(
            FRAME_COLOR
        )

        geo_spine.set_linewidth(
            0.8
        )

        # Keep this above rasterization_zorder so that it remains a vector object.
        geo_spine.set_zorder(
            20
        )

        geo_spine.set_rasterized(
            False
        )

    except KeyError:
        pass

    # Omit the figure title.
    ax.set_title("")

    # ========================================================
    # 6. Colour bar
    # ========================================================
    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=mcolors.Normalize(
            vmin=0,
            vmax=1
        )
    )

    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        fraction=0.030,
        pad=0.020,
        aspect=42,
        shrink=0.60
    )

    colorbar_ticks = [
        0.0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0
    ]

    cbar.set_ticks(
        colorbar_ticks
    )

    cbar.set_ticklabels([
        f"{value:.1f}"
        for value in colorbar_ticks
    ])

    # Omit the colour-bar title.
    cbar.set_label("")

    cbar.ax.tick_params(
        axis="x",
        labelsize=COLORBAR_TICK_SIZE,
        pad=1.5,
        length=2.5,
        width=0.5
    )

    # ========================================================
    # 7. Rasterize the colour-bar gradient.
    # ========================================================
    # cbar.solids is usually the QuadMesh inside the colour bar.
    # Rasterization avoids representing the gradient as numerous SVG paths.
    if getattr(cbar, "solids", None) is not None:
        cbar.solids.set_rasterized(
            True
        )

    # ========================================================
    # 8. Keep the colour-bar outline as a vector object.
    # ========================================================
    cbar.outline.set_linewidth(
        COLORBAR_LINEWIDTH
    )

    cbar.outline.set_edgecolor(
        "#333333"
    )

    cbar.outline.set_rasterized(
        False
    )

    # Preserve tick labels as SVG text.
    for label in cbar.ax.get_xticklabels():
        label.set_rasterized(
            False
        )

    # Keep tick marks as vector objects.
    for tick in cbar.ax.xaxis.get_major_ticks():
        tick.tick1line.set_rasterized(
            False
        )
        tick.tick2line.set_rasterized(
            False
        )

    # ========================================================
    # 9. Apply consistent layout settings.
    # ========================================================
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.12
    )

    # ========================================================
    # 10. Save the SVG with vector and raster layers.
    # ========================================================
    fig.savefig(
        out_path,
        format="svg",

        # Control the resolution of embedded raster layers.
        dpi=PNG_DPI,

        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(
        f"已保存Visio兼容混合SVG：{out_path}"
    )
def main():
    paths = [
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW
    ]

    for path in paths + [BOUNDARY_GPKG]:
        if not path.exists():
            raise FileNotFoundError(path)

    try:
        world = load_boundaries()
    except Exception as exc:
        print(
            f"边界加载失败，将不绘制国界："
            f"{exc}"
        )
        world = None

    value_knots = build_global_knots(
        paths
    )

    tasks = [
    (
        PATH_HIGH,
        "Global_High_Intensity.svg"
    ),
    (
        PATH_MEDIUM,
        "Global_Medium_Intensity.svg"
    ),
    (
        PATH_LOW,
        "Global_Low_Intensity.svg"
    )
]

    for path, filename in tasks:
        norm, mask, meta = process_raster(
            path,
            value_knots
        )

        render_global(
            data_norm=norm,
            valid_mask=mask,
            out_path=OUT_DIR / filename,
            meta=meta,
            world=world
        )

    print(
        f"\n完成！文件保存在："
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()