
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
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
# Use the previously generated population raster aligned to the accessibility grid.
PATH_POP = Path(repository_path('inputs/raw/data/population_data/population_aligned_Global_accessibility.tif'))

BOUNDARY_GPKG = Path(repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg'))

OUT_DIR = Path(repository_path('inputs/raw/result/accessibility_colour/global_nature_vivid_composite'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Common figure output settings.
# ============================================================

PNG_DPI = 300

# Export individual maps at 180 mm width.
# 180 / 25.4 = 7.087 inch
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


# Fitted PCA composite weights.
WEIGHT_HIGH = 0.337002
WEIGHT_MEDIUM = 0.333600
WEIGHT_LOW = 0.329398

# Block size for population-weighted means and standard deviations.
BLOCK_SIZE = 1024

# Robust clipping settings consistent with PCA fitting.
LOWER_Q = 0.001
UPPER_Q = 0.999

# Sample size for estimating composite display quantiles.
TARGET_SIZE = 1200

# Global quantile knots for colour mapping.
Q_LEVELS = np.array([0.00, 0.01, 0.05, 0.15, 0.35, 0.60, 0.82, 0.94, 0.99, 1.00], dtype=np.float32)
Q_POS = np.linspace(0, 1, len(Q_LEVELS), dtype=np.float32)

# Warm-colour display settings.
DISPLAY_GAMMA = 0.55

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
    'Apply log1p to accessibility before further processing.'
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (out >= 0)
    out[valid] = np.log1p(out[valid])
    out[~valid] = np.nan
    return out


def check_alignment(paths):
    'Check exact alignment of high-, medium-, low-intensity and population rasters.'
    ref = paths[0]
    with rasterio.open(ref) as src0:
        width0 = src0.width
        height0 = src0.height
        crs0 = src0.crs
        transform0 = src0.transform

    for path in paths[1:]:
        with rasterio.open(path) as src:
            if not (
                src.width == width0
                and src.height == height0
                and src.crs == crs0
                and src.transform.almost_equals(transform0)
            ):
                raise ValueError(f"栅格未对齐：{path}")

    print("高、中、低强度栅格与人口栅格均已对齐。")


def iter_windows(width, height, block_size=1024):
    for row_off in range(0, height, block_size):
        h = min(block_size, height - row_off)
        for col_off in range(0, width, block_size):
            w = min(block_size, width - col_off)
            yield Window(col_off=col_off, row_off=row_off, width=w, height=h)


def read_common_block(src_high, src_med, src_low, src_pop, window):
    'Read jointly valid pixels from the three intensity rasters and population raster.'
    h = src_high.read(1, window=window, masked=True).astype(np.float32)
    m = src_med.read(1, window=window, masked=True).astype(np.float32)
    l = src_low.read(1, window=window, masked=True).astype(np.float32)
    p = src_pop.read(1, window=window, masked=True).astype(np.float32)

    h_arr = np.asarray(h.filled(np.nan), dtype=np.float32)
    m_arr = np.asarray(m.filled(np.nan), dtype=np.float32)
    l_arr = np.asarray(l.filled(np.nan), dtype=np.float32)
    p_arr = np.asarray(p.filled(np.nan), dtype=np.float32)

    valid = (
        np.isfinite(h_arr) & (h_arr >= 0) &
        np.isfinite(m_arr) & (m_arr >= 0) &
        np.isfinite(l_arr) & (l_arr >= 0) &
        np.isfinite(p_arr) & (p_arr > 0)
    )

    if src_high.nodata is not None:
        valid &= ~np.isclose(h_arr, src_high.nodata)
    if src_med.nodata is not None:
        valid &= ~np.isclose(m_arr, src_med.nodata)
    if src_low.nodata is not None:
        valid &= ~np.isclose(l_arr, src_low.nodata)
    if src_pop.nodata is not None:
        valid &= ~np.isclose(p_arr, src_pop.nodata)

    return h_arr, m_arr, l_arr, p_arr, valid


def sample_transformed_values(path, target_size=1200):
    'Sample one raster to estimate global log1p quantile bounds for its intensity.'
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
    return data[np.isfinite(data)]


def build_clip_limits():
    'Estimate robust log1p bounds for each of the three intensities.'
    print("估计高/中/低强度的稳健截断范围...")
    sample_high = sample_transformed_values(PATH_HIGH, TARGET_SIZE)
    sample_med = sample_transformed_values(PATH_MEDIUM, TARGET_SIZE)
    sample_low = sample_transformed_values(PATH_LOW, TARGET_SIZE)

    low_clip = np.array([
        np.quantile(sample_high, LOWER_Q),
        np.quantile(sample_med, LOWER_Q),
        np.quantile(sample_low, LOWER_Q)
    ], dtype=np.float32)

    high_clip = np.array([
        np.quantile(sample_high, UPPER_Q),
        np.quantile(sample_med, UPPER_Q),
        np.quantile(sample_low, UPPER_Q)
    ], dtype=np.float32)

    print("log1p 后稳健截断范围：")
    print(f"High   : {low_clip[0]:.8f} ~ {high_clip[0]:.8f}")
    print(f"Medium : {low_clip[1]:.8f} ~ {high_clip[1]:.8f}")
    print(f"Low    : {low_clip[2]:.8f} ~ {high_clip[2]:.8f}")

    return low_clip, high_clip


def compute_population_weighted_stats(clip_low, clip_high):
    'Calculate population-weighted means and standard deviations after log1p\n    transformation and clipping, consistent with PCA fitting.\n    '
    print("计算三种强度的全球人口加权均值和标准差...")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l, \
         rasterio.open(PATH_POP) as src_p:

        width = src_h.width
        height = src_h.height

        # First pass: means.
        total_pop = 0.0
        weighted_sum = np.zeros(3, dtype=np.float64)
        weighted_sq_sum = np.zeros(3, dtype=np.float64)

        for window in iter_windows(width, height, BLOCK_SIZE):
            h_arr, m_arr, l_arr, p_arr, valid = read_common_block(
                src_h, src_m, src_l, src_p, window
            )

            if not np.any(valid):
                continue

            h_t = transform_values(h_arr)
            m_t = transform_values(m_arr)
            l_t = transform_values(l_arr)

            h_v = np.clip(h_t[valid], clip_low[0], clip_high[0]).astype(np.float64)
            m_v = np.clip(m_t[valid], clip_low[1], clip_high[1]).astype(np.float64)
            l_v = np.clip(l_t[valid], clip_low[2], clip_high[2]).astype(np.float64)
            p_v = p_arr[valid].astype(np.float64)

            X = np.column_stack([h_v, m_v, l_v])

            total_pop += p_v.sum()
            weighted_sum += np.sum(X * p_v[:, None], axis=0)
            weighted_sq_sum += np.sum((X ** 2) * p_v[:, None], axis=0)

    if total_pop <= 0:
        raise ValueError("有效人口权重总和为0。")

    means = weighted_sum / total_pop
    variances = weighted_sq_sum / total_pop - means ** 2
    variances = np.maximum(variances, 0)
    stds = np.sqrt(variances)

    print("人口加权均值：", means)
    print("人口加权标准差：", stds)

    return means.astype(np.float32), stds.astype(np.float32)


def sample_composite_values(clip_low, clip_high, means, stds):
    'Estimate display quantiles from a subsample using Composite = 0.337002 * ZH +\n    0.333600 * ZM + 0.329398 * ZL.\n    '
    print("估计综合图的显示分位数节点...")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l:

        scale = min(TARGET_SIZE / src_h.width, TARGET_SIZE / src_h.height, 1.0)
        h = max(1, int(src_h.height * scale))
        w = max(1, int(src_h.width * scale))

        high = src_h.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(np.float32)
        med = src_m.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(np.float32)
        low = src_l.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(np.float32)

        if src_h.nodata is not None:
            high[np.isclose(high, src_h.nodata)] = np.nan
        if src_m.nodata is not None:
            med[np.isclose(med, src_m.nodata)] = np.nan
        if src_l.nodata is not None:
            low[np.isclose(low, src_l.nodata)] = np.nan

    valid = (
        np.isfinite(high) & (high >= 0) &
        np.isfinite(med) & (med >= 0) &
        np.isfinite(low) & (low >= 0)
    )

    high_t = transform_values(high)
    med_t = transform_values(med)
    low_t = transform_values(low)

    high_c = np.clip(high_t, clip_low[0], clip_high[0])
    med_c = np.clip(med_t, clip_low[1], clip_high[1])
    low_c = np.clip(low_t, clip_low[2], clip_high[2])

    zh = (high_c - means[0]) / stds[0]
    zm = (med_c - means[1]) / stds[1]
    zl = (low_c - means[2]) / stds[2]

    composite = (
        WEIGHT_HIGH * zh +
        WEIGHT_MEDIUM * zm +
        WEIGHT_LOW * zl
    )

    values = composite[valid]

    knots = np.quantile(values, Q_LEVELS).astype(np.float32)

    # Ensure adjacent quantiles are distinct.
    for i in range(1, len(knots)):
        if knots[i] <= knots[i - 1]:
            knots[i] = knots[i - 1] + np.finfo(np.float32).eps

    print("Composite 显示分位节点：")
    print(knots)

    return knots


def process_composite_raster(clip_low, clip_high, means, stds, display_knots):
    'Generate composite accessibility: apply log1p, clip each intensity, calculate\n    z-scores, combine using PCA weights, then map quantiles to 0-1 for display.\n    '
    print("生成综合可达性总图栅格...")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l:

        high = src_h.read(1).astype(np.float32)
        med = src_m.read(1).astype(np.float32)
        low = src_l.read(1).astype(np.float32)
        meta = src_h.meta.copy()

        nodata_h = np.isclose(high, src_h.nodata) if src_h.nodata is not None else np.zeros(high.shape, dtype=bool)
        nodata_m = np.isclose(med, src_m.nodata) if src_m.nodata is not None else np.zeros(med.shape, dtype=bool)
        nodata_l = np.isclose(low, src_l.nodata) if src_l.nodata is not None else np.zeros(low.shape, dtype=bool)

    valid = (
        ~nodata_h & ~nodata_m & ~nodata_l &
        np.isfinite(high) & (high >= 0) &
        np.isfinite(med) & (med >= 0) &
        np.isfinite(low) & (low >= 0)
    )

    high_t = transform_values(high)
    med_t = transform_values(med)
    low_t = transform_values(low)

    high_c = np.clip(high_t, clip_low[0], clip_high[0])
    med_c = np.clip(med_t, clip_low[1], clip_high[1])
    low_c = np.clip(low_t, clip_low[2], clip_high[2])

    zh = (high_c - means[0]) / stds[0]
    zm = (med_c - means[1]) / stds[1]
    zl = (low_c - means[2]) / stds[2]

    composite = (
        WEIGHT_HIGH * zh +
        WEIGHT_MEDIUM * zm +
        WEIGHT_LOW * zl
    ).astype(np.float32)

    norm = np.zeros(composite.shape, dtype=np.float32)

    # Normalize colours using the composite's own quantiles.
    qrank = np.interp(
        composite[valid],
        display_knots,
        Q_POS,
        left=0.0,
        right=1.0
    )

    # Retain the warm-colour mapping.
    norm[valid] = np.power(qrank, DISPLAY_GAMMA)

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
    'Plot global composite accessibility using a Robinson projection, Arial text, no\n    internal title, 180 mm width, 7-pt colour-bar labels and 6-pt ticks.\n    '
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
    needed = [
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        PATH_POP,
        BOUNDARY_GPKG
    ]

    for path in needed:
        if not path.exists():
            raise FileNotFoundError(
                f"文件不存在：{path}"
            )

    # Check alignment of high-, medium-, low-intensity and population rasters.
    check_alignment([
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        PATH_POP
    ])

    try:
        world = load_boundaries()
    except Exception as exc:
        print(
            f"边界加载失败，将不绘制国界："
            f"{exc}"
        )
        world = None

    # 1. Estimate robust clipping bounds for each intensity
    clip_low, clip_high = build_clip_limits()

    # 2. Calculate population-weighted means and standard deviations
    means, stds = compute_population_weighted_stats(
        clip_low,
        clip_high
    )

    # 3. Estimate composite accessibility display quantiles
    display_knots = sample_composite_values(
        clip_low,
        clip_high,
        means,
        stds
    )

    # 4. Generate the composite accessibility raster
    norm, mask, meta = process_composite_raster(
        clip_low,
        clip_high,
        means,
        stds,
        display_knots
    )

    out_svg = (
        OUT_DIR
        / "Global_Composite_Accessibility.svg"
    )

    # 5. Render without an internal title
    render_global(
        data_norm=norm,
        valid_mask=mask,
        out_path=out_svg,
        meta=meta,
        world=world
    )

    print(
        f"\n完成！文件保存在："
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()