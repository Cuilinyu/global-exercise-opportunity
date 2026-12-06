
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import geopandas as gpd
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ============================================================
# 1. Configuration
# ============================================================

RENDER_EXTENT = [-180.0, -90.0, 180.0, 90.0]


# ------------------------------------------------------------
# SDI raster paths
# ------------------------------------------------------------

PATH_HIGH = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_High_Intensity_Sports_accessibility.tif')
)

PATH_MEDIUM = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Medium_Intensity_Sports_accessibility.tif')
)

PATH_LOW = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Low_Intensity_Sports_accessibility.tif')
)


# ------------------------------------------------------------
# National boundaries
# ------------------------------------------------------------

BOUNDARY_GPKG = Path(
    repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg')
)


# ------------------------------------------------------------
# Output paths
# ------------------------------------------------------------

OUT_DIR = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Composite_Rendered1')
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SVG = OUT_DIR / "Global_Composite_SDI.svg"


# ============================================================
# 2. PCA parameters
# ============================================================

WEIGHT_HIGH = 0.338806
WEIGHT_MEDIUM = 0.334024
WEIGHT_LOW = 0.327170

MEAN_HIGH = -0.60080848
MEAN_MEDIUM = -0.99159861
MEAN_LOW = -0.64490887

STD_HIGH = 1.11026585
STD_MEDIUM = 1.50467378
STD_LOW = 1.34217942


# ============================================================
# 2.1 Display-scale correction
# ============================================================
# Retain the original composite SDI calculation.
# Apply this parameter to colour rendering only.
# composite_sdi = High^(wH/stdH) * Medium^(wM/stdM) * Low^(wL/stdL)
# An exponent sum below 1 raises low values; use 1 / DISPLAY_SCALE_EXPONENT to restore the SDI display scale.

DISPLAY_SCALE_EXPONENT = (
    WEIGHT_HIGH / STD_HIGH
    + WEIGHT_MEDIUM / STD_MEDIUM
    + WEIGHT_LOW / STD_LOW
)


# ============================================================
# 3. Zero-value handling
# ============================================================

SDI_EPSILON = 1e-4


# ============================================================
# 4. Map parameters
# ============================================================

# ============================================================
# 4. Common map parameters
# ============================================================

PNG_DPI = 500

# 180 mm × 96.5 mm
FIG_SIZE = (7.087, 3.80)

FONT_FAMILY = "Arial"


COLORBAR_LINEWIDTH = 0.5

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "svg.fonttype": "none"
})


VMIN = 1e-4
VMAX = 2.0

BOUNDARY_COLOR = "#FFFFFF"
BOUNDARY_LINEWIDTH = 0.20
BOUNDARY_ALPHA = 0.75

OCEAN_COLOR = "#EEF5FA"
LAND_COLOR = "#D9D9D9"
COASTLINE_COLOR = "#8F8F8F"
COASTLINE_LINEWIDTH = 0.35
FRAME_COLOR = "#777777"

COLORBAR_TICK_SIZE = 6.0
COLORBAR_LINEWIDTH = 0.5
# ============================================================
# 5. Custom colour map
# ============================================================

def get_custom_cmap(vmin, vmax):
    """
    Use the SDI colour sequence shared by the individual panels:
    purple -> teal -> pale green -> yellow -> orange -> brown
    """

    log_min = np.log10(vmin)
    log_max = np.log10(vmax)
    log_range = log_max - log_min

    split_pos = (0 - log_min) / log_range
    split_pos = np.clip(split_pos, 0.0, 1.0)

    colors = [
    (0.00, "#5E3C99"),
    (split_pos * 0.35, "#158B6A"),
    (split_pos * 0.75, "#8CCF4D"),
    (split_pos, "#FFD22A"),
    (min(split_pos + 0.001, 1.0), "#E98B0C"),
    (1.00, "#6B3200")
]

    return mcolors.LinearSegmentedColormap.from_list(
        "custom_composite_sdi",
        colors
    )

def get_custom_cmap(vmin, vmax):
    'Emphasize low values in purple by changing the colour map only; retain SDI values.'

    color_stops = [
        (1e-4, "#5E3C99"),
        (0.003, "#5E3C99"),
        (0.015, "#7A5AA6"),
        (0.06, "#1B9E77"),
        (0.30, "#A6D854"),
        (1.00, "#FFD92F"),
        (1.001, "#F39C12"),
        (2.00, "#7B3F00"),
    ]

    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    stops = [
        (float(norm(value)), color)
        for value, color in color_stops
        if vmin <= value <= vmax
    ]

    return mcolors.LinearSegmentedColormap.from_list(
        "sdi_low_purple",
        stops,
        N=256
    )


# ============================================================
# 6. Check raster alignment
# ============================================================

def check_raster_alignment(paths):
    with rasterio.open(paths[0]) as ref:
        ref_width = ref.width
        ref_height = ref.height
        ref_crs = ref.crs
        ref_transform = ref.transform

    for path in paths[1:]:
        with rasterio.open(path) as src:
            same_shape = (
                src.width == ref_width
                and src.height == ref_height
            )

            same_crs = src.crs == ref_crs

            same_transform = src.transform.almost_equals(
                ref_transform
            )

            if not (same_shape and same_crs and same_transform):
                raise ValueError(
                    "\n三张SDI栅格没有完全对齐：\n"
                    f"基准：{paths[0]}\n"
                    f"不一致：{path}\n"
                    f"尺寸一致：{same_shape}\n"
                    f"CRS一致：{same_crs}\n"
                    f"Transform一致：{same_transform}"
                )

    print("高、中、低三张SDI栅格网格一致。")


# ============================================================
# 7. Country boundaries
# ============================================================

def load_boundaries():
    boundaries = gpd.read_file(BOUNDARY_GPKG)

    if boundaries.crs is None:
        raise ValueError("国家边界缺少坐标系信息。")

    if boundaries.crs.to_string().upper() != "EPSG:4326":
        boundaries = boundaries.to_crs("EPSG:4326")

    boundaries = boundaries[
        boundaries.geometry.notna()
        & ~boundaries.geometry.is_empty
    ].copy()

    invalid = ~boundaries.geometry.is_valid

    if invalid.any():
        boundaries.loc[invalid, "geometry"] = (
            boundaries.loc[invalid, "geometry"].buffer(0)
        )

    return boundaries


# ============================================================
# 8. Extent window
# ============================================================

def get_window_and_transform(src, extent):
    if extent == [-180.0, -90.0, 180.0, 90.0]:
        return None, src.transform

    minx, miny, maxx, maxy = extent

    window = from_bounds(
        minx,
        miny,
        maxx,
        maxy,
        src.transform
    )

    full_window = rasterio.windows.Window(
        0,
        0,
        src.width,
        src.height
    )

    window = window.intersection(full_window)
    window = window.round_lengths().round_offsets()

    transform = rasterio.windows.transform(
        window,
        src.transform
    )

    return window, transform


# ============================================================
# 9. Read one raster
# ============================================================

def read_raster_data(src, window):
    if window is None:
        masked = src.read(1, masked=True)
    else:
        masked = src.read(1, window=window, masked=True)

    data = np.asarray(
        masked.filled(np.nan),
        dtype=np.float32
    )

    mask_array = np.ma.getmaskarray(masked)

    valid = (
        ~mask_array
        & np.isfinite(data)
    )

    if src.nodata is not None and np.isfinite(src.nodata):
        valid &= ~np.isclose(data, src.nodata)

    # Retain zeros; exclude negative values.
    valid &= data >= 0

    return data, valid


# ============================================================
# 10. Calculate composite SDI
# ============================================================

def calculate_composite_sdi(
    high,
    medium,
    low,
    valid
):
    composite_sdi = np.full(
        high.shape,
        np.nan,
        dtype=np.float32
    )

    if not np.any(valid):
        return composite_sdi

    high_safe = np.maximum(
        high[valid].astype(np.float64),
        SDI_EPSILON
    )

    medium_safe = np.maximum(
        medium[valid].astype(np.float64),
        SDI_EPSILON
    )

    low_safe = np.maximum(
        low[valid].astype(np.float64),
        SDI_EPSILON
    )

    log_high = np.log(high_safe)
    log_medium = np.log(medium_safe)
    log_low = np.log(low_safe)

    z_high = (log_high - MEAN_HIGH) / STD_HIGH
    z_medium = (log_medium - MEAN_MEDIUM) / STD_MEDIUM
    z_low = (log_low - MEAN_LOW) / STD_LOW

    pca_score = (
        WEIGHT_HIGH * z_high
        + WEIGHT_MEDIUM * z_medium
        + WEIGHT_LOW * z_low
    )

    ideal_score = (
        WEIGHT_HIGH * ((0.0 - MEAN_HIGH) / STD_HIGH)
        + WEIGHT_MEDIUM * ((0.0 - MEAN_MEDIUM) / STD_MEDIUM)
        + WEIGHT_LOW * ((0.0 - MEAN_LOW) / STD_LOW)
    )

    composite_values = np.exp(
        pca_score - ideal_score
    )

    composite_sdi[valid] = composite_values.astype(
        np.float32
    )

    return composite_sdi


# ============================================================
# 11. Generate composite SDI and RGBA colours
# ============================================================

def process_composite_data(
    path_high,
    path_medium,
    path_low,
    extent,
    vmin,
    vmax,
    custom_cmap
):
    with rasterio.open(path_high) as src_high, \
         rasterio.open(path_medium) as src_medium, \
         rasterio.open(path_low) as src_low:

        if src_high.crs is None or not src_high.crs.is_geographic:
            raise ValueError(
                "SDI栅格必须为经纬度坐标系，"
                f"当前为：{src_high.crs}"
            )

        window, transform = get_window_and_transform(
            src_high,
            extent
        )

        high, valid_high = read_raster_data(
            src_high,
            window
        )

        medium, valid_medium = read_raster_data(
            src_medium,
            window
        )

        low, valid_low = read_raster_data(
            src_low,
            window
        )

    # Jointly valid area across the three rasters.
    valid = (
        valid_high
        & valid_medium
        & valid_low
    )

    composite_sdi = calculate_composite_sdi(
        high=high,
        medium=medium,
        low=low,
        valid=valid
    )

    valid_composite = (
        valid
        & np.isfinite(composite_sdi)
        & (composite_sdi > 0)
    )

    # --------------------------------------------------------
    # Display-scale handling.
    # Retain composite_sdi for statistical calculations.
    # Use display_sdi only for colours, aligning the composite map's low-value scale with the individual maps.
    # --------------------------------------------------------

    display_sdi = np.full(
        composite_sdi.shape,
        np.nan,
        dtype=np.float32
    )

    display_sdi[valid_composite] = composite_sdi[valid_composite]

    mapped = np.full(
        composite_sdi.shape,
        vmin,
        dtype=np.float32
    )

    mapped[valid_composite] = np.clip(
        display_sdi[valid_composite],
        vmin,
        vmax
    )

    norm = mcolors.LogNorm(
        vmin=vmin,
        vmax=vmax
    )

    rgba = custom_cmap(
        norm(mapped)
    )

    rgba = (
        rgba * 255
    ).astype(np.uint8)

    rgba[..., 3] = np.where(
        valid_composite,
        255,
        0
    ).astype(np.uint8)

    extent_bounds = (
        transform.c,
        transform.c + transform.a * high.shape[1],
        transform.f + transform.e * high.shape[0],
        transform.f
    )

    return (
        rgba,
        extent_bounds,
        composite_sdi,
        display_sdi,
        valid_composite,
        high,
        medium,
        low,
        valid_high,
        valid_medium,
        valid_low
    )


# ============================================================
# 12. Export diagnostics
# ============================================================

def print_input_diagnostics(
    high,
    medium,
    low,
    valid_high,
    valid_medium,
    valid_low
):
    items = [
        ("High", high, valid_high),
        ("Medium", medium, valid_medium),
        ("Low", low, valid_low)
    ]

    print("\n" + "=" * 70)
    print("输入SDI栅格诊断")
    print("=" * 70)

    for name, data, valid in items:
        zero_count = np.sum(
            valid & (data == 0)
        )

        positive_count = np.sum(
            valid & (data > 0)
        )

        low_count = np.sum(
            valid
            & (data > 0)
            & (data <= 0.01)
        )

        print(f"\n{name}")
        print(f"有效像元数：{np.sum(valid):,}")
        print(f"有效0值像元数：{zero_count:,}")
        print(f"有效正值像元数：{positive_count:,}")
        print(f"0 < SDI <= 0.01：{low_count:,}")

    intersection = (
        valid_high
        & valid_medium
        & valid_low
    )

    zero_in_intersection = np.sum(
        intersection
        & (
            (high == 0)
            | (medium == 0)
            | (low == 0)
        )
    )

    print("\n共同有效像元统计：")
    print(f"三张图共同有效像元：{np.sum(intersection):,}")
    print(f"共同有效区域中至少一类为0：{zero_in_intersection:,}")


# ============================================================
# 13. Composite SDI statistics
# ============================================================

def print_composite_statistics(
    composite_sdi,
    display_sdi,
    valid_mask
):
    values = composite_sdi[valid_mask]
    display_values = display_sdi[valid_mask]

    if len(values) == 0:
        print("综合SDI没有有效像元。")
        return

    quantile_levels = [
        0.00,
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
        1.00
    ]

    quantiles = np.quantile(
        values,
        quantile_levels
    )

    display_quantiles = np.quantile(
        display_values,
        quantile_levels
    )

    print("\n" + "=" * 70)
    print("综合SDI统计：原始计算值")
    print("=" * 70)

    labels = [
        "最小值",
        "1%分位数",
        "5%分位数",
        "25%分位数",
        "中位数",
        "75%分位数",
        "95%分位数",
        "99%分位数",
        "最大值"
    ]

    for label, value in zip(labels, quantiles):
        print(f"{label}：{value:.8f}")

    below_one = np.mean(values < 1.0) * 100.0
    above_one = np.mean(values > 1.0) * 100.0
    at_or_below_vmin = np.mean(values <= VMIN) * 100.0

    print(f"有效像元数：{len(values):,}")
    print(f"低于1的像元比例：{below_one:.2f}%")
    print(f"高于1的像元比例：{above_one:.2f}%")
    print(f"低于或等于VMIN的比例：{at_or_below_vmin:.2f}%")

    print("\n" + "=" * 70)
    print("显示层SDI统计：仅用于颜色渲染")
    print("=" * 70)

    for label, value in zip(labels, display_quantiles):
        print(f"{label}：{value:.8f}")

    display_at_or_below_vmin = (
        np.mean(display_values <= VMIN) * 100.0
    )

    print(
        f"显示层低于或等于VMIN的比例："
        f"{display_at_or_below_vmin:.2f}%"
    )

    print(
        f"DISPLAY_SCALE_EXPONENT："
        f"{DISPLAY_SCALE_EXPONENT:.6f}"
    )


# ============================================================
# 14. Draw the map
# ============================================================

def render_map(
    rgba,
    extent_bounds,
    out_path,
    boundaries,
    vmin,
    vmax,
    custom_cmap
):
    'Export a compact hybrid SVG. Retain the Robinson outline, colour-bar\n    outline/ticks/labels and SDI=1 reference line as vectors. Rasterize ocean, land, SDI\n    colours, country boundaries, coastlines and the colour-bar gradient to reduce file\n    size and improve Visio import.\n    '
    projection = ccrs.Robinson()
    data_crs = ccrs.PlateCarree()

    # ========================================================
    # Compression settings.
    # ========================================================
    # Text and outlines remain vector elements; reducing DPI affects raster layers only.
    # At 150 dpi, a 7.087-inch-wide image is approximately 1,063 pixels wide.
    RASTER_DPI = 150

    # Retain SVG tick labels as text.
    plt.rcParams.update({
        "font.family": "Arial",
        "svg.fonttype": "none",
        "axes.unicode_minus": False
    })

    # ========================================================
    # Create the figure.
    # ========================================================
    fig = plt.figure(
        figsize=FIG_SIZE,
        dpi=RASTER_DPI,
        facecolor="#FFFFFF"
    )

    ax = fig.add_subplot(
        1,
        1,
        1,
        projection=projection
    )

    # ========================================================
    # Map extent.
    # ========================================================
    if RENDER_EXTENT == [
        -180.0,
        -90.0,
        180.0,
        90.0
    ]:
        ax.set_global()
    else:
        ax.set_extent(
            RENDER_EXTENT,
            crs=data_crs
        )

    # ========================================================
    # Rasterization threshold.
    # ========================================================
    # Rasterize map elements with zorder below 10.
    # Keep the map outline at zorder 20 to retain vector output.
    ax.set_rasterization_zorder(10)

    # ========================================================
    # Rasterize ocean and land.
    # ========================================================
    ax.set_facecolor(
        OCEAN_COLOR
    )

    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor=OCEAN_COLOR,
        edgecolor="none",
        zorder=0
    )

    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor=LAND_COLOR,
        edgecolor="none",
        zorder=1
    )

    minx, maxx, miny, maxy = extent_bounds

    # ========================================================
    # Rasterize SDI colours.
    # ========================================================
    ax.imshow(
        rgba,
        extent=(
            minx,
            maxx,
            miny,
            maxy
        ),
        origin="upper",
        transform=data_crs,
        interpolation="nearest",

        # Raster sampling resolution.
        # Use 1200 samples for the 180-mm-wide map.
        regrid_shape=1200,

        zorder=2
    )

    # ========================================================
    # Rasterize country boundaries.
    # ========================================================
    local_boundaries = boundaries.cx[
        minx:maxx,
        miny:maxy
    ]

    if not local_boundaries.empty:
        ax.add_geometries(
            local_boundaries.geometry,
            crs=data_crs,
            facecolor="none",
            edgecolor=BOUNDARY_COLOR,
            linewidth=BOUNDARY_LINEWIDTH,
            alpha=BOUNDARY_ALPHA,
            zorder=3
        )

    # ========================================================
    # Rasterize coastlines.
    # ========================================================
    ax.coastlines(
        resolution="110m",
        color=COASTLINE_COLOR,
        linewidth=COASTLINE_LINEWIDTH,
        zorder=4
    )

    # ========================================================
    # Retain the Robinson outline as a vector.
    # ========================================================
    try:
        geo_spine = ax.spines["geo"]

        geo_spine.set_edgecolor(
            FRAME_COLOR
        )

        geo_spine.set_linewidth(
            0.8
        )

        # Above the rasterization threshold.
        geo_spine.set_zorder(
            20
        )

        geo_spine.set_rasterized(
            False
        )

    except KeyError:
        pass

    # Hide map coordinate ticks.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")

    # ========================================================
    # Colour bar.
    # ========================================================
    norm = mcolors.LogNorm(
        vmin=vmin,
        vmax=vmax
    )

    sm = plt.cm.ScalarMappable(
        cmap=custom_cmap,
        norm=norm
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

    # Omit the colour-bar title.
    cbar.set_label("")

    colorbar_ticks = [
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1.0
    ]

    colorbar_ticks = [
        value
        for value in colorbar_ticks
        if vmin <= value <= vmax
    ]

    cbar.set_ticks(
        colorbar_ticks
    )

    tick_labels = {
        1e-4: r"$10^{-4}$",
        1e-3: r"$10^{-3}$",
        1e-2: r"$10^{-2}$",
        1e-1: r"$10^{-1}$",
        1.0: r"$10^{0}$"
    }

    cbar.set_ticklabels([
        tick_labels[value]
        for value in colorbar_ticks
    ])

    cbar.ax.tick_params(
        axis="x",
        labelsize=COLORBAR_TICK_SIZE,
        pad=1.5,
        length=2.5,
        width=0.5
    )

    # ========================================================
    # Rasterize the colour gradient.
    # ========================================================
    if getattr(
        cbar,
        "solids",
        None
    ) is not None:
        cbar.solids.set_rasterized(
            True
        )

    # ========================================================
    # Retain the colour-bar outline as a vector.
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

    # ========================================================
    # Retain colour-bar tick labels as text.
    # ========================================================
    for label in cbar.ax.get_xticklabels():
        label.set_rasterized(
            False
        )

    # Retain colour-bar ticks as vectors.
    for tick in cbar.ax.xaxis.get_major_ticks():
        tick.tick1line.set_rasterized(
            False
        )
        tick.tick2line.set_rasterized(
            False
        )

    # ========================================================
    # Draw the SDI=1 reference line once as a vector.
    # ========================================================
    ideal_line = cbar.ax.axvline(
        1.0,
        color="black",
        linewidth=0.8,
        linestyle="--",
        alpha=0.9,
        zorder=20
    )

    ideal_line.set_rasterized(
        False
    )

    # ========================================================
    # Page layout.
    # ========================================================
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.105
    )

    # ========================================================
    # Save a compressed SVG.
    # ========================================================
    fig.savefig(
        out_path,
        format="svg",
        facecolor="#FFFFFF",
        edgecolor="none",

        # Set the resolution of embedded raster layers.
        dpi=RASTER_DPI
    )

    plt.close(fig)

    print(
        f"✅ 已保存压缩SVG：{out_path}"
    )
# ============================================================
# 15. Main workflow
# ============================================================
def main():
    print(
        f"===== 当前渲染范围："
        f"{RENDER_EXTENT} ====="
    )

    required_files = [
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        BOUNDARY_GPKG
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"文件不存在：{path}"
            )

    check_raster_alignment([
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW
    ])

    print("加载国家边界……")

    boundaries = load_boundaries()

    custom_cmap = get_custom_cmap(
        VMIN,
        VMAX
    )

    print("\n===== 计算综合 SDI =====")

    (
        rgba,
        extent_bounds,
        composite_sdi,
        display_sdi,
        valid_composite,
        high,
        medium,
        low,
        valid_high,
        valid_medium,
        valid_low
    ) = process_composite_data(
        path_high=PATH_HIGH,
        path_medium=PATH_MEDIUM,
        path_low=PATH_LOW,
        extent=RENDER_EXTENT,
        vmin=VMIN,
        vmax=VMAX,
        custom_cmap=custom_cmap
    )

    print_input_diagnostics(
        high=high,
        medium=medium,
        low=low,
        valid_high=valid_high,
        valid_medium=valid_medium,
        valid_low=valid_low
    )

    print_composite_statistics(
        composite_sdi=composite_sdi,
        display_sdi=display_sdi,
        valid_mask=valid_composite
    )

    render_map(
        rgba=rgba,
        extent_bounds=extent_bounds,
        out_path=OUT_SVG,
        boundaries=boundaries,
        vmin=VMIN,
        vmax=VMAX,
        custom_cmap=custom_cmap
    )

    print(
        f"\n全部完成！结果保存在：\n"
        f"{OUT_DIR}"
    )

if __name__ == "__main__":
    main()

