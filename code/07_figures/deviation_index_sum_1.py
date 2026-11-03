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
# 1. 配置区
# ============================================================

RENDER_EXTENT = [-180.0, -90.0, 180.0, 90.0]


# ------------------------------------------------------------
# SDI栅格路径
# ------------------------------------------------------------

PATH_HIGH = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_High_Intensity_Sports_accessibility.tif"
)

PATH_MEDIUM = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_Medium_Intensity_Sports_accessibility.tif"
)

PATH_LOW = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_Low_Intensity_Sports_accessibility.tif"
)


# ------------------------------------------------------------
# 国家边界
# ------------------------------------------------------------

BOUNDARY_GPKG = Path(
    "/mnt/orico2/fyz_zrh/experience_new/data/"
    "global_country_boundaries1.gpkg"
)


# ------------------------------------------------------------
# 输出路径
# ------------------------------------------------------------

OUT_DIR = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/"
    "Global_Composite_Rendered1"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SVG = OUT_DIR / "Global_Composite_SDI.svg"


# ============================================================
# 2. PCA参数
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
# 2.1 显示层尺度校正参数
# ============================================================
# 原始综合SDI计算本身不改。
# 这个参数只用于地图颜色渲染：
# composite_sdi = High^(wH/stdH) * Medium^(wM/stdM) * Low^(wL/stdL)
# 因为指数和小于1，低值会被抬高，所以显示时用 1 / DISPLAY_SCALE_EXPONENT 拉回原始SDI尺度。

DISPLAY_SCALE_EXPONENT = (
    WEIGHT_HIGH / STD_HIGH
    + WEIGHT_MEDIUM / STD_MEDIUM
    + WEIGHT_LOW / STD_LOW
)


# ============================================================
# 3. 0值处理
# ============================================================

SDI_EPSILON = 1e-4


# ============================================================
# 4. 地图参数
# ============================================================

# ============================================================
# 4. Nature Cities 统一地图参数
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
# 5. 自定义色带
# ============================================================

def get_custom_cmap(vmin, vmax):
    """
    与分图一致的SDI配色方案：
    紫 → 青绿 → 浅绿 → 黄 → 橙 → 棕褐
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
    """低值紫色强化版；仅修改颜色映射，不修改SDI数值。"""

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
# 6. 栅格对齐检查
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
# 7. 国家边界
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
# 8. 范围窗口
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
# 9. 读取单张栅格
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

    # 0值保留，负值排除
    valid &= data >= 0

    return data, valid


# ============================================================
# 10. 综合SDI计算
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
# 11. 生成综合SDI并渲染RGBA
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

    # 三张图共同有效区域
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
    # 关键修改：
    # 原始 composite_sdi 不改，只用于统计。
    # display_sdi 只用于颜色渲染，让总图低值回到分图的SDI颜色尺度。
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
# 12. 输出诊断信息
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
# 13. 综合SDI统计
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
# 14. 地图绘制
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
    """
    输出压缩型混合SVG地图。

    保持矢量：
    1. Robinson椭圆外框；
    2. 色度条外框；
    3. 色度条刻度线；
    4. 色度条刻度文字；
    5. SDI=1基准虚线。

    栅格化：
    1. 海洋和陆地底图；
    2. SDI颜色栅格；
    3. 国家边界；
    4. 海岸线；
    5. 色度条颜色渐变。

    这样可以显著缩小SVG，并避免导入Visio后图层错位。
    """
    projection = ccrs.Robinson()
    data_crs = ccrs.PlateCarree()

    # ========================================================
    # 压缩参数
    # ========================================================
    # 文字和边框仍为矢量，因此降低DPI不会影响文字清晰度。
    # 150 dpi对应7.087英寸宽时约1063像素。
    RASTER_DPI = 150

    # 确保SVG中的刻度文字保留为文字
    plt.rcParams.update({
        "font.family": "Arial",
        "svg.fonttype": "none",
        "axes.unicode_minus": False
    })

    # ========================================================
    # 建立画布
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
    # 地图范围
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
    # 栅格化层级
    # ========================================================
    # zorder低于10的地图内容统一栅格化。
    # 地图外框设置为20，因此外框仍为矢量。
    ax.set_rasterization_zorder(10)

    # ========================================================
    # 海洋和陆地：栅格化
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
    # SDI颜色栅格：栅格化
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

        # 原来为2400，文件体积很大。
        # 1200足够用于180 mm宽论文地图。
        regrid_shape=1200,

        zorder=2
    )

    # ========================================================
    # 国家边界：一并栅格化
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
    # 海岸线：一并栅格化
    # ========================================================
    ax.coastlines(
        resolution="110m",
        color=COASTLINE_COLOR,
        linewidth=COASTLINE_LINEWIDTH,
        zorder=4
    )

    # ========================================================
    # Robinson椭圆外框：保持矢量
    # ========================================================
    try:
        geo_spine = ax.spines["geo"]

        geo_spine.set_edgecolor(
            FRAME_COLOR
        )

        geo_spine.set_linewidth(
            0.8
        )

        # 高于栅格化阈值
        geo_spine.set_zorder(
            20
        )

        geo_spine.set_rasterized(
            False
        )

    except KeyError:
        pass

    # 不显示地图坐标刻度
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")

    # ========================================================
    # 色度条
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

    # 不显示色度条标题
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
    # 色度条渐变：栅格化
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
    # 色度条外框：保持矢量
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
    # 色度条刻度文字：保持矢量
    # ========================================================
    for label in cbar.ax.get_xticklabels():
        label.set_rasterized(
            False
        )

    # 色度条刻度线保持矢量
    for tick in cbar.ax.xaxis.get_major_ticks():
        tick.tick1line.set_rasterized(
            False
        )
        tick.tick2line.set_rasterized(
            False
        )

    # ========================================================
    # SDI=1基准虚线：只绘制一次并保持矢量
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
    # 页面布局
    # ========================================================
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.105
    )

    # ========================================================
    # 输出压缩SVG
    # ========================================================
    fig.savefig(
        out_path,
        format="svg",
        facecolor="#FFFFFF",
        edgecolor="none",

        # 控制SVG内部嵌入位图的实际分辨率
        dpi=RASTER_DPI
    )

    plt.close(fig)

    print(
        f"✅ 已保存压缩SVG：{out_path}"
    )
# ============================================================
# 15. 主程序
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
