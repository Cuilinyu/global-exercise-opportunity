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


# ================= 配置区 =================
PATH_HIGH = Path("/home/storageSDA1/fyz_zrh/experience_new/result/distribution_map_corrected/Global_High_Intensity_Sports_accessibility.tif")
PATH_MEDIUM = Path("/home/storageSDA1/fyz_zrh/experience_new/result/distribution_map_corrected/Global_Medium_Intensity_Sports_accessibility.tif")
PATH_LOW = Path("/home/storageSDA1/fyz_zrh/experience_new/result/distribution_map_corrected/Global_Low_Intensity_Sports_accessibility.tif")
# 使用你前面已经生成好的、与可达性栅格对齐的人口栅格
PATH_POP = Path("/home/storageSDA1/fyz_zrh/experience_new/data/population_data/population_aligned_Global_accessibility.tif")

BOUNDARY_GPKG = Path("/home/storageSDA1/fyz_zrh/experience_new/data/global_country_boundaries1.gpkg")

OUT_DIR = Path("/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_nature_vivid_composite")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Nature Cities 统一输出参数
# ============================================================

PNG_DPI = 300

# 单张地图统一按 180 mm 宽输出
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
})


# PCA 得到的综合权重（你已经拟合出的结果）
WEIGHT_HIGH = 0.337002
WEIGHT_MEDIUM = 0.333600
WEIGHT_LOW = 0.329398

# 分块大小（用于人口加权均值/标准差计算）
BLOCK_SIZE = 1024

# 稳健截断参数（与前面权重拟合逻辑保持一致）
LOWER_Q = 0.001
UPPER_Q = 0.999

# 用于估计综合图显示分位数的抽样大小
TARGET_SIZE = 1200

# 全局分位节点（用于颜色映射）
Q_LEVELS = np.array([0.00, 0.01, 0.05, 0.15, 0.35, 0.60, 0.82, 0.94, 0.99, 1.00], dtype=np.float32)
Q_POS = np.linspace(0, 1, len(Q_LEVELS), dtype=np.float32)

# 为了保持整体“偏暖、偏生动”的视觉风格
DISPLAY_GAMMA = 0.55

# 底图样式
OCEAN_COLOR = "#EEF5FA"
LAND_COLOR = "#D9D9D9"
COASTLINE_COLOR = "#8F8F8F"
FRAME_COLOR = "#777777"
BORDER_COLOR = "#FFFFFF"
# ==========================================


def get_blue_red_cmap():
    colors = [
        (0.00, "#0A92F3"),  # 蓝
        (0.18, "#4DD0E1"),  # 青
        (0.35, "#AED581"),  # 浅绿
        (0.53, "#FFFF00"),  # 黄
        (0.72, "#FF9800"),  # 橙
        (1.00, "#D32F2F")   # 红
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
    """
    可达性按照方案一，先做 log1p 变换。
    """
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (out >= 0)
    out[valid] = np.log1p(out[valid])
    out[~valid] = np.nan
    return out


def check_alignment(paths):
    """
    检查高/中/低强度以及人口栅格是否完全对齐
    """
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
    """
    读取四张栅格共同有效像元：
    高强度、中强度、低强度、人口
    """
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
    """
    为单个栅格抽样，用于估计每个强度的 log1p 全局分位数上下限
    """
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
    """
    为高/中/低三个强度分别计算 log1p 后的稳健上下限
    """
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
    """
    用人口权重计算三种强度的：
    - log1p 后并经过 clip 的均值
    - log1p 后并经过 clip 的标准差

    这样与前面 PCA 权重拟合逻辑一致。
    """
    print("计算三种强度的全球人口加权均值和标准差...")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l, \
         rasterio.open(PATH_POP) as src_p:

        width = src_h.width
        height = src_h.height

        # 第一遍：均值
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
    """
    用下采样估计综合图的显示分位节点。
    这里的综合值使用方案一：
    Composite = 0.337002 * ZH + 0.333600 * ZM + 0.329398 * ZL
    """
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

    # 防止相邻分位点相等
    for i in range(1, len(knots)):
        if knots[i] <= knots[i - 1]:
            knots[i] = knots[i - 1] + np.finfo(np.float32).eps

    print("Composite 显示分位节点：")
    print(knots)

    return knots


def process_composite_raster(clip_low, clip_high, means, stds, display_knots):
    """
    生成综合总图：
    1) 三种强度分别 log1p
    2) 各自 clip
    3) 各自标准化 z-score
    4) 按 PCA 权重综合
    5) 再做分位映射到 0~1 以用于绘图
    """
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

    # 使用 composite 自身的分位点来做显示归一化
    qrank = np.interp(
        composite[valid],
        display_knots,
        Q_POS,
        left=0.0,
        right=1.0
    )

    # 保留原先“更生动、更偏暖”的视觉风格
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
    """
    绘制 Nature Cities 风格的全球综合可达性地图。

    统一规则：
    - Robinson 投影
    - 不设置图内标题
    - Arial 字体
    - 180 mm 宽统一尺寸
    - 色条标签 7 pt
    - 色条刻度 6 pt
    """
    cmap = get_blue_red_cmap()

    rgba = (
        cmap(data_norm) * 255
    ).astype(np.uint8)

    rgba[..., 3] = np.where(
        valid_mask,
        255,
        0
    ).astype(np.uint8)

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

    # 海洋背景
    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor=OCEAN_COLOR,
        edgecolor="none",
        zorder=0
    )

    # 陆地背景
    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor=LAND_COLOR,
        edgecolor="none",
        zorder=1
    )

    # 综合可达性栅格
    ax.imshow(
        rgba,
        origin="upper",
        extent=get_extent(meta),
        transform=ccrs.PlateCarree(),
        interpolation="bilinear",
        regrid_shape=1800,
        zorder=2
    )

    # 国家边界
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

    # 海岸线
    ax.coastlines(
        resolution="110m",
        color=COASTLINE_COLOR,
        linewidth=0.35,
        zorder=4
    )

    # Robinson 投影外框
    try:
        ax.spines["geo"].set_edgecolor(
            FRAME_COLOR
        )
        ax.spines["geo"].set_linewidth(0.8)
    except KeyError:
        pass

    # 不设置 ax.set_title()

    # --------------------------------------------------------
    # 色度条
    # --------------------------------------------------------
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

    cbar.set_label(
        "Composite accessibility intensity",
        fontsize=COLORBAR_LABEL_SIZE,
        fontweight="normal",
        labelpad=3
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

    cbar.ax.tick_params(
        axis="x",
        labelsize=COLORBAR_TICK_SIZE,
        pad=1.5,
        length=2.5,
        width=0.5
    )

    cbar.outline.set_linewidth(
        COLORBAR_LINEWIDTH
    )

    # 删除标题后，地图向上扩展
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.12
    )

    fig.savefig(
        out_path,
        dpi=PNG_DPI,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"已保存：{out_path}")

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

    # 检查高、中、低强度以及人口栅格是否对齐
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

    # 1. 估计三种强度各自的稳健截断范围
    clip_low, clip_high = build_clip_limits()

    # 2. 计算人口加权均值和标准差
    means, stds = compute_population_weighted_stats(
        clip_low,
        clip_high
    )

    # 3. 估计综合可达性的显示分位节点
    display_knots = sample_composite_values(
        clip_low,
        clip_high,
        means,
        stds
    )

    # 4. 生成综合可达性栅格
    norm, mask, meta = process_composite_raster(
        clip_low,
        clip_high,
        means,
        stds,
        display_knots
    )

    out_png = (
        OUT_DIR
        / "Global_Composite_Accessibility.png"
    )

    # 5. 渲染，不再传入标题
    render_global(
        data_norm=norm,
        valid_mask=mask,
        out_path=out_png,
        meta=meta,
        world=world
    )

    print(
        f"\n完成！文件保存在："
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()