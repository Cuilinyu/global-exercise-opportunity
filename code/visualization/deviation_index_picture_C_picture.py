import numpy as np
import rasterio
from rasterio.windows import from_bounds
import geopandas as gpd
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ================= 配置区 =================

# 1. 渲染范围控制
RENDER_EXTENT = [-180.0, -90.0, 180.0, 90.0]  # 全球范围测试

# 2. 文件路径配置
PATH_HIGH = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_High_Intensity_Sports_accessibility.tif"
)

PATH_MEDIUM = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_Medium_Intensity_Sports_accessibility.tif"
)

PATH_LOW = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/Global_Result/"
    "Global_Deviation_Low_Intensity_Sports_accessibility.tif"
)

BOUNDARY_GPKG = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "global_country_boundaries1.gpkg"
)

OUT_DIR = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "UrbanRural_Deviation_Index_Global/"
    "Global_Rendered_With_Boundaries"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 3. 渲染核心参数
# ============================================================
# Nature Cities 统一输出参数
# ============================================================

PNG_DPI = 300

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
})

COLORBAR_LABEL_SIZE = 10
COLORBAR_TICK_SIZE = 9
VMIN = 1e-4
VMAX = 2.0

NODATA_COLOR = "#FFFFFF"

BOUNDARY_COLOR = "#FFFFFF"
BOUNDARY_LINEWIDTH = 0.20
BOUNDARY_ALPHA = 0.75

# 椭圆形地图底图
OCEAN_COLOR = "#EEF5FA"
LAND_COLOR = "#D9D9D9"
COASTLINE_COLOR = "#8F8F8F"
COASTLINE_LINEWIDTH = 0.35
FRAME_COLOR = "#777777"



# ==========================================


def get_custom_cmap(vmin, vmax):
    """
    新SDI配色方案（非蓝红体系）
    紫 → 青绿 → 浅绿 → 黄 → 橙 → 棕褐
    """

    log_min = np.log10(vmin)
    log_max = np.log10(vmax)
    log_range = log_max - log_min

    split_pos = (0 - log_min) / log_range
    split_pos = np.clip(split_pos, 0.0, 1.0)

    colors = [
        (0.00, "#5E3C99"),                 # 深紫（极低值）
        (split_pos * 0.35, "#1B9E77"),    # 青绿
        (split_pos * 0.75, "#A6D854"),    # 浅绿
        (split_pos, "#FFD92F"),           # 1.0基准（亮黄）
        (min(split_pos + 0.001, 1.0), "#F39C12"),  # 刚>1（橙）
        (1.00, "#7B3F00")                 # 高值（深棕）
    ]

    return mcolors.LinearSegmentedColormap.from_list(
        "custom_deviation_new",
        colors
    )

def get_window_and_transform(src, extent):
    """根据地图范围获取栅格读取窗口。"""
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


def process_data_block(
    path: Path,
    extent: list,
    vmin: float,
    vmax: float,
    custom_cmap
):
    """读取、裁剪并转换为RGBA图像。"""
    with rasterio.open(path) as src:

        if src.crs is None or not src.crs.is_geographic:
            raise ValueError(
                f"输入栅格必须为经纬度坐标系，当前为：{src.crs}"
            )

        window, transform = get_window_and_transform(
            src,
            extent
        )

        if window is None:
            data = src.read(1).astype(np.float32)
        else:
            data = src.read(
                1,
                window=window
            ).astype(np.float32)

        if src.nodata is not None:
            is_nodata = np.isclose(
                data,
                src.nodata
            )
        else:
            is_nodata = np.isnan(data)

        is_valid_data = (
            ~is_nodata
            & np.isfinite(data)
        )

        data_mapped = np.copy(data)

        data_mapped[data_mapped < vmin] = vmin
        data_mapped[data_mapped > vmax] = vmax

        norm = mcolors.LogNorm(
            vmin=vmin,
            vmax=vmax
        )

        rgba = custom_cmap(
            norm(data_mapped)
        )

        rgba = (
            rgba * 255
        ).astype(np.uint8)

        rgba[..., 3] = 255
        rgba[~is_valid_data, 3] = 0

        extent_bounds = (
            transform.c,
            transform.c + transform.a * data.shape[1],
            transform.f + transform.e * data.shape[0],
            transform.f
        )

        return rgba, extent_bounds


def render_map(
    rgba: np.ndarray,
    extent_bounds: tuple,
    out_path: Path,
    boundaries: gpd.GeoDataFrame,
    vmin: float,
    vmax: float,
    custom_cmap
):
    """
    使用Robinson投影输出SVG地图。

    最终图仅保留：
    1. 地图主体；
    2. 国家边界和海岸线；
    3. 椭圆形外框；
    4. 无文字连续色度条。

    不保留标题、色度条标题、刻度或任何文字信息。
    """
    projection = ccrs.Robinson()
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(
        figsize=FIG_SIZE,
        dpi=PNG_DPI,
        facecolor="#FFFFFF"
    )

    ax = fig.add_subplot(
        1,
        1,
        1,
        projection=projection
    )

    # --------------------------------------------------------
    # 1. 地图范围
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 2. 海洋与陆地底图
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 3. 栅格数据
    # --------------------------------------------------------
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

        # 避免连续像元被额外平滑
        interpolation="nearest",

        # 提高Robinson重投影后的显示精度
        regrid_shape=2400,

        # 地图主体保留为嵌入式栅格
        rasterized=True,
        zorder=2
    )

    # --------------------------------------------------------
    # 4. 国家边界
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 5. 海岸线
    # --------------------------------------------------------
    ax.coastlines(
        resolution="110m",
        color=COASTLINE_COLOR,
        linewidth=COASTLINE_LINEWIDTH,
        zorder=4
    )

    # --------------------------------------------------------
    # 6. 椭圆形地图外框
    # --------------------------------------------------------
    try:
        ax.spines["geo"].set_edgecolor(
            FRAME_COLOR
        )
        ax.spines["geo"].set_linewidth(
            0.8
        )
    except KeyError:
        pass

    ax.set_xticks([])
    ax.set_yticks([])

    # --------------------------------------------------------
    # 色度条
    # --------------------------------------------------------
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

    # SDI = 1理想值
    cbar.ax.axvline(
        1.0,
        color="black",
        linewidth=0.8,
        linestyle="--",
        alpha=0.9
    )

    cbar.outline.set_linewidth(
        COLORBAR_LINEWIDTH
    )
    # --------------------------------------------------------
    # 8. 页面布局
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.105
    )

    fig.savefig(
        out_path,
        format="svg",
        facecolor="#FFFFFF",
        edgecolor="none",
        dpi=PNG_DPI
    )

    plt.close(fig)

    print(f"✅ 已保存：{out_path.name}")


def main():
    print(
        f"===== 当前渲染范围: {RENDER_EXTENT} ====="
    )

    for path in (
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        BOUNDARY_GPKG
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"文件不存在：{path}"
            )

    print("加载国家边界...")

    boundaries = gpd.read_file(
        BOUNDARY_GPKG
    )

    if boundaries.crs is None:
        raise ValueError(
            "国家边界文件缺少坐标系信息。"
        )

    if boundaries.crs.to_string() != "EPSG:4326":
        boundaries = boundaries.to_crs(
            "EPSG:4326"
        )

    custom_cmap = get_custom_cmap(
        VMIN,
        VMAX
    )

    tasks = [
        (
            PATH_HIGH,
            "High_Intensity_Deviation.svg"
        ),
        (
            PATH_MEDIUM,
            "Medium_Intensity_Deviation.svg"
        ),
        (
            PATH_LOW,
            "Low_Intensity_Deviation.svg"
        )
    ]

    print("\n===== 开始渲染地图 =====")

    for path, filename in tasks:

        if RENDER_EXTENT != [
            -180.0,
            -90.0,
            180.0,
            90.0
        ]:
            filename = filename.replace(
                ".svg",
                "_Regional.svg"
            )

        rgba, extent_bounds = process_data_block(
            path=path,
            extent=RENDER_EXTENT,
            vmin=VMIN,
            vmax=VMAX,
            custom_cmap=custom_cmap
        )

        render_map(
            rgba=rgba,
            extent_bounds=extent_bounds,
            out_path=OUT_DIR / filename,
            boundaries=boundaries,
            vmin=VMIN,
            vmax=VMAX,
            custom_cmap=custom_cmap
        )

    print(
        f"\n🎉 SVG渲染完成！结果保存在：{OUT_DIR}"
    )

if __name__ == "__main__":
    main()