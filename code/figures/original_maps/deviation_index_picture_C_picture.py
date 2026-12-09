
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


# Configuration

# 1. Map extent
RENDER_EXTENT = [-180.0, -90.0, 180.0, 90.0]  # Test the global extent.

# 2. File path configuration
PATH_HIGH = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_High_Intensity_Sports_accessibility.tif')
)

PATH_MEDIUM = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Medium_Intensity_Sports_accessibility.tif')
)

PATH_LOW = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Low_Intensity_Sports_accessibility.tif')
)

BOUNDARY_GPKG = Path(
    repository_path('inputs/raw/data/global_country_boundaries_china_clipped.gpkg')
)

OUT_DIR = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Rendered_With_Boundaries')
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 3. Rendering parameters
# ============================================================
# Common figure output settings.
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

# Elliptical map outline.
OCEAN_COLOR = "#EEF5FA"
LAND_COLOR = "#D9D9D9"
COASTLINE_COLOR = "#8F8F8F"
COASTLINE_LINEWIDTH = 0.35
FRAME_COLOR = "#777777"



# ==========================================


def get_custom_cmap(vmin, vmax):
    'Create an SDI colour map: purple, teal, light green, yellow, orange and brown.'

    log_min = np.log10(vmin)
    log_max = np.log10(vmax)
    log_range = log_max - log_min

    split_pos = (0 - log_min) / log_range
    split_pos = np.clip(split_pos, 0.0, 1.0)

    colors = [
        (0.00, "#5E3C99"),                 # Deep purple: very low values.
        (split_pos * 0.35, "#1B9E77"),    # Teal.
        (split_pos * 0.75, "#A6D854"),    # Light green.
        (split_pos, "#FFD92F"),           # Benchmark 1.0: bright yellow.
        (min(split_pos + 0.001, 1.0), "#F39C12"),  # Values just above 1: orange.
        (1.00, "#7B3F00")                 # High values: dark brown.
    ]

    return mcolors.LinearSegmentedColormap.from_list(
        "custom_deviation_new",
        colors
    )

def get_window_and_transform(src, extent):
    'Return the raster window for the map extent.'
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
    'Read, crop and convert the raster to RGBA.'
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