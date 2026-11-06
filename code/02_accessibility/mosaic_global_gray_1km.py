#!/usr/bin/env python3
"""
Mosaic global grayscale accessibility rasters to a 1km x 1km grid,
and export a colorized product.

Default workflow:
1. Recursively find GeoTIFF files under an input root.
2. Reproject and mosaic to a global equal-area CRS (EPSG:6933).
3. Export float32 grayscale GeoTIFF.
4. Normalize grayscale to uint8 and attach a matplotlib colormap.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import transform as window_transform
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# Folder configuration (put at the top for quick editing).
DEFAULT_INPUT_ROOT = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/Population accessibility_gray/Global"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/distribution_map_corrected"
)
BOUNDARY_GPKG = Path("/home/storageSDA1/fyz_zrh/experience_new/data/global_country_boundaries1.gpkg")

DEFAULT_PATTERN_LOW_INTENSITY = "Low_Intensity_Sports_accessibility.tif"
DEFAULT_PATTERN_MEDIUM_INTENSITY = "Medium_Intensity_Sports_accessibility.tif"
DEFAULT_PATTERN_HIGH_INTENSITY = "High_Intensity_Sports_accessibility.tif"

DEFAULT_PREFIX_LOW_INTENSITY = "global_no_grass_low_intensity_1km"
DEFAULT_PREFIX_MEDIUM_INTENSITY = "global_no_grass_medium_intensity_1km"
DEFAULT_PREFIX_HIGH_INTENSITY = "global_no_grass_high_intensity_1km"

# Use turbo as the default colour map.
DEFAULT_CMAP = "vivid_red" 
DEFAULT_GAMMA = 0.6
DEFAULT_VALUE_TRANSFORM = "none"
DEFAULT_REPROJECT_RESAMPLING = "nearest"

INTENSITY_PRESETS: dict[str, tuple[str, str]] = {
    "low": (DEFAULT_PATTERN_LOW_INTENSITY, DEFAULT_PREFIX_LOW_INTENSITY),
    "medium": (DEFAULT_PATTERN_MEDIUM_INTENSITY, DEFAULT_PREFIX_MEDIUM_INTENSITY),
    "high": (DEFAULT_PATTERN_HIGH_INTENSITY, DEFAULT_PREFIX_HIGH_INTENSITY),
}
GENERATED_SUFFIXES = (
    "_gray_float32.tif",
    "_colorized_uint8.tif",
    "_preview.png",
    "_tmp_mask.tif",
)


def find_tifs(input_root: Path, pattern: str) -> list[Path]:
    files = sorted(input_root.rglob(pattern))
    return [p for p in files if p.is_file()]


def describe_tile_path(tile_path: Path, input_root: Path) -> str:
    """Return a human-readable label like 'Country / City'."""
    try:
        relative_parts = tile_path.relative_to(input_root).parts
    except ValueError:
        relative_parts = tile_path.parts

    if len(relative_parts) >= 3:
        return f"{relative_parts[0]} / {relative_parts[1]}"
    if len(relative_parts) == 2:
        return f"{relative_parts[0]} / {relative_parts[1]}"
    if len(relative_parts) == 1:
        return relative_parts[0]
    return tile_path.name


def get_preview_cmap(cmap_name: str):
    """Return a matplotlib colormap object."""
    if cmap_name == "vivid_red":
        return LinearSegmentedColormap.from_list(
            "vivid_red",
            [
                "#a936f1",  # Lowest valid value: bright purple, replacing #8f8f8f.
                "#f6d58a",  # medium-low: warm yellow
                "#fdae61",  # medium: orange
                "#f46d43",  # medium-high: strong orange-red
                "#d73027",  # high: vivid red
                "#7f0000",  # very high: deep red
            ],
            N=256,
        )
    # Load standard colour maps (e.g. turbo, rainbow) from matplotlib.
    return cm.get_cmap(cmap_name, 256)


def detect_country_column(gdf: gpd.GeoDataFrame) -> str:
    preferred = ["gaul0_name", "disp_en", "World_Country", "NAME", "Country", "ADMIN", "name"]
    for col in preferred:
        if col in gdf.columns:
            return col

    text_cols = [col for col in gdf.columns if gdf[col].dtype == "object"]
    if not text_cols:
        raise ValueError("No usable country-name column found in boundary data.")
    return text_cols[0]


def load_world_boundary() -> gpd.GeoDataFrame:
    boundary = gpd.read_file(BOUNDARY_GPKG)

    if boundary.crs is None:
        boundary = boundary.set_crs("EPSG:4326")

    country_col = detect_country_column(boundary)
    boundary = boundary[[country_col, "geometry"]].dropna(subset=["geometry"])

    invalid_mask = ~boundary.geometry.is_valid
    if invalid_mask.any():
        boundary.loc[invalid_mask, "geometry"] = boundary.loc[invalid_mask, "geometry"].buffer(0)

    parts = boundary.explode(index_parts=False, ignore_index=True)
    b = parts.bounds
    parts["_w"] = b.maxx - b.minx
    parts["_h"] = b.maxy - b.miny
    minx, miny, maxx, maxy = parts.total_bounds
    world_w = maxx - minx
    world_h = maxy - miny
    artifact_mask = (parts["_w"] > world_w * 0.75) & (parts["_h"] < world_h * 0.015)
    parts = parts.loc[~artifact_mask, [country_col, "geometry"]]

    boundary = parts.dissolve(by=country_col, as_index=False)

    if boundary.crs is None:
        boundary = boundary.set_crs("EPSG:4326")
    elif boundary.crs.to_string().upper() != "EPSG:4326":
        boundary = boundary.to_crs("EPSG:4326")

    parts_ll = boundary.explode(index_parts=False, ignore_index=True)
    b_ll = parts_ll.bounds
    parts_ll["_w_ll"] = b_ll.maxx - b_ll.minx
    parts_ll["_h_ll"] = b_ll.maxy - b_ll.miny
    # Use the equal-area CRS EPSG:6933 for area filtering.
    parts_ll_metric = parts_ll.to_crs("EPSG:6933")
    parts_ll["_a_m2"] = parts_ll_metric.geometry.area
    small_area_threshold_m2 = 2.5e11
    
    sliver_mask = (
        (parts_ll["_w_ll"] > 300.0)
        & (parts_ll["_h_ll"] < 3.0)
        & (parts_ll["_a_m2"] < small_area_threshold_m2)
    )
    parts_ll = parts_ll.loc[~sliver_mask, [country_col, "geometry"]]
    boundary = parts_ll.dissolve(by=country_col, as_index=False)

    return boundary


def build_colormap(cmap_name: str) -> dict[int, tuple[int, int, int, int]]:
    cmap = get_preview_cmap(cmap_name)
    lut: dict[int, tuple[int, int, int, int]] = {}
    lut[0] = (255, 255, 255, 255) # Reserve 0 for nodata
    for i in range(1, 256):
        r, g, b, _ = cmap(i / 255.0)
        lut[i] = (int(r * 255), int(g * 255), int(b * 255), 255)
    return lut


def apply_value_transform(arr: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return arr

    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out)
    if method == "log1p":
        out[valid] = np.log1p(np.maximum(out[valid], 0.0))
        return out

    raise ValueError(f"Unsupported value transform: {method}")


def percentile_bounds(arr: np.ndarray, low: float, high: float) -> tuple[float, float]:
    valid = np.isfinite(arr)
    if not valid.any():
        raise ValueError("No valid pixels found in mosaic output.")
    v = arr[valid]
    vmin = float(np.percentile(v, low))
    vmax = float(np.percentile(v, high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def normalize_to_uint8(
    arr: np.ndarray,
    vmin: float,
    vmax: float,
    gamma: float = 1.0,
    value_transform: str = "none",
) -> np.ndarray:
    out = np.zeros(arr.shape, dtype=np.uint8)
    transformed = apply_value_transform(arr, value_transform)
    valid = np.isfinite(transformed)
    scaled = (transformed[valid] - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    if gamma != 1.0:
        scaled = np.power(scaled, gamma)
    out[valid] = np.round(scaled * 254.0 + 1.0).astype(np.uint8)
    return out


def render_progress_bar(current: int, total: int, width: int = 28) -> str:
    if total <= 0:
        return "[----------------------------] 0%"
    current = max(0, min(current, total))
    filled = int(round(width * current / total))
    filled = min(filled, width)
    bar = "█" * filled + "░" * (width - filled)
    percent = int(round(100 * current / total))
    return f"[{bar}] {percent:3d}%"


def write_progress_line(message: str, *, end: bool = False) -> None:
    interactive = sys.stdout.isatty() and os.environ.get("TERM", "").lower() not in {"", "dumb"}

    if interactive:
        if end:
            sys.stdout.write("\r\033[K" + message + "\n")
        else:
            sys.stdout.write("\r\033[K" + message)
        sys.stdout.flush()
        return

    if end:
        print(message)


def compute_global_grid(srcs: list[rasterio.io.DatasetReader], dst_crs: str, resolution: float) -> tuple[tuple[float, float, float, float], rasterio.Affine, int, int]:
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")

    for src in srcs:
        if src.crs is None:
            continue
        b = transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=21)
        min_x = min(min_x, b[0])
        min_y = min(min_y, b[1])
        max_x = max(max_x, b[2])
        max_y = max(max_y, b[3])

    if not np.isfinite([min_x, min_y, max_x, max_y]).all():
        raise ValueError("Cannot compute destination bounds from input rasters.")

    width = int(math.ceil((max_x - min_x) / resolution))
    height = int(math.ceil((max_y - min_y) / resolution))
    transform = rasterio.transform.from_origin(min_x, max_y, resolution, resolution)
    return (min_x, min_y, max_x, max_y), transform, width, height


def clamp_window(window: Window, width: int, height: int) -> Window | None:
    col_off = max(0, int(math.floor(window.col_off)))
    row_off = max(0, int(math.floor(window.row_off)))
    col_end = min(width, int(math.ceil(window.col_off + window.width)))
    row_end = min(height, int(math.ceil(window.row_off + window.height)))
    w = col_end - col_off
    h = row_end - row_off
    if w <= 0 or h <= 0:
        return None
    return Window(col_off=col_off, row_off=row_off, width=w, height=h)


def estimate_percentiles_from_raster(
    gray_path: Path,
    low: float,
    high: float,
    sample_step: int = 8,
    value_transform: str = "none",
) -> tuple[float, float]:
    samples = []
    with rasterio.open(gray_path) as src:
        for _, window in src.block_windows(1):
            block = src.read(1, window=window)
            block = block[::sample_step, ::sample_step]
            block = apply_value_transform(block, value_transform)
            valid = block[np.isfinite(block)]
            if valid.size > 0:
                samples.append(valid)

    if not samples:
        raise ValueError("No valid pixels found when estimating normalization percentiles.")

    values = np.concatenate(samples)
    vmin = float(np.percentile(values, low))
    vmax = float(np.percentile(values, high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def build_preview_png(color_path: Path, preview_out: Path, cmap_name: str, gamma: float, title: str) -> None:
    with rasterio.open(color_path) as src:
        max_w = 3200
        scale = max(1.0, src.width / max_w)
        out_w = int(src.width / scale)
        out_h = int(src.height / scale)
        data_u8 = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.nearest)
        bounds = src.bounds

    valid = data_u8 > 0
    stretched = np.zeros_like(data_u8, dtype=np.float32)
    stretched[valid] = data_u8[valid].astype(np.float32) / 255.0
    if gamma != 1.0:
        stretched[valid] = np.power(stretched[valid], gamma)
    data_u8 = np.round(stretched * 255.0).astype(np.uint8)

    if np.any(valid):
        v = data_u8[valid].astype(np.float32)
        lo = float(np.percentile(v, 5.0))
        hi = float(np.percentile(v, 99.5))
        if hi > lo:
            vv = (v - lo) / (hi - lo)
            vv = np.clip(vv, 0.0, 1.0)
            data_u8[valid] = np.round(vv * 254.0 + 1.0).astype(np.uint8)

    try:
        # Load EPSG:4326 boundaries directly.
        world = load_world_boundary()
    except Exception as e:
        print(f"矢量边界加载失败: {e}")
        world = None

    fig, ax = plt.subplots(figsize=(14, 7), dpi=200)
    ax.set_facecolor("#ffffff")

    cmap = get_preview_cmap(cmap_name).copy()
    cmap.set_bad(color="#ffffff")
    display = np.ma.masked_where(data_u8 == 0, data_u8)
    img = ax.imshow(
        display,
        cmap=cmap,
        vmin=1,
        vmax=255,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        interpolation="nearest",
        alpha=0.95,
        zorder=2,
    )
    if world is not None:
        world.plot(ax=ax, facecolor="none", edgecolor="#000000", linewidth=0.25, zorder=3)

    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)

    ax.set_title(title, fontsize=14, pad=10)
    ax.set_axis_off()

    cax = inset_axes(
        ax,
        width="24%",
        height="3%",
        loc="lower left",
        borderpad=1.0,
    )
    cbar = fig.colorbar(img, cax=cax, orientation="horizontal")
    cbar.set_label("Normalized accessibility", fontsize=8, labelpad=2)
    cbar.ax.tick_params(labelsize=7, length=2, pad=1)
    cbar.outline.set_linewidth(0.5)

    fig.tight_layout()
    fig.savefig(preview_out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def cleanup_generated_outputs(output_dir: Path, keep_prefixes: Iterable[str]) -> tuple[int, int]:
    removed = 0
    scanned = 0
    keep_set = {p for p in keep_prefixes if p}
    if not output_dir.exists():
        return removed, scanned

    for p in output_dir.iterdir():
        if not p.is_file():
            continue
        scanned += 1
        name = p.name
        if not any(name.endswith(sfx) for sfx in GENERATED_SUFFIXES):
            continue
        if any(name.startswith(f"{prefix}_") for prefix in keep_set):
            continue
        p.unlink(missing_ok=True)
        removed += 1

    return removed, scanned


@contextmanager
def open_sources(paths: Iterable[Path]):
    srcs = []
    try:
        for p in paths:
            srcs.append(rasterio.open(p))
        yield srcs
    finally:
        for s in srcs:
            s.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build global 1km grayscale and colorized raster.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Root folder containing grayscale GeoTIFF tiles.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default=DEFAULT_PATTERN_LOW_INTENSITY,
        help="Glob pattern used recursively under input root.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_PREFIX_LOW_INTENSITY,
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--intensity",
        choices=["all", "low", "medium", "high", "custom"],
        default="all",
        help="Which intensity to process. 'all' outputs low/medium/high in one run.",
    )
    
    # Use EPSG:4326 with resolution in degrees.
    parser.add_argument(
        "--dst-crs",
        type=str,
        default="EPSG:4326",
        help="Target CRS for output (Using Lat/Lon to avoid map artifacts).",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.008333,
        help="Output pixel size in degrees. 0.008333 degrees is approx 1km at equator.",
    )
    
    parser.add_argument(
        "--cmap",
        type=str,
        default=DEFAULT_CMAP,
        help="Colormap for colorized output. Defaults to 'turbo' for a rainbow effect.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help="Nonlinear stretch for colorization. Smaller values make high-value differences more visible.",
    )
    parser.add_argument(
        "--value-transform",
        choices=["none", "log1p"],
        default=DEFAULT_VALUE_TRANSFORM,
        help="Transform values before normalization. log1p reduces outlier domination.",
    )
    parser.add_argument(
        "--reproject-resampling",
        choices=["nearest", "bilinear"],
        default=DEFAULT_REPROJECT_RESAMPLING,
        help="Resampling used when reprojecting each input tile.",
    )
    parser.add_argument(
        "--p-low",
        type=float,
        default=2.0,
        help="Lower percentile for normalization.",
    )
    parser.add_argument(
        "--p-high",
        type=float,
        default=98.0,
        help="Upper percentile for normalization.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional limit for debug runs. 0 means global output (all files).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial output when --max-files > 0. Disabled by default to protect global output.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete old generated outputs in output-dir except current prefix files.",
    )
    parser.add_argument(
        "--png-only",
        action="store_true",
        help="Keep only PNG preview for this run (remove generated tif files).",
    )
    return parser.parse_args()


def resolve_jobs(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    if args.intensity == "all":
        return [
            ("low", *INTENSITY_PRESETS["low"]),
            ("medium", *INTENSITY_PRESETS["medium"]),
            ("high", *INTENSITY_PRESETS["high"]),
        ]
    if args.intensity in INTENSITY_PRESETS:
        pattern, prefix = INTENSITY_PRESETS[args.intensity]
        return [(args.intensity, pattern, prefix)]
    return [("custom", args.pattern, args.prefix)]


def run_single_job(args: argparse.Namespace, intensity_label: str, pattern: str, prefix: str) -> None:
    print(f"\n===== 正在处理强度级别: {intensity_label} =====")

    tif_paths = find_tifs(args.input_root, pattern)
    if args.max_files > 0:
        tif_paths = tif_paths[: args.max_files]

    if not tif_paths:
        print(f"跳过 {intensity_label}: 在 {args.input_root} 下未找到匹配 '{pattern}' 的文件。")
        return

    print(f"找到了 {len(tif_paths)} 个切片文件 ({intensity_label}).")
    
    # Report resolution in degrees.
    print(f"目标坐标系 (CRS): {args.dst_crs}")
    print(f"输出分辨率: {args.resolution} 度 (在赤道处约 1km)")
    print(f"数值转换方式: {args.value_transform}")
    print(f"重投影重采样方法: {args.reproject_resampling}")

    resampling_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
    }
    reproj_resampling = resampling_map[args.reproject_resampling]

    gray_out = args.output_dir / f"{prefix}_gray_float32.tif"
    color_out = args.output_dir / f"{prefix}_colorized_uint8.tif"
    preview_out = args.output_dir / f"{prefix}_preview.png"

    with open_sources(tif_paths) as srcs:
        bounds, dst_transform, width, height = compute_global_grid(srcs, args.dst_crs, args.resolution)

        gray_meta = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "float32",
            "crs": args.dst_crs,
            "transform": dst_transform,
            "nodata": np.nan,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
        }

        mask_meta = gray_meta.copy()
        mask_meta.update({"dtype": "uint8", "nodata": 0})
        mask_out = args.output_dir / f"{prefix}_tmp_mask.tif"

        print(f"目标网格尺寸: {width} 像素 x {height} 像素")
        print(f"目标地理边界: {bounds}")

        with rasterio.open(gray_out, "w+", **gray_meta) as gray_dst, rasterio.open(mask_out, "w+", **mask_meta) as mask_dst:
            total_sources = len(srcs)
            for idx, (tif_path, src) in enumerate(zip(tif_paths, srcs), start=1):
                if src.crs is None:
                    continue

                src_bounds_dst = transform_bounds(src.crs, args.dst_crs, *src.bounds, densify_pts=21)
                raw_window = window_from_bounds(*src_bounds_dst, transform=dst_transform)
                window = clamp_window(raw_window, width, height)
                if window is None:
                    continue

                win_h = int(window.height)
                win_w = int(window.width)
                win_transform = window_transform(window, dst_transform)

                target_block = gray_dst.read(1, window=window)
                filled_mask = mask_dst.read(1, window=window)

                warped_block = np.full((win_h, win_w), np.nan, dtype=np.float32)
                src_nodata = src.nodata if src.nodata is not None else np.nan
                reproject(
                    source=rasterio.band(src, 1),
                    destination=warped_block,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src_nodata,
                    dst_transform=win_transform,
                    dst_crs=args.dst_crs,
                    dst_nodata=np.nan,
                    resampling=reproj_resampling,
                )

                valid = np.isfinite(warped_block)
                fill = (filled_mask == 0) & valid
                if np.any(fill):
                    target_block[fill] = warped_block[fill]
                    filled_mask[fill] = 1
                    gray_dst.write(target_block, 1, window=window)
                    mask_dst.write(filled_mask, 1, window=window)

                label = describe_tile_path(tif_path, args.input_root)
                write_progress_line(
                    f"栅格拼接进度 {render_progress_bar(idx, total_sources)} "
                    f"({idx}/{total_sources}) {intensity_label} | {label}"
                )

            write_progress_line(
                f"栅格拼接进度 {render_progress_bar(total_sources, total_sources)} "
                f"({total_sources}/{total_sources}) {intensity_label} 拼接完成，开始整理无数据区域...",
                end=True,
            )

        with rasterio.open(gray_out, "r+") as gray_dst, rasterio.open(mask_out) as mask_dst:
            for _, window in mask_dst.block_windows(1):
                m = mask_dst.read(1, window=window)
                g = gray_dst.read(1, window=window)
                g[m == 0] = np.nan
                gray_dst.write(g, 1, window=window)

        mask_out.unlink(missing_ok=True)

    print("开始估计归一化范围 (这可能需要几秒钟)...")
    vmin, vmax = estimate_percentiles_from_raster(
        gray_out,
        args.p_low,
        args.p_high,
        sample_step=8,
        value_transform=args.value_transform,
    )
    print(f"数据归一化范围: [{vmin:.6f}, {vmax:.6f}]")

    with rasterio.open(gray_out) as gray_src:
        color_meta = gray_src.meta.copy()
        color_meta.update({"dtype": "uint8", "nodata": 0})

        with rasterio.open(color_out, "w", **color_meta) as color_dst:
            total_blocks = sum(1 for _ in gray_src.block_windows(1))
            done_blocks = 0
            for _, window in gray_src.block_windows(1):
                block = gray_src.read(1, window=window)
                block_u8 = normalize_to_uint8(
                    block,
                    vmin,
                    vmax,
                    gamma=args.gamma,
                    value_transform=args.value_transform,
                )
                color_dst.write(block_u8, 1, window=window)
                done_blocks += 1
                write_progress_line(
                    f"着色与保存进度 {render_progress_bar(done_blocks, total_blocks)} "
                    f"({done_blocks}/{total_blocks}) {intensity_label}"
                )

            write_progress_line(
                f"着色与保存进度 {render_progress_bar(total_blocks, total_blocks)} "
                f"({total_blocks}/{total_blocks}) {intensity_label} 完成",
                end=True,
            )

            color_dst.write_colormap(1, build_colormap(args.cmap))
            color_dst.update_tags(
                1,
                COLOR_MAP=args.cmap,
                NORMALIZE_P_LOW=str(args.p_low),
                NORMALIZE_P_HIGH=str(args.p_high),
                NORMALIZE_VMIN=str(vmin),
                NORMALIZE_VMAX=str(vmax),
                NORMALIZE_GAMMA=str(args.gamma),
                VALUE_TRANSFORM=args.value_transform,
            )

    print("正在生成全局 PNG 预览图...")
    # Include intensity in the title, e.g. "Global Accessibility 1km - Low Intensity".
    plot_title = f"Global Accessibility 1km - {intensity_label.capitalize()} Intensity"
    build_preview_png(color_out, preview_out, args.cmap, args.gamma, title=plot_title)

    with rasterio.open(gray_out) as gray_src:
        print(f"最终拼接尺寸 ({intensity_label}): {gray_src.width} 宽 x {gray_src.height} 高")

    if args.png_only:
        gray_out.unlink(missing_ok=True)
        color_out.unlink(missing_ok=True)
        print(f"PNG Only 模式 ({intensity_label}): 已自动删除本次生成的 tif 文件。")

    if not args.png_only:
        print(f"灰度图已保存 ({intensity_label}): {gray_out}")
        print(f"着色图已保存 ({intensity_label}): {color_out}")
    print(f"预览图已保存 ({intensity_label}): {preview_out}")


def main() -> None:
    args = parse_args()
    jobs = resolve_jobs(args)
    keep_prefixes = [job[2] for job in jobs]

    if args.max_files > 0 and not args.allow_partial:
        raise ValueError(
            "检测到 --max-files > 0。这将导致只生成部分地图。\n"
            "如果你确实想进行测试运行，请显式添加 --allow-partial 参数。"
        )

    if args.max_files == 0:
        print("运行模式: 全局输出 (处理所有匹配的切片)")
    else:
        print(f"运行模式: 局部测试输出 (仅处理前 {args.max_files} 个文件)")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.clean_output:
        removed, scanned = cleanup_generated_outputs(args.output_dir, keep_prefixes)
        print(f"清理输出: 删除了 {removed} 个旧文件 (共扫描了 {scanned} 个文件)")

    print(
        "计划处理的任务: "
        + ", ".join(f"{label} (匹配模式={pattern}, 输出前缀={prefix})" for label, pattern, prefix in jobs)
    )

    for label, pattern, prefix in jobs:
        run_single_job(args, label, pattern, prefix)
        
    print("\n✅ 所有任务处理完毕！")


if __name__ == "__main__":
    main()