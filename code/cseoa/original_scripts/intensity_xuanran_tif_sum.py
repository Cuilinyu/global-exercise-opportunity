
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import re
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_window, rasterize
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import box
from shapely.ops import unary_union


# ============================================================
# 1. Paths and parameters
# ============================================================
PATH_HIGH = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "distribution_map_corrected/"
    "Global_High_Intensity_Sports_accessibility.tif"
)

PATH_MEDIUM = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "distribution_map_corrected/"
    "Global_Medium_Intensity_Sports_accessibility.tif"
)

PATH_LOW = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "distribution_map_corrected/"
    "Global_Low_Intensity_Sports_accessibility.tif"
)

PATH_POP = Path(
    "/mnt/orico2/fyz_zrh/experience_new/data/"
    "population_data/population_aligned_Global_accessibility.tif"
)

BOUNDARY_GPKG = Path(
    "/mnt/orico2/fyz_zrh/experience_new/data/"
    "global_country_boundaries1.gpkg"
)

OUT_DIR = Path(
    "/mnt/orico2/fyz_zrh/experience_new/result/"
    "accessibility_colour/global_regional_statistics"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMPOSITE_TIF = OUT_DIR / "Global_Composite_Accessibility_raw.tif"

WEIGHTS = np.array(
    [0.337002, 0.333600, 0.329398],
    dtype=np.float32
)

LOWER_Q = 0.001
UPPER_Q = 0.999

BLOCK_SIZE = 1024
SAMPLE_SIZE = 1500
HIST_BINS = 2000
NODATA = -9999.0

PERCENTILES = {
    "P10": 0.10,
    "P25": 0.25,
    "P50": 0.50,
    "P75": 0.75,
    "P90": 0.90
}


# ============================================================
# 2. Define country regions using exact gaul0_name matches
# ============================================================
REGION_COUNTRIES = {
    "Western Europe": [
        "United Kingdom of Great Britain and Northern Ireland",
        "Ireland",
        "France",
        "Belgium",
        "Netherlands (Kingdom of the)",
        "Luxembourg",
        "Germany",
        "Switzerland",
        "Austria",
        "Liechtenstein",
        "Monaco"
    ],

    "Northern Europe": [
        "Norway",
        "Sweden",
        "Finland",
        "Denmark",
        "Iceland"
    ],

    "Southern Europe": [
        "Spain",
        "Portugal",
        "Italy",
        "Greece",
        "Malta",
        "Cyprus",
        "San Marino",
        "Holy See"
    ],

    "Eastern Europe": [
        "Poland",
        "Czechia",
        "Slovakia",
        "Hungary",
        "Romania",
        "Bulgaria",
        "Belarus",
        "Ukraine",
        "Republic of Moldova",
        "Russian Federation",
        "Estonia",
        "Latvia",
        "Lithuania",
        "Albania",
        "Bosnia and Herzegovina",
        "Croatia",
        "Montenegro",
        "North Macedonia",
        "Serbia",
        "Slovenia"
    ],

    "Mexico and Central America": [
        "Mexico",
        "Belize",
        "Guatemala",
        "Honduras",
        "El Salvador",
        "Nicaragua",
        "Costa Rica",
        "Panama"
    ],

    "Caribbean": [
        "Cuba",
        "Haiti",
        "Dominican Republic",
        "Jamaica",
        "Bahamas",
        "Trinidad And Tobago",
        "Barbados",
        "Antigua And Barbuda",
        "Dominica",
        "Grenada",
        "Saint Lucia",
        "Saint Vincent and the Grenadines",
        "Saint Kitts And Nevis"
    ],

    "Japan and South Korea": [
        "Japan",
        "Republic Of Korea"
    ],

    "South Asia": [
        "Afghanistan",
        "Pakistan",
        "India",
        "Bangladesh",
        "Nepal",
        "Bhutan",
        "Sri Lanka",
        "Maldives"
    ],

    "Southeast Asia": [
        "Myanmar",
        "Thailand",
        "Lao People's Democratic Republic",
        "Cambodia",
        "Viet Nam",
        "Malaysia",
        "Singapore",
        "Indonesia",
        "Philippines",
        "Brunei Darussalam",
        "Timor-Leste"
    ],

    "Central Asia": [
        "Kazakhstan",
        "Kyrgyzstan",
        "Tajikistan",
        "Turkmenistan",
        "Uzbekistan",
        "Mongolia"
    ],

    "Middle East": [
        "Türkiye",
        "Georgia",
        "Armenia",
        "Azerbaijan",
        "Iran (Islamic Republic Of)",
        "Iraq",
        "Syrian Arab Republic",
        "Lebanon",
        "Israel",
        "Palestine",
        "Jordan",
        "Saudi Arabia",
        "Yemen",
        "Oman",
        "United Arab Emirates",
        "Qatar",
        "Bahrain",
        "Kuwait"
    ],

    "North Africa": [
        "Morocco",
        "Algeria",
        "Tunisia",
        "Libya",
        "Egypt",
        "Western Sahara"
    ],

    "Sub-Saharan Africa": [
        "Mauritania",
        "Mali",
        "Niger",
        "Chad",
        "Sudan",
        "South Sudan",
        "Senegal",
        "Gambia",
        "Guinea-Bissau",
        "Guinea",
        "Sierra Leone",
        "Liberia",
        "Côte D'Ivoire",
        "Ghana",
        "Togo",
        "Benin",
        "Burkina Faso",
        "Nigeria",
        "Cameroon",
        "Central African Republic",
        "Equatorial Guinea",
        "Gabon",
        "Congo",
        "Democratic Republic of the Congo",
        "Uganda",
        "Kenya",
        "Rwanda",
        "Burundi",
        "Ethiopia",
        "Eritrea",
        "Djibouti",
        "Somalia",
        "Angola",
        "Zambia",
        "Zimbabwe",
        "Malawi",
        "Mozambique",
        "Namibia",
        "Botswana",
        "South Africa",
        "Lesotho",
        "Eswatini",
        "Madagascar",
        "United Republic of Tanzania"
    ],

    "South America": [
        "Argentina",
        "Bolivia (Plurinational State of)",
        "Brazil",
        "Chile",
        "Colombia",
        "Ecuador",
        "Guyana",
        "Paraguay",
        "Peru",
        "Suriname",
        "Uruguay",
        "Venezuela (Bolivarian Republic Of)"
    ],

    "New Zealand and Pacific Islands": [
        "New Zealand",
        "Papua New Guinea",
        "Fiji",
        "Solomon Islands",
        "Vanuatu",
        "Samoa",
        "Tonga",
        "Kiribati",
        "Micronesia (Federated States of)",
        "Palau",
        "Marshall Islands",
        "Nauru",
        "Tuvalu"
    ]
}


# ============================================================
# 3. Utilities
# ============================================================
def normalize_name(value):
    value = str(value).strip().lower()
    value = value.replace("’", "'")
    value = re.sub(r"\s+", " ", value)
    return value


def iter_windows(width, height, block_size=BLOCK_SIZE):
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            yield Window(
                col,
                row,
                min(block_size, width - col),
                min(block_size, height - row)
            )


def iter_subwindows(base_window, block_size=BLOCK_SIZE):
    col0 = int(base_window.col_off)
    row0 = int(base_window.row_off)
    col1 = col0 + int(base_window.width)
    row1 = row0 + int(base_window.height)

    for row in range(row0, row1, block_size):
        for col in range(col0, col1, block_size):
            yield Window(
                col,
                row,
                min(block_size, col1 - col),
                min(block_size, row1 - row)
            )


def read_array(src, window=None):
    arr = src.read(
        1,
        window=window,
        masked=True
    ).astype(np.float32)

    return np.asarray(
        arr.filled(np.nan),
        dtype=np.float32
    )


def log_transform(arr):
    out = np.full(
        arr.shape,
        np.nan,
        dtype=np.float32
    )

    valid = np.isfinite(arr) & (arr >= 0)
    out[valid] = np.log1p(arr[valid])

    return out


def check_alignment(paths):
    with rasterio.open(paths[0]) as ref:
        reference = (
            ref.width,
            ref.height,
            ref.crs,
            ref.transform
        )

    for path in paths[1:]:
        with rasterio.open(path) as src:
            current = (
                src.width,
                src.height,
                src.crs,
                src.transform
            )

            if (
                current[0] != reference[0]
                or current[1] != reference[1]
                or current[2] != reference[2]
                or not current[3].almost_equals(reference[3])
            ):
                raise ValueError(f"栅格未对齐：{path}")

    print("栅格均已对齐。")


def pixel_area(src, window):
    height = int(window.height)
    width = int(window.width)

    if src.crs is not None and src.crs.is_geographic:
        rows = (
            np.arange(height, dtype=np.float64)
            + window.row_off
        )

        lat1 = src.transform.f + rows * src.transform.e
        lat2 = lat1 + src.transform.e

        radius = 6371008.8
        delta_lon = np.deg2rad(
            abs(src.transform.a)
        )

        row_area = (
            radius ** 2
            * delta_lon
            * np.abs(
                np.sin(np.deg2rad(lat1))
                - np.sin(np.deg2rad(lat2))
            )
        )

        return np.repeat(
            row_area[:, None],
            width,
            axis=1
        )

    return np.full(
        (height, width),
        abs(src.transform.a * src.transform.e),
        dtype=np.float64
    )


# ============================================================
# 4. Accessibility clipping bounds
# ============================================================
def sample_values(path):
    with rasterio.open(path) as src:
        scale = min(
            SAMPLE_SIZE / src.width,
            SAMPLE_SIZE / src.height,
            1
        )

        height = max(1, int(src.height * scale))
        width = max(1, int(src.width * scale))

        arr = src.read(
            1,
            out_shape=(height, width),
            masked=True,
            resampling=Resampling.nearest
        ).astype(np.float32)

    arr = np.asarray(
        arr.filled(np.nan),
        dtype=np.float32
    )

    arr = log_transform(arr)

    return arr[np.isfinite(arr)]


def calculate_clip_limits():
    print("\n1/7 计算稳健截断范围……")

    samples = [
        sample_values(PATH_HIGH),
        sample_values(PATH_MEDIUM),
        sample_values(PATH_LOW)
    ]

    clip_low = np.array(
        [np.quantile(x, LOWER_Q) for x in samples],
        dtype=np.float32
    )

    clip_high = np.array(
        [np.quantile(x, UPPER_Q) for x in samples],
        dtype=np.float32
    )

    for name, low, high in zip(
        ["High", "Medium", "Low"],
        clip_low,
        clip_high
    ):
        print(f"{name}: {low:.6f} ~ {high:.6f}")

    return clip_low, clip_high


# ============================================================
# 5. Global population-weighted means and standard deviations
# ============================================================
def population_weighted_stats(clip_low, clip_high):
    print("\n2/7 计算全球人口加权均值和标准差……")

    total_pop = 0.0
    weighted_sum = np.zeros(3, dtype=np.float64)
    weighted_square = np.zeros(3, dtype=np.float64)

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l, \
         rasterio.open(PATH_POP) as src_p:

        for window in iter_windows(
            src_h.width,
            src_h.height
        ):
            arrays = [
                read_array(src_h, window),
                read_array(src_m, window),
                read_array(src_l, window)
            ]

            pop = read_array(src_p, window)

            valid = (
                np.isfinite(arrays[0]) & (arrays[0] >= 0)
                & np.isfinite(arrays[1]) & (arrays[1] >= 0)
                & np.isfinite(arrays[2]) & (arrays[2] >= 0)
                & np.isfinite(pop) & (pop > 0)
            )

            if not np.any(valid):
                continue

            values = np.column_stack([
                np.clip(
                    log_transform(arrays[i])[valid],
                    clip_low[i],
                    clip_high[i]
                )
                for i in range(3)
            ]).astype(np.float64)

            weights = pop[valid].astype(np.float64)

            total_pop += weights.sum()

            weighted_sum += np.sum(
                values * weights[:, None],
                axis=0
            )

            weighted_square += np.sum(
                values ** 2 * weights[:, None],
                axis=0
            )

    means = weighted_sum / total_pop

    variances = (
        weighted_square / total_pop
        - means ** 2
    )

    stds = np.sqrt(
        np.maximum(variances, 0)
    )

    print("Means:", means)
    print("Stds :", stds)

    return means.astype(np.float32), stds.astype(np.float32)


# ============================================================
# 6. Generate the raw Composite TIF
# ============================================================
def create_composite(
    clip_low,
    clip_high,
    means,
    stds
):
    print("\n3/7 生成 Composite TIF……")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l:

        profile = src_h.profile.copy()

        profile.update(
            dtype="float32",
            count=1,
            nodata=NODATA,
            compress="lzw",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER"
        )

        with rasterio.open(
            COMPOSITE_TIF,
            "w",
            **profile
        ) as dst:

            for window in iter_windows(
                src_h.width,
                src_h.height
            ):
                arrays = [
                    read_array(src_h, window),
                    read_array(src_m, window),
                    read_array(src_l, window)
                ]

                valid = (
                    np.isfinite(arrays[0]) & (arrays[0] >= 0)
                    & np.isfinite(arrays[1]) & (arrays[1] >= 0)
                    & np.isfinite(arrays[2]) & (arrays[2] >= 0)
                )

                output = np.full(
                    arrays[0].shape,
                    NODATA,
                    dtype=np.float32
                )

                if np.any(valid):
                    z_values = []

                    for i in range(3):
                        transformed = np.clip(
                            log_transform(arrays[i]),
                            clip_low[i],
                            clip_high[i]
                        )

                        z_values.append(
                            (transformed - means[i]) / stds[i]
                        )

                    composite = (
                        WEIGHTS[0] * z_values[0]
                        + WEIGHTS[1] * z_values[1]
                        + WEIGHTS[2] * z_values[2]
                    )

                    output[valid] = composite[valid]

                dst.write(
                    output,
                    1,
                    window=window
                )

    print(f"已保存：{COMPOSITE_TIF}")


# ============================================================
# 7. Global quantile thresholds
# ============================================================
def composite_range():
    minimum = np.inf
    maximum = -np.inf

    with rasterio.open(COMPOSITE_TIF) as src:
        for window in iter_windows(
            src.width,
            src.height
        ):
            arr = read_array(src, window)
            valid = np.isfinite(arr)

            if np.any(valid):
                minimum = min(
                    minimum,
                    float(arr[valid].min())
                )

                maximum = max(
                    maximum,
                    float(arr[valid].max())
                )

    return minimum, maximum


def weighted_hist_quantile(hist, edges, q):
    cumulative = np.cumsum(hist)
    target = q * cumulative[-1]

    index = np.searchsorted(
        cumulative,
        target
    )

    index = np.clip(
        index,
        0,
        len(hist) - 1
    )

    return float(
        (edges[index] + edges[index + 1]) / 2
    )


def global_thresholds():
    print("\n4/7 计算全球面积加权分位数……")

    minimum, maximum = composite_range()

    edges = np.linspace(
        minimum,
        maximum,
        HIST_BINS + 1
    )

    histogram = np.zeros(
        HIST_BINS,
        dtype=np.float64
    )

    with rasterio.open(COMPOSITE_TIF) as src:
        for window in iter_windows(
            src.width,
            src.height
        ):
            arr = read_array(src, window)
            valid = np.isfinite(arr)

            if not np.any(valid):
                continue

            areas = pixel_area(src, window)

            hist, _ = np.histogram(
                arr[valid],
                bins=edges,
                weights=areas[valid]
            )

            histogram += hist

    thresholds = {
        name: weighted_hist_quantile(
            histogram,
            edges,
            q
        )
        for name, q in PERCENTILES.items()
    }

    pd.DataFrame(
        thresholds.items(),
        columns=[
            "Percentile",
            "Composite_threshold"
        ]
    ).to_csv(
        OUT_DIR / "global_composite_thresholds.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(thresholds)

    return thresholds, edges


# ============================================================
# 8. Read country boundaries and validate names
# ============================================================
def load_world(raster_crs):
    print("\n5/7 读取并检查国家边界……")

    world = gpd.read_file(BOUNDARY_GPKG)

    if "gaul0_name" not in world.columns:
        raise KeyError("缺少 gaul0_name 字段。")

    world = world[
        world.geometry.notna()
        & ~world.geometry.is_empty
    ].copy()

    invalid = ~world.geometry.is_valid

    if invalid.any():
        world.loc[invalid, "geometry"] = (
            world.loc[invalid, "geometry"].buffer(0)
        )

    world = world.dissolve(
        by="gaul0_name",
        as_index=False
    )

    if world.crs is None:
        world = world.set_crs("EPSG:4326")

    world_wgs84 = world.to_crs("EPSG:4326")

    available = {
        normalize_name(x): x
        for x in world_wgs84["gaul0_name"]
    }

    errors = []

    for region, countries in REGION_COUNTRIES.items():
        for country in countries:
            if normalize_name(country) not in available:
                errors.append(
                    [region, country]
                )

    if errors:
        errors = pd.DataFrame(
            errors,
            columns=["Region", "Country"]
        )

        errors.to_csv(
            OUT_DIR / "unmatched_country_names.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(errors.to_string(index=False))

        raise ValueError(
            "存在未匹配国家，详见 unmatched_country_names.csv"
        )

    print(
        f"读取到 {len(world_wgs84)} 个国家或地区边界，"
        "所有国家名均匹配成功。"
    )

    return world_wgs84, available


# ============================================================
# 9. Construct regional boundaries
# ============================================================
def merge_countries(
    world,
    available,
    countries
):
    names = {
        available[normalize_name(x)]
        for x in countries
    }

    selected = world[
        world["gaul0_name"].isin(names)
    ]

    return unary_union(
        selected.geometry.tolist()
    )


def build_regions(
    world,
    available,
    raster_crs
):
    regions = {}

    for region, countries in REGION_COUNTRIES.items():
        regions[region] = merge_countries(
            world,
            available,
            countries
        )

    # Eastern and western United States.
    usa = merge_countries(
        world,
        available,
        ["United States of America"]
    )

    regions["Eastern United States"] = (
        usa.intersection(
            box(-100, 20, -60, 72)
        )
    )

    regions["Western United States"] = (
        usa.intersection(
            box(-180, 20, -100, 72)
        )
    )

    # Northern and southern Canada.
    canada = merge_countries(
        world,
        available,
        ["Canada"]
    )

    regions["Southern Canada"] = (
        canada.intersection(
            box(-180, -90, 180, 55)
        )
    )

    regions["Northern Canada"] = (
        canada.intersection(
            box(-180, 55, 180, 90)
        )
    )

    # Eastern and western China.
    china = merge_countries(
        world,
        available,
        ["China"]
    )

    regions["Eastern China"] = (
        china.intersection(
            box(105, -90, 180, 90)
        )
    )

    regions["Western China"] = (
        china.intersection(
            box(-180, -90, 105, 90)
        )
    )

    # Southeastern Australia and the remaining area.
    australia = merge_countries(
        world,
        available,
        ["Australia"]
    )

    southeast = australia.intersection(
        box(135, -90, 180, -25)
    )

    regions["Southeastern Australia"] = southeast
    regions["Rest of Australia"] = australia.difference(
        southeast
    )

    region_gdf = gpd.GeoDataFrame(
        {"Region": list(regions.keys())},
        geometry=list(regions.values()),
        crs="EPSG:4326"
    )

    region_gdf = region_gdf[
        region_gdf.geometry.notna()
        & ~region_gdf.geometry.is_empty
    ].copy()

    region_gdf = region_gdf.to_crs(
        raster_crs
    )

    region_gdf.to_file(
        OUT_DIR / "analysis_regions.gpkg",
        driver="GPKG"
    )

    return region_gdf


# ============================================================
# 10. Regional statistics
# ============================================================
def classify(arr, thresholds):
    return np.digitize(
        arr,
        [
            thresholds["P10"],
            thresholds["P25"],
            thresholds["P50"],
            thresholds["P75"],
            thresholds["P90"]
        ]
    )


def summarize_regions(
    region_gdf,
    thresholds,
    hist_edges
):
    print("\n6/7 统计区域高低值分布……")

    results = []

    with rasterio.open(COMPOSITE_TIF) as src:
        total = len(region_gdf)

        for number, row in enumerate(
            region_gdf.itertuples(),
            start=1
        ):
            name = row.Region
            geometry = row.geometry

            print(
                f"[{number}/{total}] {name}",
                flush=True
            )

            try:
                region_window = geometry_window(
                    src,
                    [geometry]
                )
            except Exception:
                print("  无有效窗口，跳过")
                continue

            total_area = 0.0
            weighted_sum = 0.0
            class_area = np.zeros(6)
            region_hist = np.zeros(HIST_BINS)

            for window in iter_subwindows(
                region_window
            ):
                arr = read_array(src, window)

                if not np.any(np.isfinite(arr)):
                    continue

                transform = window_transform(
                    window,
                    src.transform
                )

                mask = rasterize(
                    [(geometry, 1)],
                    out_shape=arr.shape,
                    transform=transform,
                    fill=0,
                    dtype="uint8"
                ).astype(bool)

                valid = mask & np.isfinite(arr)

                if not np.any(valid):
                    continue

                values = arr[valid].astype(np.float64)
                areas = pixel_area(
                    src,
                    window
                )[valid]

                total_area += areas.sum()

                weighted_sum += np.sum(
                    values * areas
                )

                class_area += np.bincount(
                    classify(
                        values,
                        thresholds
                    ),
                    weights=areas,
                    minlength=6
                )

                hist, _ = np.histogram(
                    values,
                    bins=hist_edges,
                    weights=areas
                )

                region_hist += hist

            if total_area <= 0:
                print("  无有效像元，跳过")
                continue

            shares = class_area / total_area * 100

            median = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.50
            )

            results.append({
                "Region": name,
                "Area_km2":
                    total_area / 1_000_000,

                "Composite_mean":
                    weighted_sum / total_area,

                "Composite_median":
                    median,

                "Extreme_low_0_10_pct":
                    shares[0],

                "Low_10_25_pct":
                    shares[1],

                "Mid_low_25_50_pct":
                    shares[2],

                "Mid_high_50_75_pct":
                    shares[3],

                "High_75_90_pct":
                    shares[4],

                "Extreme_high_90_100_pct":
                    shares[5],

                "Bottom_25_pct":
                    shares[0] + shares[1],

                "Top_25_pct":
                    shares[4] + shares[5]
            })

            print(
                f"  Mean={weighted_sum / total_area:.4f}, "
                f"Top10={shares[5]:.2f}%, "
                f"Bottom10={shares[0]:.2f}%",
                flush=True
            )

    result = pd.DataFrame(results)

    if result.empty:
        raise ValueError("没有获得区域统计结果。")

    top_area = (
        result["Area_km2"]
        * result["Extreme_high_90_100_pct"]
        / 100
    )

    bottom_area = (
        result["Area_km2"]
        * result["Extreme_low_0_10_pct"]
        / 100
    )

    result["Share_of_global_top10_area"] = (
        top_area / top_area.sum() * 100
    )

    result["Share_of_global_bottom10_area"] = (
        bottom_area / bottom_area.sum() * 100
    )

    result = result.sort_values(
        "Composite_mean",
        ascending=False
    )

    result.to_csv(
        OUT_DIR / "regional_composite_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    return result


# ============================================================
# 11. Export rankings and text summaries
# ============================================================
def export_results(result, thresholds):
    print("\n7/7 输出排行榜和文字结果……")

    high = result.nlargest(
        5,
        "Extreme_high_90_100_pct"
    )

    low = result.nlargest(
        5,
        "Extreme_low_0_10_pct"
    )

    ranking = pd.concat([
        high.assign(Type="High-value region"),
        low.assign(Type="Low-value region")
    ])

    ranking.to_csv(
        OUT_DIR / "global_high_low_rankings.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    high_lines = [
        (
            f"{row.Region}: "
            f"{row.Extreme_high_90_100_pct:.1f}% of its area "
            f"was in the global top decile"
        )
        for row in high.itertuples()
    ]

    low_lines = [
        (
            f"{row.Region}: "
            f"{row.Extreme_low_0_10_pct:.1f}% of its area "
            f"was in the global bottom decile"
        )
        for row in low.itertuples()
    ]

    text = f"""
Global composite accessibility map summary

Classification thresholds
P10 = {thresholds['P10']:.6f}
P25 = {thresholds['P25']:.6f}
P50 = {thresholds['P50']:.6f}
P75 = {thresholds['P75']:.6f}
P90 = {thresholds['P90']:.6f}

Principal high-value regions
{chr(10).join("- " + x for x in high_lines)}

Principal low-value regions
{chr(10).join("- " + x for x in low_lines)}

Suggested interpretation
Composite accessibility showed a geographically clustered
global pattern. The strongest high-value concentrations were
observed in {", ".join(high["Region"].head(3))}, whereas the
largest concentrations of low values occurred in
{", ".join(low["Region"].head(3))}.
""".strip()

    (
        OUT_DIR / "global_map_findings.txt"
    ).write_text(
        text,
        encoding="utf-8"
    )

    print("\n最高值区域：")
    print(
        high[
            [
                "Region",
                "Extreme_high_90_100_pct",
                "Top_25_pct"
            ]
        ].to_string(index=False)
    )

    print("\n最低值区域：")
    print(
        low[
            [
                "Region",
                "Extreme_low_0_10_pct",
                "Bottom_25_pct"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 12. Main workflow
# ============================================================
def main():
    required = [
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        PATH_POP,
        BOUNDARY_GPKG
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    check_alignment([
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        PATH_POP
    ])

    clip_low, clip_high = calculate_clip_limits()

    means, stds = population_weighted_stats(
        clip_low,
        clip_high
    )

    create_composite(
        clip_low,
        clip_high,
        means,
        stds
    )

    thresholds, edges = global_thresholds()

    with rasterio.open(COMPOSITE_TIF) as src:
        raster_crs = src.crs

    world, available = load_world(
        raster_crs
    )

    regions = build_regions(
        world,
        available,
        raster_crs
    )

    result = summarize_regions(
        regions,
        thresholds,
        edges
    )

    export_results(
        result,
        thresholds
    )

    print("\n全部完成。输出目录：")
    print(OUT_DIR)


if __name__ == "__main__":
    main()