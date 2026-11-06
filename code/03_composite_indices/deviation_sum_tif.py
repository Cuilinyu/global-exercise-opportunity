from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_window, rasterize
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import box
from shapely.ops import unary_union


# ============================================================
# 1. Paths and parameters
# ============================================================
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
    "Regional_Composite_Analysis"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMPOSITE_TIF = OUT_DIR / "Global_Composite_Deviation_Index_raw.tif"
REGION_GPKG = OUT_DIR / "analysis_regions.gpkg"

BLOCK_SIZE = 1024
NODATA = -9999.0
SDI_EPSILON = 1e-4

# Weights for the three spatial deviation indices.
WEIGHTS = np.array(
    [0.338806, 0.334024, 0.327170],
    dtype=np.float64
)

# Population-weighted mean of ln(SDI).
MEANS = np.array(
    [-0.60080848, -0.99159861, -0.64490887],
    dtype=np.float64
)

# Population-weighted standard deviation of ln(SDI).
STDS = np.array(
    [1.11026585, 1.50467378, 1.34217942],
    dtype=np.float64
)

# Fixed SDI classes.
# <0.25: extreme deficit.
# 0.25-0.50: severe deficit.
# 0.50-0.80: moderate deficit.
# 0.80-1.20: near the national settlement-type benchmark.
# 1.20-2.00: relative surplus.
# >2.00: high surplus.
CLASS_BINS = np.array(
    [0.25, 0.50, 0.80, 1.20, 2.00],
    dtype=np.float64
)

CLASS_NAMES = [
    "Extreme_deficit_lt_0_25_pct",
    "Severe_deficit_0_25_0_50_pct",
    "Moderate_deficit_0_50_0_80_pct",
    "Near_benchmark_0_80_1_20_pct",
    "Relative_surplus_1_20_2_00_pct",
    "High_surplus_gt_2_00_pct"
]

# Approximate the area-weighted regional median.
HIST_MIN = 1e-4
HIST_MAX = 100.0
HIST_BINS = 3000
HIST_EDGES = np.geomspace(
    HIST_MIN,
    HIST_MAX,
    HIST_BINS + 1
)


# ============================================================
# 2. Regional country groups
# Names must match gaul0_name exactly.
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
    return " ".join(str(value).strip().lower().split())


def iter_windows(width, height, block_size=BLOCK_SIZE):
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            yield Window(
                col_off=col,
                row_off=row,
                width=min(block_size, width - col),
                height=min(block_size, height - row)
            )


def iter_subwindows(base_window, block_size=BLOCK_SIZE):
    col0 = int(base_window.col_off)
    row0 = int(base_window.row_off)
    col1 = col0 + int(base_window.width)
    row1 = row0 + int(base_window.height)

    for row in range(row0, row1, block_size):
        for col in range(col0, col1, block_size):
            yield Window(
                col_off=col,
                row_off=row,
                width=min(block_size, col1 - col),
                height=min(block_size, row1 - row)
            )


def read_array(src, window=None):
    data = src.read(
        1,
        window=window,
        masked=True
    ).astype(np.float32)

    return np.asarray(
        data.filled(np.nan),
        dtype=np.float32
    )


def check_alignment(paths):
    with rasterio.open(paths[0]) as ref:
        ref_width = ref.width
        ref_height = ref.height
        ref_crs = ref.crs
        ref_transform = ref.transform

    for path in paths[1:]:
        with rasterio.open(path) as src:
            same = (
                src.width == ref_width
                and src.height == ref_height
                and src.crs == ref_crs
                and src.transform.almost_equals(ref_transform)
            )

            if not same:
                raise ValueError(f"栅格未对齐：{path}")

    print("三张偏离指数 TIF 已对齐。")


def pixel_area(src, window):
    """Return pixel areas in square metres, correcting geographic grids for latitude."""
    h = int(window.height)
    w = int(window.width)

    if src.crs is not None and src.crs.is_geographic:
        rows = np.arange(h, dtype=np.float64) + window.row_off

        lat_top = (
            src.transform.f
            + rows * src.transform.e
        )
        lat_bottom = lat_top + src.transform.e

        earth_radius = 6371008.8
        delta_lon = np.deg2rad(
            abs(src.transform.a)
        )

        row_area = (
            earth_radius ** 2
            * delta_lon
            * np.abs(
                np.sin(np.deg2rad(lat_top))
                - np.sin(np.deg2rad(lat_bottom))
            )
        )

        return np.repeat(
            row_area[:, None],
            w,
            axis=1
        )

    return np.full(
        (h, w),
        abs(src.transform.a * src.transform.e),
        dtype=np.float64
    )


def weighted_hist_median(hist, edges):
    total = hist.sum()

    if total <= 0:
        return np.nan

    index = np.searchsorted(
        np.cumsum(hist),
        total * 0.5
    )

    index = np.clip(
        index,
        0,
        len(hist) - 1
    )

    return float(
        np.sqrt(edges[index] * edges[index + 1])
    )


# ============================================================
# 4. Composite spatial deviation index
# ============================================================
def calculate_composite(high, medium, low, valid):
    """Calculate Composite = exp(PCA_score - ideal_score). Composite equals 1 when all
    three intensity-specific SDIs equal 1.
    """
    result = np.full(
        high.shape,
        np.nan,
        dtype=np.float32
    )

    if not np.any(valid):
        return result

    inputs = [
        np.maximum(
            high[valid].astype(np.float64),
            SDI_EPSILON
        ),
        np.maximum(
            medium[valid].astype(np.float64),
            SDI_EPSILON
        ),
        np.maximum(
            low[valid].astype(np.float64),
            SDI_EPSILON
        )
    ]

    z = [
        (np.log(inputs[i]) - MEANS[i]) / STDS[i]
        for i in range(3)
    ]

    pca_score = sum(
        WEIGHTS[i] * z[i]
        for i in range(3)
    )

    ideal_score = np.sum(
        WEIGHTS * ((0.0 - MEANS) / STDS)
    )

    result[valid] = np.exp(
        pca_score - ideal_score
    ).astype(np.float32)

    return result


def create_composite_tif():
    print("\n1/5 生成原始综合偏离指数 TIF……")

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l:

        profile = src_h.profile.copy()

        profile.update(
            dtype="float32",
            count=1,
            nodata=NODATA,
            compress="lzw",
            predictor=3,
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

            windows = list(
                iter_windows(
                    src_h.width,
                    src_h.height
                )
            )

            total = len(windows)

            for number, window in enumerate(
                windows,
                start=1
            ):
                high = read_array(src_h, window)
                medium = read_array(src_m, window)
                low = read_array(src_l, window)

                valid = (
                    np.isfinite(high) & (high >= 0)
                    & np.isfinite(medium) & (medium >= 0)
                    & np.isfinite(low) & (low >= 0)
                )

                output = np.full(
                    high.shape,
                    NODATA,
                    dtype=np.float32
                )

                if np.any(valid):
                    composite = calculate_composite(
                        high,
                        medium,
                        low,
                        valid
                    )

                    output[valid] = composite[valid]

                dst.write(
                    output,
                    1,
                    window=window
                )

                if number % 100 == 0 or number == total:
                    print(
                        f"  Composite：{number}/{total}",
                        flush=True
                    )

    print(f"已保存：{COMPOSITE_TIF}")


# ============================================================
# 5. Country and regional boundaries
# ============================================================
def load_world():
    print("\n2/5 读取并检查国家边界……")

    world = gpd.read_file(BOUNDARY_GPKG)

    if "gaul0_name" not in world.columns:
        raise KeyError(
            "边界文件缺少 gaul0_name 字段。"
        )

    world = world[
        world.geometry.notna()
        & ~world.geometry.is_empty
    ].copy()

    invalid = ~world.geometry.is_valid

    if invalid.any():
        world.loc[
            invalid,
            "geometry"
        ] = world.loc[
            invalid,
            "geometry"
        ].buffer(0)

    world = world.dissolve(
        by="gaul0_name",
        as_index=False
    )

    if world.crs is None:
        world = world.set_crs("EPSG:4326")

    world = world.to_crs("EPSG:4326")

    lookup = {
        normalize_name(name): name
        for name in world["gaul0_name"]
    }

    unmatched = []

    for region, countries in REGION_COUNTRIES.items():
        for country in countries:
            if normalize_name(country) not in lookup:
                unmatched.append({
                    "Region": region,
                    "Country": country
                })

    if unmatched:
        unmatched_df = pd.DataFrame(unmatched)

        unmatched_df.to_csv(
            OUT_DIR / "unmatched_country_names.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(unmatched_df.to_string(index=False))

        raise ValueError(
            "存在未匹配国家，详见 "
            "unmatched_country_names.csv"
        )

    print(
        f"读取到 {len(world)} 个国家或地区，"
        "所有区域国家名均匹配成功。"
    )

    return world, lookup


def merge_countries(world, lookup, countries):
    names = [
        lookup[normalize_name(country)]
        for country in countries
    ]

    selected = world[
        world["gaul0_name"].isin(names)
    ]

    return unary_union(
        selected.geometry.tolist()
    )


def build_regions(world, lookup, raster_crs):
    print("\n3/5 构建分析区域……")

    regions = {
        region: merge_countries(
            world,
            lookup,
            countries
        )
        for region, countries in REGION_COUNTRIES.items()
    }

    # Eastern and western United States.
    usa = merge_countries(
        world,
        lookup,
        ["United States of America"]
    )

    regions["Eastern United States"] = usa.intersection(
        box(-100, 20, -60, 72)
    )

    regions["Western United States"] = usa.intersection(
        box(-180, 20, -100, 72)
    )

    # Northern and southern Canada.
    canada = merge_countries(
        world,
        lookup,
        ["Canada"]
    )

    regions["Southern Canada"] = canada.intersection(
        box(-180, -90, 180, 55)
    )

    regions["Northern Canada"] = canada.intersection(
        box(-180, 55, 180, 90)
    )

    # Eastern and western China.
    china = merge_countries(
        world,
        lookup,
        ["China"]
    )

    regions["Eastern China"] = china.intersection(
        box(105, -90, 180, 90)
    )

    regions["Western China"] = china.intersection(
        box(-180, -90, 105, 90)
    )

    # Southeastern Australia.
    australia = merge_countries(
        world,
        lookup,
        ["Australia"]
    )

    southeast_australia = australia.intersection(
        box(135, -90, 180, -25)
    )

    regions["Southeastern Australia"] = (
        southeast_australia
    )

    regions["Rest of Australia"] = (
        australia.difference(southeast_australia)
    )

    regions = {
        name: geometry
        for name, geometry in regions.items()
        if geometry is not None
        and not geometry.is_empty
    }

    region_gdf = gpd.GeoDataFrame(
        {"Region": list(regions.keys())},
        geometry=list(regions.values()),
        crs="EPSG:4326"
    )

    region_gdf = region_gdf.to_crs(
        raster_crs
    )

    if REGION_GPKG.exists():
        REGION_GPKG.unlink()

    region_gdf.to_file(
        REGION_GPKG,
        driver="GPKG"
    )

    print(
        f"已生成 {len(region_gdf)} 个区域。"
    )

    return region_gdf


# ============================================================
# 6. Regional statistics: full SDI distribution
# ============================================================
def update_histogram(hist, values, weights):
    """Assign zero values to the lowest bin using SDI_EPSILON; assign values above HIST_MAX
    to the highest bin.
    """
    safe_values = np.clip(
        np.maximum(values, SDI_EPSILON),
        HIST_MIN,
        HIST_MAX
    )

    local_hist, _ = np.histogram(
        safe_values,
        bins=HIST_EDGES,
        weights=weights
    )

    hist += local_hist


def classify_distribution_type(row):
    """Classify regional patterns from the full SDI distribution. This descriptive
    classification is not an additional statistical model.
    """

    deficit = row["Deficit_total_pct"]       # SDI < 0.8
    near = row["Near_1_pct"]                 # 0.8 <= SDI <= 1.2
    surplus = row["Surplus_total_pct"]       # SDI > 1.2
    severe_deficit = row["Below_0_50_pct"]   # SDI < 0.5
    high_surplus = row["Above_2_00_pct"]     # SDI > 2.0
    polarized = row["Polarization_pct"]

    if near >= 50:
        return "Benchmark-concentrated"

    if deficit >= 60 and surplus < 20:
        return "Deficit-dominated"

    if surplus >= 50 and deficit < 25:
        return "Surplus-dominated"

    if severe_deficit >= 20 and high_surplus >= 10:
        return "Strongly polarized"

    if polarized >= 35 and near < 35:
        return "Polarized"

    if deficit > surplus:
        return "Moderately deficit-skewed"

    if surplus > deficit:
        return "Moderately surplus-skewed"

    return "Mixed"


def summarize_regions(region_gdf):
    print("\n4/5 统计区域偏离指数完整分布……")

    rows = []

    with rasterio.open(PATH_HIGH) as src_h, \
         rasterio.open(PATH_MEDIUM) as src_m, \
         rasterio.open(PATH_LOW) as src_l, \
         rasterio.open(COMPOSITE_TIF) as src_c:

        total_regions = len(region_gdf)

        for number, row in enumerate(
            region_gdf.itertuples(),
            start=1
        ):
            region_name = row.Region
            geometry = row.geometry

            print(
                f"[{number}/{total_regions}] {region_name}",
                flush=True
            )

            try:
                region_window = geometry_window(
                    src_c,
                    [geometry]
                )
            except Exception:
                print("  区域不与栅格相交，跳过。")
                continue

            total_area = 0.0

            # Areas in the six SDI classes.
            # 0: <0.25
            # 1: 0.25-0.50
            # 2: 0.50-0.80
            # 3: 0.80-1.20
            # 4: 1.20-2.00
            # 5: >2.00
            class_area = np.zeros(
                6,
                dtype=np.float64
            )

            hist_high = np.zeros(
                HIST_BINS,
                dtype=np.float64
            )

            hist_medium = np.zeros(
                HIST_BINS,
                dtype=np.float64
            )

            hist_low = np.zeros(
                HIST_BINS,
                dtype=np.float64
            )

            hist_composite = np.zeros(
                HIST_BINS,
                dtype=np.float64
            )

            for window in iter_subwindows(
                region_window
            ):
                high = read_array(src_h, window)
                medium = read_array(src_m, window)
                low = read_array(src_l, window)
                composite = read_array(src_c, window)

                local_transform = window_transform(
                    window,
                    src_c.transform
                )

                region_mask = rasterize(
                    [(geometry, 1)],
                    out_shape=composite.shape,
                    transform=local_transform,
                    fill=0,
                    dtype="uint8",
                    all_touched=False
                ).astype(bool)

                valid = (
                    region_mask
                    & np.isfinite(high) & (high >= 0)
                    & np.isfinite(medium) & (medium >= 0)
                    & np.isfinite(low) & (low >= 0)
                    & np.isfinite(composite)
                    & (composite > 0)
                )

                if not np.any(valid):
                    continue

                areas = pixel_area(
                    src_c,
                    window
                )[valid]

                h_values = high[valid].astype(np.float64)
                m_values = medium[valid].astype(np.float64)
                l_values = low[valid].astype(np.float64)
                c_values = composite[valid].astype(np.float64)

                total_area += areas.sum()

                classes = np.digitize(
                    c_values,
                    CLASS_BINS,
                    right=False
                )

                class_area += np.bincount(
                    classes,
                    weights=areas,
                    minlength=6
                )

                update_histogram(
                    hist_high,
                    h_values,
                    areas
                )

                update_histogram(
                    hist_medium,
                    m_values,
                    areas
                )

                update_histogram(
                    hist_low,
                    l_values,
                    areas
                )

                update_histogram(
                    hist_composite,
                    c_values,
                    areas
                )

            if total_area <= 0:
                print("  无有效像元，跳过。")
                continue

            shares = class_area / total_area * 100

            median_high = weighted_hist_median(
                hist_high,
                HIST_EDGES
            )

            median_medium = weighted_hist_median(
                hist_medium,
                HIST_EDGES
            )

            median_low = weighted_hist_median(
                hist_low,
                HIST_EDGES
            )

            median_composite = weighted_hist_median(
                hist_composite,
                HIST_EDGES
            )

            component_medians = {
                "High intensity": median_high,
                "Medium intensity": median_medium,
                "Low intensity": median_low
            }

            main_deficit = min(
                component_medians,
                key=component_medians.get
            )

            main_advantage = max(
                component_medians,
                key=component_medians.get
            )

            # --------------------------------------------
            # SDI distribution metrics.
            # --------------------------------------------
            below_0_50 = shares[0] + shares[1]
            below_0_80 = shares[0] + shares[1] + shares[2]
            near_1 = shares[3]
            above_1_20 = shares[4] + shares[5]
            above_2 = shares[5]

            deficit_total = below_0_80
            surplus_total = above_1_20

            outside_benchmark = 100 - near_1

            # Strong departures at both tails: severe deficit and high surplus.
            strong_inequality = below_0_50 + above_2

            # Polarization: severe deficit and marked surplus.
            polarization = below_0_50 + above_1_20

            # Positive values indicate deficit dominance; negative values indicate surplus dominance.
            deficit_surplus_gap = deficit_total - surplus_total

            result = {
                "Region": region_name,

                "Valid_area_km2":
                    total_area / 1_000_000,

                "Composite_median":
                    median_composite,

                "High_deviation_median":
                    median_high,

                "Medium_deviation_median":
                    median_medium,

                "Low_deviation_median":
                    median_low,

                "Main_deficit_component":
                    main_deficit,

                "Main_advantage_component":
                    main_advantage,

                # Full six-class distribution.
                "Extreme_deficit_lt_0_25_pct":
                    shares[0],

                "Severe_deficit_0_25_0_50_pct":
                    shares[1],

                "Moderate_deficit_0_50_0_80_pct":
                    shares[2],

                "Near_benchmark_0_80_1_20_pct":
                    shares[3],

                "Relative_surplus_1_20_2_00_pct":
                    shares[4],

                "High_surplus_gt_2_00_pct":
                    shares[5],

                # Aggregate metrics.
                "Below_0_50_pct":
                    below_0_50,

                "Below_0_80_pct":
                    below_0_80,

                "Near_1_pct":
                    near_1,

                "Above_1_20_pct":
                    above_1_20,

                "Above_2_00_pct":
                    above_2,

                "Deficit_total_pct":
                    deficit_total,

                "Surplus_total_pct":
                    surplus_total,

                "Outside_benchmark_pct":
                    outside_benchmark,

                "Strong_inequality_pct":
                    strong_inequality,

                "Polarization_pct":
                    polarization,

                "Deficit_surplus_gap_pct":
                    deficit_surplus_gap
            }

            result["Distribution_type"] = (
                classify_distribution_type(result)
            )

            rows.append(result)

            print(
                f"  Median={median_composite:.3f}，"
                f"不足<0.8={deficit_total:.2f}%，"
                f"接近基准={near_1:.2f}%，"
                f"富余>1.2={surplus_total:.2f}%，"
                f"强偏离={strong_inequality:.2f}%，"
                f"类型={result['Distribution_type']}",
                flush=True
            )

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError(
            "没有获得任何有效区域统计结果。"
        )

    result = result.sort_values(
        "Outside_benchmark_pct",
        ascending=False
    ).reset_index(drop=True)

    result.to_csv(
        OUT_DIR / "regional_deviation_distribution_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    return result

# ============================================================
# 7. Export distributions, regional types and text summaries
# ============================================================
def export_results(result):
    print("\n5/5 输出完整SDI分布分析……")

    # --------------------------------------------------------
    # 1. Full distribution table
    # --------------------------------------------------------
    distribution_cols = [
        "Region",
        "Distribution_type",
        "Composite_median",
        "Extreme_deficit_lt_0_25_pct",
        "Severe_deficit_0_25_0_50_pct",
        "Moderate_deficit_0_50_0_80_pct",
        "Near_benchmark_0_80_1_20_pct",
        "Relative_surplus_1_20_2_00_pct",
        "High_surplus_gt_2_00_pct",
        "Deficit_total_pct",
        "Near_1_pct",
        "Surplus_total_pct",
        "Outside_benchmark_pct",
        "Strong_inequality_pct",
        "Polarization_pct",
        "Deficit_surplus_gap_pct",
        "High_deviation_median",
        "Medium_deviation_median",
        "Low_deviation_median",
        "Main_deficit_component",
        "Main_advantage_component"
    ]

    distribution_table = result[
        distribution_cols
    ].copy()

    distribution_table.to_csv(
        OUT_DIR / "regional_sdi_full_distribution.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 2. High-inequality regions: severe deficit and high surplus
    # --------------------------------------------------------
    strong_inequality_rank = result.nlargest(
        8,
        "Strong_inequality_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Strong_inequality_pct",
            "Below_0_50_pct",
            "Above_2_00_pct",
            "Near_1_pct",
            "Main_deficit_component"
        ]
    ].copy()

    strong_inequality_rank.to_csv(
        OUT_DIR / "regional_strong_inequality_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 3. Deficit-dominated regions: high SDI<0.8 share and a deficit-oriented balance
    # --------------------------------------------------------
    deficit_dominated_rank = result.sort_values(
        [
            "Deficit_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, False]
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Deficit_total_pct",
            "Below_0_50_pct",
            "Near_1_pct",
            "Surplus_total_pct",
            "Deficit_surplus_gap_pct",
            "Main_deficit_component"
        ]
    ].head(8)

    deficit_dominated_rank.to_csv(
        OUT_DIR / "regional_deficit_dominated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 4. Surplus-dominated regions: high SDI>1.2 share
    # --------------------------------------------------------
    surplus_dominated_rank = result.sort_values(
        [
            "Surplus_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, True]
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Surplus_total_pct",
            "Above_1_20_pct",
            "Above_2_00_pct",
            "Near_1_pct",
            "Deficit_total_pct",
            "Deficit_surplus_gap_pct",
            "Main_advantage_component"
        ]
    ].head(8)

    surplus_dominated_rank.to_csv(
        OUT_DIR / "regional_surplus_dominated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 5. Polarized regions: coexisting severe deficit and marked surplus
    # --------------------------------------------------------
    polarization_rank = result.nlargest(
        8,
        "Polarization_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Polarization_pct",
            "Below_0_50_pct",
            "Above_1_20_pct",
            "Near_1_pct",
            "Deficit_surplus_gap_pct"
        ]
    ].copy()

    polarization_rank.to_csv(
        OUT_DIR / "regional_polarization_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 6. Near-benchmark regions: SDI concentrated within 0.8-1.2
    # --------------------------------------------------------
    benchmark_rank = result.nlargest(
        8,
        "Near_1_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Near_1_pct",
            "Deficit_total_pct",
            "Surplus_total_pct",
            "Strong_inequality_pct"
        ]
    ].copy()

    benchmark_rank.to_csv(
        OUT_DIR / "regional_benchmark_concentrated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # ============================================================
# 7. Export SDI distributions, regional types and text summaries
# ============================================================
def export_results(result):
    print("\n5/5 输出完整SDI分布分析……")

    # --------------------------------------------------------
    # 0. Check required fields
    # --------------------------------------------------------
    required_cols = [
        "Region",
        "Distribution_type",
        "Composite_median",

        "Extreme_deficit_lt_0_25_pct",
        "Severe_deficit_0_25_0_50_pct",
        "Moderate_deficit_0_50_0_80_pct",
        "Near_benchmark_0_80_1_20_pct",
        "Relative_surplus_1_20_2_00_pct",
        "High_surplus_gt_2_00_pct",

        "Below_0_50_pct",
        "Below_0_80_pct",
        "Near_1_pct",
        "Above_1_20_pct",
        "Above_2_00_pct",

        "Deficit_total_pct",
        "Surplus_total_pct",
        "Outside_benchmark_pct",
        "Strong_inequality_pct",
        "Polarization_pct",
        "Deficit_surplus_gap_pct",

        "High_deviation_median",
        "Medium_deviation_median",
        "Low_deviation_median",
        "Main_deficit_component",
        "Main_advantage_component"
    ]

    missing_cols = [
        col for col in required_cols
        if col not in result.columns
    ]

    if missing_cols:
        raise KeyError(
            "result 中缺少以下字段，请检查第6步 summarize_regions() "
            "是否已经替换为完整分布版本：\n"
            + "\n".join(missing_cols)
        )

    # --------------------------------------------------------
    # 1. Full SDI distribution table
    # --------------------------------------------------------
    distribution_cols = [
        "Region",
        "Distribution_type",
        "Composite_median",

        "Extreme_deficit_lt_0_25_pct",
        "Severe_deficit_0_25_0_50_pct",
        "Moderate_deficit_0_50_0_80_pct",
        "Near_benchmark_0_80_1_20_pct",
        "Relative_surplus_1_20_2_00_pct",
        "High_surplus_gt_2_00_pct",

        "Deficit_total_pct",
        "Near_1_pct",
        "Surplus_total_pct",
        "Outside_benchmark_pct",
        "Strong_inequality_pct",
        "Polarization_pct",
        "Deficit_surplus_gap_pct",

        "High_deviation_median",
        "Medium_deviation_median",
        "Low_deviation_median",
        "Main_deficit_component",
        "Main_advantage_component"
    ]

    distribution_table = result[
        distribution_cols
    ].copy()

    distribution_table.to_csv(
        OUT_DIR / "regional_sdi_full_distribution.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 2. High-inequality regions
    #
    # Strong_inequality_pct = share with SDI < 0.5 or SDI > 2.0.
    # Area share with strong departures from the benchmark.
    # --------------------------------------------------------
    strong_inequality_rank = result.nlargest(
        8,
        "Strong_inequality_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Deficit_total_pct",
            "Near_1_pct",
            "Surplus_total_pct",
            "Strong_inequality_pct",
            "Below_0_50_pct",
            "Above_2_00_pct",
            "Polarization_pct",
            "Deficit_surplus_gap_pct",
            "Main_deficit_component",
            "Main_advantage_component"
        ]
    ].copy()

    strong_inequality_rank.to_csv(
        OUT_DIR / "regional_strong_inequality_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 3. Deficit-dominated regions
    #
    # Use the full deficit share (SDI<0.8), rather than only SDI<0.5.
    # Use the deficit-surplus gap to identify direction.
    # --------------------------------------------------------
    deficit_dominated_rank = result.sort_values(
        [
            "Deficit_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, False]
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Deficit_total_pct",
            "Below_0_50_pct",
            "Near_1_pct",
            "Surplus_total_pct",
            "Strong_inequality_pct",
            "Deficit_surplus_gap_pct",
            "Main_deficit_component"
        ]
    ].head(8).copy()

    deficit_dominated_rank.to_csv(
        OUT_DIR / "regional_deficit_dominated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 4. Surplus-dominated regions
    #
    # Use the full surplus share (SDI>1.2).
    # Use the deficit-surplus gap to identify direction.
    # --------------------------------------------------------
    surplus_dominated_rank = result.sort_values(
        [
            "Surplus_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, True]
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Surplus_total_pct",
            "Above_1_20_pct",
            "Above_2_00_pct",
            "Near_1_pct",
            "Deficit_total_pct",
            "Strong_inequality_pct",
            "Deficit_surplus_gap_pct",
            "Main_advantage_component"
        ]
    ].head(8).copy()

    surplus_dominated_rank.to_csv(
        OUT_DIR / "regional_surplus_dominated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 5. Polarized regions
    #
    # Polarization_pct = SDI<0.5 + SDI>1.2
    # Measure the coexistence of severe deficit and relative surplus.
    # --------------------------------------------------------
    polarization_rank = result.nlargest(
        8,
        "Polarization_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Polarization_pct",
            "Below_0_50_pct",
            "Above_1_20_pct",
            "Near_1_pct",
            "Deficit_total_pct",
            "Surplus_total_pct",
            "Deficit_surplus_gap_pct"
        ]
    ].copy()

    polarization_rank.to_csv(
        OUT_DIR / "regional_polarization_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 6. Near-benchmark regions
    #
    # Near_1_pct = 0.8 <= SDI <= 1.2
    # Most pixels are near the national benchmark for the same settlement type.
    # --------------------------------------------------------
    benchmark_rank = result.nlargest(
        8,
        "Near_1_pct"
    )[
        [
            "Region",
            "Distribution_type",
            "Composite_median",
            "Near_1_pct",
            "Deficit_total_pct",
            "Surplus_total_pct",
            "Outside_benchmark_pct",
            "Strong_inequality_pct"
        ]
    ].copy()

    benchmark_rank.to_csv(
        OUT_DIR / "regional_benchmark_concentrated_ranking.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 7. Regional classification summary
    # --------------------------------------------------------
    type_summary = (
        result.groupby("Distribution_type", as_index=False)
        .agg(
            Region_count=("Region", "count"),
            Median_of_composite_median=("Composite_median", "median"),
            Mean_deficit_total_pct=("Deficit_total_pct", "mean"),
            Mean_near_1_pct=("Near_1_pct", "mean"),
            Mean_surplus_total_pct=("Surplus_total_pct", "mean"),
            Mean_strong_inequality_pct=("Strong_inequality_pct", "mean"),
            Mean_polarization_pct=("Polarization_pct", "mean")
        )
        .sort_values(
            "Mean_strong_inequality_pct",
            ascending=False
        )
    )

    type_summary.to_csv(
        OUT_DIR / "regional_distribution_type_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    # --------------------------------------------------------
    # 8. Use the full result table for text output to retain required columns
    # --------------------------------------------------------
    top_inequality = result.nlargest(
        3,
        "Strong_inequality_pct"
    ).copy()

    top_deficit = result.sort_values(
        [
            "Deficit_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, False]
    ).head(3).copy()

    top_surplus = result.sort_values(
        [
            "Surplus_total_pct",
            "Deficit_surplus_gap_pct"
        ],
        ascending=[False, True]
    ).head(3).copy()

    top_polarized = result.nlargest(
        3,
        "Polarization_pct"
    ).copy()

    top_benchmark = result.nlargest(
        3,
        "Near_1_pct"
    ).copy()

    # --------------------------------------------------------
    # 9. Generate readable summaries
    # --------------------------------------------------------
    def line_full_distribution(row):
        return (
            f"{row.Region}: median={row.Composite_median:.2f}, "
            f"deficit (<0.8)={row.Deficit_total_pct:.1f}%, "
            f"near benchmark (0.8-1.2)={row.Near_1_pct:.1f}%, "
            f"surplus (>1.2)={row.Surplus_total_pct:.1f}%, "
            f"strong deviation (<0.5 or >2.0)="
            f"{row.Strong_inequality_pct:.1f}%, "
            f"type={row.Distribution_type}"
        )

    inequality_lines = [
        line_full_distribution(row)
        for row in top_inequality.itertuples()
    ]

    deficit_lines = [
        (
            f"{row.Region}: deficit areas (SDI<0.8) covered "
            f"{row.Deficit_total_pct:.1f}% of valid area, "
            f"near-benchmark areas covered {row.Near_1_pct:.1f}%, "
            f"and surplus areas (SDI>1.2) covered "
            f"{row.Surplus_total_pct:.1f}%; "
            f"main deficit component={row.Main_deficit_component}"
        )
        for row in top_deficit.itertuples()
    ]

    surplus_lines = [
        (
            f"{row.Region}: surplus areas (SDI>1.2) covered "
            f"{row.Surplus_total_pct:.1f}% of valid area, "
            f"near-benchmark areas covered {row.Near_1_pct:.1f}%, "
            f"and deficit areas (SDI<0.8) covered "
            f"{row.Deficit_total_pct:.1f}%; "
            f"main advantage component={row.Main_advantage_component}"
        )
        for row in top_surplus.itertuples()
    ]

    polarized_lines = [
        (
            f"{row.Region}: polarization={row.Polarization_pct:.1f}%, "
            f"with severe deficits (SDI<0.5) accounting for "
            f"{row.Below_0_50_pct:.1f}% and relative surplus "
            f"(SDI>1.2) accounting for {row.Above_1_20_pct:.1f}%"
        )
        for row in top_polarized.itertuples()
    ]

    benchmark_lines = [
        (
            f"{row.Region}: {row.Near_1_pct:.1f}% of valid area "
            f"was close to the benchmark (0.8-1.2), "
            f"with strong deviation covering only "
            f"{row.Strong_inequality_pct:.1f}%"
        )
        for row in top_benchmark.itertuples()
    ]

    text = f"""
GLOBAL COMPOSITE DEVIATION INDEX: FULL REGIONAL DISTRIBUTION SUMMARY

Definition
----------
The deviation index measures local sports accessibility relative
to the national benchmark of the same urban-rural settlement class.
A value of 1 indicates the benchmark. Values below 1 indicate
relative undersupply, whereas values above 1 indicate relative advantage.

Classification
--------------
< 0.25      Extreme deficit
0.25-0.50  Severe deficit
0.50-0.80  Moderate deficit
0.80-1.20  Near benchmark
1.20-2.00  Relative surplus
> 2.00      High relative surplus

Analytical logic
----------------
Regional inequality is evaluated using the complete SDI distribution
rather than a single threshold. A region can be deficit-dominated,
surplus-dominated, benchmark-concentrated, or polarized depending on
the relative shares of deficit areas (SDI<0.8), near-benchmark areas
(0.8-1.2), and surplus areas (SDI>1.2).

Regions with strongest overall deviation
----------------------------------------
{chr(10).join("- " + line for line in inequality_lines)}

Deficit-dominated regions
-------------------------
{chr(10).join("- " + line for line in deficit_lines)}

Surplus-dominated regions
-------------------------
{chr(10).join("- " + line for line in surplus_lines)}

Polarized regions
-----------------
{chr(10).join("- " + line for line in polarized_lines)}

Benchmark-concentrated regions
------------------------------
{chr(10).join("- " + line for line in benchmark_lines)}

Suggested Results wording
-------------------------
The composite deviation index revealed substantial regional differences
in the full distribution of within-country relative sports accessibility.
Rather than being characterized by a single deficit threshold, regional
inequality was assessed from the joint distribution of deficit areas
(SDI<0.8), near-benchmark areas (0.8-1.2), and surplus areas (SDI>1.2).

The strongest overall deviation occurred in
{", ".join(top_inequality["Region"].tolist())}, where the share of
strongly deviating areas, defined as SDI<0.5 or SDI>2.0, ranged from
{top_inequality["Strong_inequality_pct"].min():.1f}% to
{top_inequality["Strong_inequality_pct"].max():.1f}%.
Deficit-dominated distributions were most evident in
{", ".join(top_deficit["Region"].tolist())}, whereas surplus-dominated
distributions were most evident in
{", ".join(top_surplus["Region"].tolist())}.
Polarized distributions, where severe deficits and relative surpluses
coexisted, were most pronounced in
{", ".join(top_polarized["Region"].tolist())}.

These results describe relative disparities against national
urban-rural settlement benchmarks and should not be interpreted as
direct comparisons of absolute accessibility between regions.
""".strip()

    (
        OUT_DIR / "global_deviation_distribution_findings.txt"
    ).write_text(
        text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 10. Print a summary
    # --------------------------------------------------------
    print("\n完整SDI分布表已保存：")
    print(OUT_DIR / "regional_sdi_full_distribution.csv")

    print("\n区域类型汇总表已保存：")
    print(OUT_DIR / "regional_distribution_type_summary.csv")

    print("\n强不平等区域：")
    print(
        strong_inequality_rank.head(5).to_string(index=False)
    )

    print("\n不足主导区域：")
    print(
        deficit_dominated_rank.head(5).to_string(index=False)
    )

    print("\n富余主导区域：")
    print(
        surplus_dominated_rank.head(5).to_string(index=False)
    )

    print("\n极化区域：")
    print(
        polarization_rank.head(5).to_string(index=False)
    )

    print("\n接近基准区域：")
    print(
        benchmark_rank.head(5).to_string(index=False)
    )

    print("\n结果已保存到：")
    print(OUT_DIR)
# ============================================================
# 8. Main workflow
# ============================================================
def main():
    required = [
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW,
        BOUNDARY_GPKG
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    check_alignment([
        PATH_HIGH,
        PATH_MEDIUM,
        PATH_LOW
    ])

    # Reuse existing output when available.
    if COMPOSITE_TIF.exists():
        print(
            f"\n综合偏离指数 TIF 已存在，直接使用：\n"
            f"{COMPOSITE_TIF}"
        )
    else:
        create_composite_tif()

    with rasterio.open(COMPOSITE_TIF) as src:
        raster_crs = src.crs

    world, lookup = load_world()

    regions = build_regions(
        world,
        lookup,
        raster_crs
    )

    result = summarize_regions(
        regions
    )

    export_results(
        result
    )

    print("\n全部完成。")


if __name__ == "__main__":
    main()