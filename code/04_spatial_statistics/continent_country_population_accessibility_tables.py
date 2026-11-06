import re
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_window, rasterize
from rasterio.windows import Window, transform as window_transform
from shapely.ops import unary_union


# ============================================================
# 1. Paths and parameters
# ============================================================

# Use the existing composite accessibility TIF.
COMPOSITE_TIF = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "accessibility_colour/global_regional_statistics/"
    "Global_Composite_Accessibility_raw.tif"
)

PATH_POP = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "population_data/population_aligned_accessibility.tif"
)

BOUNDARY_GPKG = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/data/"
    "global_country_boundaries1.gpkg"
)

OUT_DIR = Path(
    "/home/storageSDA1/fyz_zrh/experience_new/result/"
    "continent_country_population_accessibility_tables"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_SIZE = 1024
HIST_BINS = 3000

PERCENTILES = {
    "P10": 0.10,
    "P25": 0.25,
    "P50": 0.50,
    "P75": 0.75,
    "P90": 0.90,
}


# ============================================================
# 2. Construct six continents using the country-region lookup
# ============================================================

REGION_COUNTRIES = {'Western Europe': ['United Kingdom of Great Britain and Northern Ireland',
                    'Ireland',
                    'France',
                    'Belgium',
                    'Netherlands (Kingdom of the)',
                    'Luxembourg',
                    'Germany',
                    'Switzerland',
                    'Austria',
                    'Liechtenstein',
                    'Monaco'],
 'Northern Europe': ['Norway', 'Sweden', 'Finland', 'Denmark', 'Iceland'],
 'Southern Europe': ['Spain',
                     'Portugal',
                     'Italy',
                     'Greece',
                     'Malta',
                     'Cyprus',
                     'San Marino',
                     'Holy See'],
 'Eastern Europe': ['Poland',
                    'Czechia',
                    'Slovakia',
                    'Hungary',
                    'Romania',
                    'Bulgaria',
                    'Belarus',
                    'Ukraine',
                    'Republic of Moldova',
                    'Russian Federation',
                    'Estonia',
                    'Latvia',
                    'Lithuania',
                    'Albania',
                    'Bosnia and Herzegovina',
                    'Croatia',
                    'Montenegro',
                    'North Macedonia',
                    'Serbia',
                    'Slovenia'],
 'Mexico and Central America': ['Mexico',
                                'Belize',
                                'Guatemala',
                                'Honduras',
                                'El Salvador',
                                'Nicaragua',
                                'Costa Rica',
                                'Panama'],
 'Caribbean': ['Cuba',
               'Haiti',
               'Dominican Republic',
               'Jamaica',
               'Bahamas',
               'Trinidad And Tobago',
               'Barbados',
               'Antigua And Barbuda',
               'Dominica',
               'Grenada',
               'Saint Lucia',
               'Saint Vincent and the Grenadines',
               'Saint Kitts And Nevis'],
 'Japan and South Korea': ['Japan', 'Republic Of Korea'],
 'South Asia': ['Afghanistan',
                'Pakistan',
                'India',
                'Bangladesh',
                'Nepal',
                'Bhutan',
                'Sri Lanka',
                'Maldives'],
 'Southeast Asia': ['Myanmar',
                    'Thailand',
                    "Lao People's Democratic Republic",
                    'Cambodia',
                    'Viet Nam',
                    'Malaysia',
                    'Singapore',
                    'Indonesia',
                    'Philippines',
                    'Brunei Darussalam',
                    'Timor-Leste'],
 'Central Asia': ['Kazakhstan',
                  'Kyrgyzstan',
                  'Tajikistan',
                  'Turkmenistan',
                  'Uzbekistan',
                  'Mongolia'],
 'Middle East': ['Türkiye',
                 'Georgia',
                 'Armenia',
                 'Azerbaijan',
                 'Iran (Islamic Republic Of)',
                 'Iraq',
                 'Syrian Arab Republic',
                 'Lebanon',
                 'Israel',
                 'Palestine',
                 'Jordan',
                 'Saudi Arabia',
                 'Yemen',
                 'Oman',
                 'United Arab Emirates',
                 'Qatar',
                 'Bahrain',
                 'Kuwait'],
 'North Africa': ['Morocco', 'Algeria', 'Tunisia', 'Libya', 'Egypt', 'Western Sahara'],
 'Sub-Saharan Africa': ['Mauritania',
                        'Mali',
                        'Niger',
                        'Chad',
                        'Sudan',
                        'South Sudan',
                        'Senegal',
                        'Gambia',
                        'Guinea-Bissau',
                        'Guinea',
                        'Sierra Leone',
                        'Liberia',
                        "C?te D'Ivoire",
                        'Ghana',
                        'Togo',
                        'Benin',
                        'Burkina Faso',
                        'Nigeria',
                        'Cameroon',
                        'Central African Republic',
                        'Equatorial Guinea',
                        'Gabon',
                        'Congo',
                        'Democratic Republic of the Congo',
                        'Uganda',
                        'Kenya',
                        'Rwanda',
                        'Burundi',
                        'Ethiopia',
                        'Eritrea',
                        'Djibouti',
                        'Somalia',
                        'Angola',
                        'Zambia',
                        'Zimbabwe',
                        'Malawi',
                        'Mozambique',
                        'Namibia',
                        'Botswana',
                        'South Africa',
                        'Lesotho',
                        'Eswatini',
                        'Madagascar',
                        'United Republic of Tanzania'],
 'South America': ['Argentina',
                   'Bolivia (Plurinational State of)',
                   'Brazil',
                   'Chile',
                   'Colombia',
                   'Ecuador',
                   'Guyana',
                   'Paraguay',
                   'Peru',
                   'Suriname',
                   'Uruguay',
                   'Venezuela (Bolivarian Republic Of)'],
 'New Zealand and Pacific Islands': ['New Zealand',
                                     'Papua New Guinea',
                                     'Fiji',
                                     'Solomon Islands',
                                     'Vanuatu',
                                     'Samoa',
                                     'Tonga',
                                     'Kiribati',
                                     'Micronesia (Federated States of)',
                                     'Palau',
                                     'Marshall Islands',
                                     'Nauru',
                                     'Tuvalu']}

CONTINENT_COMPONENTS = {
    "Africa": ["North Africa", "Sub-Saharan Africa"],
    "Asia": [
        "Japan and South Korea",
        "South Asia",
        "Southeast Asia",
        "Central Asia",
        "Middle East",
    ],
    "Europe": [
        "Western Europe",
        "Northern Europe",
        "Southern Europe",
        "Eastern Europe",
    ],
    "North America": ["Mexico and Central America", "Caribbean"],
    "South America": ["South America"],
    "Oceania": ["New Zealand and Pacific Islands"],
}

EXTRA_CONTINENT_COUNTRIES = {
    "Africa": [],
    "Asia": ["China"],
    "Europe": [],
    "North America": ["United States of America", "Canada"],
    "South America": [],
    "Oceania": ["Australia"],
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
                min(block_size, height - row),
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
                min(block_size, row1 - row),
            )


def read_array(src, window=None):
    arr = src.read(
        1,
        window=window,
        masked=True,
    ).astype(np.float32)

    return np.asarray(
        arr.filled(np.nan),
        dtype=np.float32,
    )


def read_population(src, window=None):
    pop = read_array(src, window)

    valid = np.isfinite(pop) & (pop > 0)

    out = np.full(
        pop.shape,
        np.nan,
        dtype=np.float32,
    )
    out[valid] = pop[valid]

    return out


def check_alignment(paths):
    with rasterio.open(paths[0]) as ref:
        reference = (
            ref.width,
            ref.height,
            ref.crs,
            ref.transform,
        )

    for path in paths[1:]:
        with rasterio.open(path) as src:
            current = (
                src.width,
                src.height,
                src.crs,
                src.transform,
            )

            if (
                current[0] != reference[0]
                or current[1] != reference[1]
                or current[2] != reference[2]
                or not current[3].almost_equals(reference[3])
            ):
                raise ValueError(f"栅格未对齐：{path}")

    print("Composite TIF 与人口 TIF 已对齐。")


# ============================================================
# 4. Global composite accessibility range
# ============================================================

def composite_range():
    minimum = np.inf
    maximum = -np.inf

    with rasterio.open(COMPOSITE_TIF) as src:
        for window in iter_windows(
            src.width,
            src.height,
        ):
            arr = read_array(src, window)
            valid = np.isfinite(arr)

            if np.any(valid):
                minimum = min(
                    minimum,
                    float(arr[valid].min()),
                )
                maximum = max(
                    maximum,
                    float(arr[valid].max()),
                )

    return minimum, maximum


def weighted_hist_quantile(hist, edges, q):
    cumulative = np.cumsum(hist)

    if cumulative[-1] <= 0:
        return np.nan

    target = q * cumulative[-1]

    index = np.searchsorted(
        cumulative,
        target,
    )

    index = np.clip(
        index,
        0,
        len(hist) - 1,
    )

    return float(
        (edges[index] + edges[index + 1]) / 2
    )


# ============================================================
# 5. Global population-weighted thresholds
# ============================================================

def global_population_thresholds():
    print("\n1/5 计算全球人口加权分位数阈值……")

    minimum, maximum = composite_range()

    edges = np.linspace(
        minimum,
        maximum,
        HIST_BINS + 1,
    )

    histogram = np.zeros(
        HIST_BINS,
        dtype=np.float64,
    )

    total_population = 0.0

    with rasterio.open(COMPOSITE_TIF) as src_a, \
         rasterio.open(PATH_POP) as src_p:

        for window in iter_windows(
            src_a.width,
            src_a.height,
        ):
            accessibility = read_array(src_a, window)
            pop = read_population(src_p, window)

            valid = (
                np.isfinite(accessibility)
                & np.isfinite(pop)
            )

            if not np.any(valid):
                continue

            values = accessibility[valid].astype(np.float64)
            weights = pop[valid].astype(np.float64)

            total_population += weights.sum()

            hist, _ = np.histogram(
                values,
                bins=edges,
                weights=weights,
            )

            histogram += hist

    thresholds = {
        name: weighted_hist_quantile(
            histogram,
            edges,
            q,
        )
        for name, q in PERCENTILES.items()
    }

    pd.DataFrame(
        thresholds.items(),
        columns=[
            "Percentile",
            "Composite_threshold",
        ],
    ).to_csv(
        OUT_DIR / "global_population_weighted_thresholds.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    print(
        f"全球有效人口总量：{total_population:,.0f}"
    )
    print(thresholds)

    return thresholds, edges


# ============================================================
# 6. Read country boundaries
# ============================================================

def load_world():
    print("\n2/5 读取国家边界……")

    world = gpd.read_file(BOUNDARY_GPKG)

    if "gaul0_name" not in world.columns:
        raise KeyError(
            "国家边界文件缺少 gaul0_name 字段。"
        )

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
        as_index=False,
    )

    if world.crs is None:
        world = world.set_crs("EPSG:4326")

    world = world.to_crs("EPSG:4326")

    available = {
        normalize_name(x): x
        for x in world["gaul0_name"]
    }

    print(
        f"读取到 {len(world)} 个国家或地区。"
    )

    return world, available


# ============================================================
# 7. Construct six continent boundaries
# ============================================================

def continent_country_names(continent):
    names = []

    for component in CONTINENT_COMPONENTS[continent]:
        names.extend(
            REGION_COUNTRIES[component]
        )

    names.extend(
        EXTRA_CONTINENT_COUNTRIES[continent]
    )

    return list(dict.fromkeys(names))


def build_continents(
    world,
    available,
    raster_crs,
):
    print("\n3/5 构建六大洲边界……")

    records = []
    unmatched_rows = []

    for continent in [
        "Africa",
        "Asia",
        "Europe",
        "North America",
        "South America",
        "Oceania",
    ]:
        requested = continent_country_names(continent)

        matched_names = []

        for country in requested:
            key = normalize_name(country)

            if key in available:
                matched_names.append(
                    available[key]
                )
            else:
                unmatched_rows.append({
                    "Continent": continent,
                    "Country_requested": country,
                })

        selected = world[
            world["gaul0_name"].isin(
                matched_names
            )
        ]

        if selected.empty:
            raise ValueError(
                f"{continent} 没有匹配到国家。"
            )

        records.append({
            "Continent": continent,
            "Country_count": len(matched_names),
            "geometry": unary_union(
                selected.geometry.tolist()
            ),
        })

    if unmatched_rows:
        pd.DataFrame(
            unmatched_rows
        ).to_csv(
            OUT_DIR
            / "unmatched_continent_country_names.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(
            "存在未匹配国家名，详见 "
            "unmatched_continent_country_names.csv"
        )

    continents = gpd.GeoDataFrame(
        records,
        crs="EPSG:4326",
    ).to_crs(raster_crs)

    return continents


# ============================================================
# 8. Shared statistical functions
# ============================================================

def classify(values, thresholds):
    return np.digitize(
        values,
        [
            thresholds["P10"],
            thresholds["P25"],
            thresholds["P50"],
            thresholds["P75"],
            thresholds["P90"],
        ],
    )


def summarize_geometries(
    gdf,
    name_field,
    thresholds,
    hist_edges,
    output_csv,
):
    results = []

    with rasterio.open(COMPOSITE_TIF) as src_a, \
         rasterio.open(PATH_POP) as src_p:

        total = len(gdf)

        for number, row in enumerate(
            gdf.itertuples(),
            start=1,
        ):
            name = getattr(row, name_field)
            geometry = row.geometry

            print(
                f"[{number}/{total}] {name}",
                flush=True,
            )

            try:
                region_window = geometry_window(
                    src_a,
                    [geometry],
                )
            except Exception:
                print("  无有效窗口，跳过")
                continue

            total_population = 0.0
            weighted_sum = 0.0
            weighted_square = 0.0

            class_population = np.zeros(
                6,
                dtype=np.float64,
            )

            region_hist = np.zeros(
                HIST_BINS,
                dtype=np.float64,
            )

            valid_pixel_count = 0

            for window in iter_subwindows(
                region_window
            ):
                accessibility = read_array(
                    src_a,
                    window,
                )

                pop = read_population(
                    src_p,
                    window,
                )

                if (
                    not np.any(
                        np.isfinite(accessibility)
                    )
                    or not np.any(
                        np.isfinite(pop)
                    )
                ):
                    continue

                transform = window_transform(
                    window,
                    src_a.transform,
                )

                mask = rasterize(
                    [(geometry, 1)],
                    out_shape=accessibility.shape,
                    transform=transform,
                    fill=0,
                    dtype="uint8",
                ).astype(bool)

                valid = (
                    mask
                    & np.isfinite(accessibility)
                    & np.isfinite(pop)
                )

                if not np.any(valid):
                    continue

                values = accessibility[
                    valid
                ].astype(np.float64)

                weights = pop[
                    valid
                ].astype(np.float64)

                valid_pixel_count += int(
                    valid.sum()
                )

                total_population += (
                    weights.sum()
                )

                weighted_sum += np.sum(
                    values * weights
                )

                weighted_square += np.sum(
                    values ** 2 * weights
                )

                classes = classify(
                    values,
                    thresholds,
                )

                class_population += np.bincount(
                    classes,
                    weights=weights,
                    minlength=6,
                )

                hist, _ = np.histogram(
                    values,
                    bins=hist_edges,
                    weights=weights,
                )

                region_hist += hist

            if total_population <= 0:
                print(
                    "  无有效人口，跳过"
                )
                continue

            mean = (
                weighted_sum
                / total_population
            )

            variance = (
                weighted_square
                / total_population
                - mean ** 2
            )

            sd = np.sqrt(
                max(variance, 0)
            )

            p10 = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.10,
            )

            p25 = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.25,
            )

            p50 = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.50,
            )

            p75 = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.75,
            )

            p90 = weighted_hist_quantile(
                region_hist,
                hist_edges,
                0.90,
            )

            shares = (
                class_population
                / total_population
                * 100
            )

            results.append({
                name_field: name,
                "Population_with_valid_accessibility":
                    total_population,
                "Valid_pixel_count":
                    valid_pixel_count,

                "Population_weighted_mean":
                    mean,
                "Population_weighted_SD":
                    sd,

                "Population_weighted_P10":
                    p10,
                "Population_weighted_P25":
                    p25,
                "Population_weighted_median":
                    p50,
                "Population_weighted_P75":
                    p75,
                "Population_weighted_P90":
                    p90,

                "Population_in_global_bottom10_pct":
                    shares[0],
                "Population_in_global_10_25_pct":
                    shares[1],
                "Population_in_global_25_50_pct":
                    shares[2],
                "Population_in_global_50_75_pct":
                    shares[3],
                "Population_in_global_75_90_pct":
                    shares[4],
                "Population_in_global_top10_pct":
                    shares[5],

                "Population_in_global_bottom25_pct":
                    shares[0] + shares[1],
                "Population_in_global_top25_pct":
                    shares[4] + shares[5],

                "_Bottom10_population":
                    class_population[0],
                "_Top10_population":
                    class_population[5],
                "_Bottom25_population":
                    class_population[0]
                    + class_population[1],
                "_Top25_population":
                    class_population[4]
                    + class_population[5],
            })

            print(
                f"  Pop={total_population:,.0f}, "
                f"Mean={mean:.4f}, "
                f"Bottom10={shares[0]:.2f}%, "
                f"Top10={shares[5]:.2f}%",
                flush=True,
            )

    result = pd.DataFrame(results)

    if result.empty:
        raise ValueError(
            f"{name_field} 没有获得统计结果。"
        )

    # Calculate global composition across all regions in the table.
    result["Share_of_total_valid_population_pct"] = (
        result[
            "Population_with_valid_accessibility"
        ]
        / result[
            "Population_with_valid_accessibility"
        ].sum()
        * 100
    )

    result["Share_of_global_bottom10_population_pct"] = (
        result["_Bottom10_population"]
        / result["_Bottom10_population"].sum()
        * 100
    )

    result["Share_of_global_top10_population_pct"] = (
        result["_Top10_population"]
        / result["_Top10_population"].sum()
        * 100
    )

    result["Share_of_global_bottom25_population_pct"] = (
        result["_Bottom25_population"]
        / result["_Bottom25_population"].sum()
        * 100
    )

    result["Share_of_global_top25_population_pct"] = (
        result["_Top25_population"]
        / result["_Top25_population"].sum()
        * 100
    )

    result = result.drop(
        columns=[
            "_Bottom10_population",
            "_Top10_population",
            "_Bottom25_population",
            "_Top25_population",
        ]
    )

    result = result.sort_values(
        "Population_weighted_mean",
        ascending=False,
    )

    result.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    return result


# ============================================================
# 9. Statistics for six continents
# ============================================================

def summarize_continents(
    continents,
    thresholds,
    edges,
):
    print(
        "\n4/5 统计六大洲人口可达性……"
    )

    result = summarize_geometries(
        gdf=continents,
        name_field="Continent",
        thresholds=thresholds,
        hist_edges=edges,
        output_csv=(
            OUT_DIR
            / "continent_population_accessibility_summary.csv"
        ),
    )

    compact_columns = [
        "Continent",
        "Population_with_valid_accessibility",
        "Population_weighted_mean",
        "Population_weighted_median",
        "Population_weighted_P10",
        "Population_weighted_P90",
        "Population_in_global_bottom10_pct",
        "Population_in_global_top10_pct",
        "Share_of_global_bottom10_population_pct",
        "Share_of_global_top10_population_pct",
    ]

    result[
        compact_columns
    ].to_csv(
        OUT_DIR
        / "continent_population_accessibility_compact.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    return result


# ============================================================
# 10. Country-level statistics
# ============================================================

def summarize_countries(
    world,
    raster_crs,
    thresholds,
    edges,
):
    print(
        "\n5/5 统计每个国家人口可达性……"
    )

    countries = world.to_crs(
        raster_crs
    ).copy()

    result = summarize_geometries(
        gdf=countries,
        name_field="gaul0_name",
        thresholds=thresholds,
        hist_edges=edges,
        output_csv=(
            OUT_DIR
            / "country_population_accessibility_summary.csv"
        ),
    )

    # Compact country summary.
    compact_columns = [
        "gaul0_name",
        "Population_with_valid_accessibility",
        "Population_weighted_mean",
        "Population_weighted_median",
        "Population_weighted_P10",
        "Population_weighted_P90",
        "Population_in_global_bottom10_pct",
        "Population_in_global_top10_pct",
    ]

    result[
        compact_columns
    ].to_csv(
        OUT_DIR
        / "country_population_accessibility_compact.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    return result


# ============================================================
# 11. Main workflow
# ============================================================

def main():
    required = [
        COMPOSITE_TIF,
        PATH_POP,
        BOUNDARY_GPKG,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    # Check the composite accessibility and population rasters only.
    check_alignment([
        COMPOSITE_TIF,
        PATH_POP,
    ])

    # Start from the existing Composite TIF.
    thresholds, edges = (
        global_population_thresholds()
    )

    with rasterio.open(
        COMPOSITE_TIF
    ) as src:
        raster_crs = src.crs

    world, available = load_world()

    continents = build_continents(
        world,
        available,
        raster_crs,
    )

    continent_result = (
        summarize_continents(
            continents,
            thresholds,
            edges,
        )
    )

    country_result = (
        summarize_countries(
            world,
            raster_crs,
            thresholds,
            edges,
        )
    )

    print(
        "\n全部完成。输出目录："
    )
    print(OUT_DIR)

    print(
        "\n六大洲结果预览："
    )
    print(
        continent_result[
            [
                "Continent",
                "Population_weighted_mean",
                "Population_weighted_median",
                "Population_in_global_bottom10_pct",
                "Population_in_global_top10_pct",
            ]
        ].to_string(index=False)
    )

    print(
        "\n国家结果前10名（按人口加权平均可达性）："
    )
    print(
        country_result[
            [
                "gaul0_name",
                "Population_weighted_mean",
                "Population_weighted_median",
                "Population_in_global_bottom10_pct",
                "Population_in_global_top10_pct",
            ]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
