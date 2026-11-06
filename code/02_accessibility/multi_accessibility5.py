import os
import re
import time
import csv
import glob
import argparse
import builtins
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

def print(*args, **kwargs):
    """Flush terminal output to display progress immediately."""
    kwargs.setdefault("flush", True)
    return builtins.print(*args, **kwargs)

# Preload optional vector-reading engines.
try:
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import Point
    from sklearn.neighbors import BallTree
    try:
        import pyogrio
        gpd.options.io_engine = "pyogrio"
        VECTOR_ENGINE = "pyogrio"
    except ImportError:
        VECTOR_ENGINE = "fiona"
    IMPORT_ERROR = None
except ModuleNotFoundError as e:
    gpd = None
    rasterio = None
    from_origin = None
    Point = None
    BallTree = None
    VECTOR_ENGINE = None
    IMPORT_ERROR = str(e)

# Select the continent batch with --continent.
CONTINENTS = (
    "Africa", "Asia", "Central America", "Europe",
    "North America", "Oceania", "South America",
)
CONTINENT = None
FACILITY_VARIANT = "no_grass"
POPULATION_YEAR = 2022


def configure_paths(continent, input_root="inputs", output_root="outputs"):
    """Set input directories and output files for one continent batch."""
    global CONTINENT, BASE_CLASSIFICATION_DIR, BASE_BOUNDARY_DIR, BASE_POP_DIR
    global OUTPUT_ROOT, COUNTRY_GINI_FILE, GLOBAL_NATIONAL_CSV
    if continent not in CONTINENTS:
        raise ValueError(f"Unknown continent: {continent}")
    CONTINENT = continent
    BASE_CLASSIFICATION_DIR = os.path.join(
        input_root, "classified_facilities", FACILITY_VARIANT, continent
    )
    BASE_BOUNDARY_DIR = os.path.join(input_root, "city_boundaries", continent)
    # Central American population files are stored with North America.
    population_continent = "North America" if continent == "Central America" else continent
    population_folder = population_continent.replace(" ", "_")
    BASE_POP_DIR = os.path.join(
        input_root, "population", f"worldpop_{population_folder}_{POPULATION_YEAR}"
    )
    OUTPUT_ROOT = os.path.join(output_root, "accessibility", FACILITY_VARIANT, continent)
    summary_dir = os.path.join(output_root, "accessibility", FACILITY_VARIANT, "summary")
    COUNTRY_GINI_FILE = os.path.join(
        summary_dir, f"country_gini_{continent}_summary_new(no grass).txt"
    )
    # Append continent batches to a shared country-level table.
    GLOBAL_NATIONAL_CSV = os.path.join(
        summary_dir, "global_national_accessibility_new(no grass).csv"
    )


POP_NAME_OVERRIDES = {
    "Turkey":"Turkey_TUR",
    "Algeria": "Algeria_DZA",
    "Angola": "Angola_AGO",
    "Benin": "Benin_BEN",
    "Botswana": "Botswana_BWA",
    "Burkina_Faso": "Burkina Faso_BFA",
    "Burundi": "Burundi_BDI",
    "Cape_Verde": "Cabo Verde_CPV",
    "Cameroon": "Cameroon_CMR",
    "Central_African_Republic": "Central African Republic_CAF",
    "Chad": "Chad_TCD",
    "Comores": "Comoros_COM",
    "Congo_Brazzaville": "Congo_COG",
    "Ivory_Coast": "Côte d'Ivoire_CIV",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo_COD",
    "Djibouti": "Djibouti_DJI",
    "Egypt": "Egypt_EGY",
    "Equatorial_Guinea": "Equatorial Guinea_GNQ",
    "Eritrea": "Eritrea_ERI",
    "Eswatini": "Eswatini_SWZ",
    "Ethiopia": "Ethiopia_ETH",
    "Gabon": "Gabon_GAB",
    "Gambia": "Gambia_GMB",
    "Ghana": "Ghana_GHA",
    "Guinea": "Guinea_GIN",
    "Guinea_Bissau": "Guinea-Bissau_GNB",
    "Kenya": "Kenya_KEN",
    "Lesotho": "Lesotho_LSO",
    "Liberia": "Liberia_LBR",
    "Libya": "Libya_LBY",
    "Madagascar": "Madagascar_MDG",
    "Malawi": "Malawi_MWI",
    "Mali": "Mali_MLI",
    "Mauritania": "Mauritania_MRT",
    "Mauritius": "Mauritius_MUS",
    "Mayotte": "Mayotte_MYT",
    "Morocco": "Morocco_MAR",
    "Mozambique": "Mozambique_MOZ",
    "Namibia": "Namibia_NAM",
    "Niger": "Niger_NER",
    "Nigeria": "Nigeria_NGA",
    "Reunion": "Réunion_REU",
    "Rwanda": "Rwanda_RWA",
    "Sao_Tome_and_Principe": "Sao Tome and Principe_STP",
    "Senegal": "Senegal_SEN",
    "Seychelles": "Seychelles_SYC",
    "Sierra_Leone": "Sierra Leone_SLE",
    "Somalia": "Somalia_SOM",
    "South_Africa": "South Africa_ZAF",
    "South_Sudan": "South Sudan_SSD",
    "Sudan": "Sudan_SDN",
    "Tanzania": "Tanzania_TZA",
    "Togo": "Togo_TGO",
    "Tunisia": "Tunisia_TUN",
    "Uganda": "Uganda_UGA",
    "Western_Sahara": "Western Sahara_ESH",
    "Zambia": "Zambia_ZMB",
    "Zimbabwe": "Zimbabwe_ZWE"
}

TARGET_FACILITIES = [
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
    "Low_Intensity_Sports",
]
RESOLUTION = 1000
THRESHOLD_DIST = 5000
AREA_EPSG = 6933
GAUSSIAN_BETA = 0.5
NODATA = -9999

EPSG_6933_STR = f"EPSG:{AREA_EPSG}"
EPSG_4326_STR = "EPSG:4326"
EARTH_RADIUS_M = 6371000.0

def ensure_runtime_dependencies():
    if IMPORT_ERROR is not None:
        raise RuntimeError(f"缺少依赖: {IMPORT_ERROR}")

def fix_single_geometry(geom):
    if geom is None or geom.is_empty:
        return None
    try:
        if not geom.is_valid:
            geom = geom.buffer(0)
        return geom if geom.is_valid else None
    except Exception:
        return None

def clean_geodataframe(gdf):
    if gdf is None or gdf.empty:
        return gdf
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.apply(fix_single_geometry)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf[gdf.geometry.is_valid].copy()
    return gdf

def calculate_gini(values, population):
    v = np.nan_to_num(values).flatten()
    p = np.nan_to_num(population).flatten()
    mask = (p > 0) & (v >= 0)
    if not np.any(mask):
        return 0.0
    v, p = v[mask], p[mask]
    idx = np.argsort(v)
    v, p = v[idx], p[idx]
    weighted_access = v * p
    total_weighted_access = np.sum(weighted_access)
    if total_weighted_access <= 0:
        return 0.0
    cum_pop = np.cumsum(p) / np.sum(p)
    cum_acc = np.cumsum(weighted_access) / total_weighted_access
    return 1 - 2 * np.trapezoid(cum_acc, cum_pop)

def normalize_name(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def list_countries():
    if not os.path.isdir(BASE_CLASSIFICATION_DIR):
        return []
    return sorted([d for d in os.listdir(BASE_CLASSIFICATION_DIR) if os.path.isdir(os.path.join(BASE_CLASSIFICATION_DIR, d))])

def list_runnable_countries(countries):
    runnable = []
    skipped = []
    for country_name in countries:
        facility_dir, boundary_dir, _, pop_tif = get_country_paths(country_name)
        national_fac_files_exist = all(
            os.path.exists(os.path.join(facility_dir, f"{facility_name}.geojson"))
            for facility_name in TARGET_FACILITIES
        )
        ok = (
            national_fac_files_exist
            and os.path.exists(boundary_dir)
            and pop_tif is not None
            and os.path.exists(pop_tif)
        )
        if ok:
            runnable.append(country_name)
        else:
            skipped.append(country_name)
    return runnable, skipped

def find_population_tif(country_name):
    if not os.path.isdir(BASE_POP_DIR):
        return None
    token = POP_NAME_OVERRIDES.get(country_name)
    candidates = [country_name] if token is None else [token, country_name]

    for candidate in candidates:
        target = normalize_name(candidate)
        for d in os.listdir(BASE_POP_DIR):
            pop_dir = os.path.join(BASE_POP_DIR, d)
            if not os.path.isdir(pop_dir):
                continue
            folder_key = normalize_name(d)
            if target in folder_key or folder_key in target:
                tifs = sorted(glob.glob(os.path.join(pop_dir, "*.tif")))
                if tifs:
                    return tifs[0]
    return None

def get_country_paths(country_name):
    return (
        os.path.join(BASE_CLASSIFICATION_DIR, country_name),
        os.path.join(BASE_BOUNDARY_DIR, country_name),
        os.path.join(OUTPUT_ROOT, country_name),
        find_population_tif(country_name),
    )

def load_population_raster(pop_tif_path, boundary_gdf):
    with rasterio.open(pop_tif_path) as src:
        if boundary_gdf.crs != src.crs:
            boundary_gdf = boundary_gdf.to_crs(src.crs)
        pop_array = src.read(1)
        transform = src.transform
        rows, cols = pop_array.shape

        xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
        xs, ys = xs.flatten(), ys.flatten()

        lons, lats = rasterio.transform.xy(transform, ys, xs, offset="center")
        lons, lats = np.array(lons), np.array(lats)
        pop_vals = pop_array.flatten()

        points_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(lons, lats, crs=src.crs)
        )
        boundary_gdf = boundary_gdf.copy()
        boundary_gdf["geometry"] = boundary_gdf.geometry.buffer(0.001)
        points_in_boundary = gpd.sjoin(points_gdf, boundary_gdf[["geometry"]], how="inner", predicate="within")
        indices = points_in_boundary.index
        pop_vals_filtered = pop_vals[indices]
        lons_filtered = lons[indices]
        lats_filtered = lats[indices]
        valid = pop_vals_filtered > 0

        return lons_filtered[valid], lats_filtered[valid], pop_vals_filtered[valid]

def load_facilities(facility_geojson_path, area_epsg):
    gdf = gpd.read_file(facility_geojson_path, engine=VECTOR_ENGINE)
    if gdf.crs is None:
        gdf.set_crs(EPSG_4326_STR, inplace=True)
    gdf = clean_geodataframe(gdf)
    if gdf.empty:
        return None
    
    true_areas = gdf.to_crs(EPSG_6933_STR).geometry.area.values
    centroids = gdf.to_crs(EPSG_4326_STR).geometry.centroid
    
    return centroids.x.values, centroids.y.values, true_areas

def calculate_2sfca_point_based(pop_lons, pop_lats, pop_vals, fac_lons, fac_lats, fac_areas, threshold, beta=0.5):
    pop_coords = np.radians(np.column_stack([pop_lats, pop_lons]))
    fac_coords = np.radians(np.column_stack([fac_lats, fac_lons]))
    
    pop_tree = BallTree(pop_coords, metric="haversine")
    fac_tree = BallTree(fac_coords, metric="haversine")
    threshold_rad = threshold / EARTH_RADIUS_M

    supply_demand_ratio = np.zeros(len(fac_lons))
    for j in range(len(fac_lons)):
        idx = pop_tree.query_radius([fac_coords[j]], r=threshold_rad)[0]
        if len(idx) == 0:
            continue
        dist_rad, _ = pop_tree.query([fac_coords[j]], k=len(idx), return_distance=True)
        dist_rad = dist_rad[0]
        dist_m = dist_rad * EARTH_RADIUS_M
        
        weights = np.zeros_like(dist_m)
        mask = dist_m <= threshold
        weights[mask] = np.exp(-beta * (dist_m[mask] / threshold) ** 2)
        
        total_weighted_pop = np.sum(pop_vals[idx] * weights)
        if total_weighted_pop > 0:
            supply_demand_ratio[j] = fac_areas[j] / total_weighted_pop

    accessibility = np.zeros(len(pop_lons))
    for i in range(len(pop_lons)):
        idx = fac_tree.query_radius([pop_coords[i]], r=threshold_rad)[0]
        if len(idx) == 0:
            continue
        dist_rad, _ = fac_tree.query([pop_coords[i]], k=len(idx), return_distance=True)
        dist_rad = dist_rad[0]
        dist_m = dist_rad * EARTH_RADIUS_M
        
        weights = np.zeros_like(dist_m)
        mask = dist_m <= threshold
        weights[mask] = np.exp(-beta * (dist_m[mask] / threshold) ** 2)
        
        accessibility[i] = np.sum(supply_demand_ratio[idx] * weights)

    return accessibility

# Coordinate system: EPSG:4326
# Use a common CRS rather than country-specific UTM projections.
def rasterize_accessibility(pop_lons, pop_lats, access_vals, boundary_gdf,  output_path):
    # Global CRS: EPSG:4326 (WGS84).
    output_crs = EPSG_4326_STR
    
    boundary_proj = boundary_gdf.to_crs(output_crs)
    minx, miny, maxx, maxy = boundary_proj.total_bounds

    resolution = 0.009  # Approximately 1 km at the equator.
    width = int(np.ceil((maxx - minx) / resolution))
    height = int(np.ceil((maxy - miny) / resolution))
    transform = from_origin(minx, maxy, resolution, resolution)
    access_sum = np.zeros((height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.int32)

    points_gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(pop_lons, pop_lats, crs=EPSG_4326_STR)
    ).to_crs(output_crs)

    xs = points_gdf.geometry.x.values
    ys = points_gdf.geometry.y.values
    cols = ((xs - minx) / resolution).astype(np.int32)
    rows = ((maxy - ys) / resolution).astype(np.int32)

    mask = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    valid_rows = rows[mask]
    valid_cols = cols[mask]
    valid_vals = access_vals[mask]

    np.add.at(access_sum, (valid_rows, valid_cols), valid_vals)
    np.add.at(count, (valid_rows, valid_cols), 1)

    access_raster = np.full((height, width), np.nan, dtype=np.float32)
    valid_mask = count > 0
    access_raster[valid_mask] = access_sum[valid_mask] / count[valid_mask]

    meta = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": output_crs, "transform": transform,
        "nodata": NODATA, "compress": "lzw"
    }
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(np.nan_to_num(access_raster, nan=NODATA), 1)
    print(f"      [栅格] 已保存至 {os.path.basename(output_path)}")

# Country-level weighted means
def process_country(country_name):
    ensure_runtime_dependencies()
    country_total_start = time.time()
    facility_dir, boundary_dir, output_dir, pop_tif = get_country_paths(country_name)
    print("\n" + "#" * 70)
    print(f"开始国家级处理: {country_name} | 模式：全国预计算+城市切割+国家汇总")
    print("#" * 70)

    if pop_tif is None or not os.path.exists(pop_tif):
        print(f"错误：未匹配到人口栅格（{country_name}），已跳过")
        country_total_elapsed = time.time() - country_total_start
        print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
        return False
    if not os.path.exists(boundary_dir):
        print(f"错误：边界目录缺失，已跳过 {country_name}")
        country_total_elapsed = time.time() - country_total_start
        print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
        return False

    print("\n【1/4】读取并合并全国城市边界...")
    boundary_files = sorted(glob.glob(os.path.join(boundary_dir, "**", "*_boundaries.gpkg"), recursive=True))
    if not boundary_files:
        for ext in ["*.shp", "*.geojson", "*.gpkg"]:
            boundary_files.extend(glob.glob(os.path.join(boundary_dir, "**", ext), recursive=True))
        boundary_files = sorted(boundary_files)
    if not boundary_files:
        print(f"错误：未找到边界文件，已跳过 {country_name}")
        country_total_elapsed = time.time() - country_total_start
        print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
        return False

    city_boundaries_list = []
    for bf in boundary_files:
        city_name = os.path.basename(os.path.dirname(bf))
        try:
            city_gdf = clean_geodataframe(gpd.read_file(bf, engine=VECTOR_ENGINE))
            if city_gdf.empty:
                print(f"  警告：城市 {city_name} 边界几何无效，跳过")
                continue
            if len(city_gdf) > 1:
                city_gdf = city_gdf.dissolve()
            city_gdf["city_name"] = city_name
            city_boundaries_list.append(city_gdf)
        except Exception as e:
            print(f"  警告：读取城市 {city_name} 边界失败: {e}，跳过")
            continue

    if not city_boundaries_list:
        print(f"错误：未找到任何有效城市边界，已跳过 {country_name}")
        country_total_elapsed = time.time() - country_total_start
        print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
        return False

    national_boundary_gdf = gpd.GeoDataFrame(pd.concat(city_boundaries_list, ignore_index=True), crs=city_boundaries_list[0].crs)
    national_total_boundary = national_boundary_gdf.dissolve()
    total_cities = len(national_boundary_gdf)
    print(f"成功合并全国边界，共 {total_cities} 个有效城市")

    print("\n【2/4】预加载全国设施与人口数据...")
    os.makedirs(output_dir, exist_ok=True)

    national_facility_cache = {}
    for facility_name in TARGET_FACILITIES:
        fac_file_path = os.path.join(facility_dir, f"{facility_name}.geojson")
        print(f"  加载全国设施：{facility_name}")
        fac_data = load_facilities(fac_file_path, AREA_EPSG)
        if fac_data is None:
            print(f"  错误：{facility_name} 全国设施文件无有效数据，终止国家处理")
            country_total_elapsed = time.time() - country_total_start
            print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
            return False
        national_facility_cache[facility_name] = fac_data

    print(f"  加载全国人口栅格：{pop_tif}")
    national_pop_lons, national_pop_lats, national_pop_vals = load_population_raster(pop_tif, national_total_boundary)
    if len(national_pop_vals) == 0:
        print(f"错误：全国边界内无有效人口数据，已跳过 {country_name}")
        country_total_elapsed = time.time() - country_total_start
        print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（失败）")
        return False
    print(f"成功加载全国人口数据，共 {len(national_pop_vals)} 个有效人口栅格点")

    print("\n【3/4】计算全国范围可达性（仅执行1次2SFCA）")
    national_access_cache = {}
    for facility_name in TARGET_FACILITIES:
        print(f"  计算全国可达性：{facility_name}")
        fac_lons, fac_lats, fac_areas = national_facility_cache[facility_name]
        access_vals = calculate_2sfca_point_based(
            national_pop_lons, national_pop_lats, national_pop_vals,
            fac_lons, fac_lats, fac_areas,
            THRESHOLD_DIST, GAUSSIAN_BETA
        )
        national_access_cache[facility_name] = access_vals
    print("全国可达性计算完成，开始按城市切割统计")

    print("\n【4/4】按城市切割统计，同步输出结果...")
    summary_rows = []
    national_data = {fac: {"access": [], "pop": []} for fac in TARGET_FACILITIES}
    city_process_start = time.time()

    national_pop_gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(national_pop_lons, national_pop_lats, crs=EPSG_4326_STR),
        data={"pop_val": national_pop_vals, **{f"access_{fac}": national_access_cache[fac] for fac in TARGET_FACILITIES}}
    )
    national_pop_sindex = national_pop_gdf.sindex

    for city_idx, (_, city_row) in enumerate(national_boundary_gdf.iterrows(), start=1):
        city_name = city_row["city_name"]
        city_geometry = city_row["geometry"]
        print("\n" + "=" * 60)
        print(f"开始处理城市: {city_name}  [{city_idx}/{total_cities}]")
        print("=" * 60)

        possible_matches_index = list(national_pop_sindex.intersection(city_geometry.bounds))
        possible_matches = national_pop_gdf.iloc[possible_matches_index]
        city_pop_gdf = possible_matches[possible_matches.within(city_geometry)]

        if city_pop_gdf.empty:
            print("  警告：城市内无有效人口数据，跳过")
            continue

        city_pop_lons = city_pop_gdf.geometry.x.values
        city_pop_lats = city_pop_gdf.geometry.y.values
        city_pop_vals = city_pop_gdf["pop_val"].values
        city_total_pop = np.sum(city_pop_vals)

        for fac_idx, facility_name in enumerate(TARGET_FACILITIES, start=1):
            print(f"  [{fac_idx}/{len(TARGET_FACILITIES)}] 处理设施类别: {facility_name}")
            city_access_vals = city_pop_gdf[f"access_{facility_name}"].values

            weighted_avg = np.sum(city_access_vals * city_pop_vals) / city_total_pop if city_total_pop > 0 else 0
            gini = calculate_gini(city_access_vals, city_pop_vals)
            fac_lons, fac_lats, fac_areas = national_facility_cache[facility_name]
            city_fac_mask = city_geometry.contains(gpd.points_from_xy(fac_lons, fac_lats, crs=EPSG_4326_STR))
            city_fac_count = np.sum(city_fac_mask)
            city_fac_total_area = np.sum(fac_areas[city_fac_mask])

            print(f"    加权平均可达性: {weighted_avg:.4f} m2/人")
            print(f"    基尼系数: {gini:.4f}")

            city_output_dir = os.path.join(output_dir, city_name)
            os.makedirs(city_output_dir, exist_ok=True)
            out_tif = os.path.join(city_output_dir, f"{facility_name}_accessibility.tif")
            rasterize_accessibility(city_pop_lons, city_pop_lats, city_access_vals, 
                                    gpd.GeoDataFrame(geometry=[city_geometry], crs=national_boundary_gdf.crs),
                                     out_tif)

            summary_rows.append({
                "城市": city_name,
                "设施类别": facility_name,
                "加权平均可达性(m2/人)": round(weighted_avg, 4),
                "基尼系数": round(gini, 4),
                "总人口": int(city_total_pop),
                "设施总数": int(city_fac_count),
                "设施总面积(m2)": int(city_fac_total_area),
            })
            national_data[facility_name]["access"].extend(city_access_vals)
            national_data[facility_name]["pop"].extend(city_pop_vals)

        print(f"  {city_name} 处理完成！进度: {city_idx}/{total_cities}")

    city_process_elapsed = time.time() - city_process_start
    print(f"\n{country_name} 城市切割与输出阶段耗时: {city_process_elapsed:.2f}秒")

    if summary_rows:
        summary_path = os.path.join(output_dir, "summary.csv")
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            fields = ["城市", "设施类别", "加权平均可达性(m2/人)", "基尼系数", "总人口", "设施总数", "设施总面积(m2)"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\n汇总CSV已保存至: {summary_path}")

    if any(len(national_data[fac]["access"]) > 0 for fac in TARGET_FACILITIES):
        os.makedirs(os.path.dirname(COUNTRY_GINI_FILE), exist_ok=True)
        if not os.path.exists(COUNTRY_GINI_FILE):
            with open(COUNTRY_GINI_FILE, "w", encoding="utf-8") as f:
                f.write("国家,设施类别,全国基尼系数\n")
        with open(COUNTRY_GINI_FILE, "a", encoding="utf-8") as f:
            for facility_name in TARGET_FACILITIES:
                if not national_data[facility_name]["access"]:
                    continue
                access_all = np.array(national_data[facility_name]["access"])
                pop_all = np.array(national_data[facility_name]["pop"])
                f.write(f"{country_name},{facility_name},{calculate_gini(access_all, pop_all):.6f}\n")

    # Calculate and save country-level weighted means
    print(f"\n【5/4】计算 {country_name} 国家级人口加权平均可达性...")
    national_rows = []
    total_national_pop = int(np.sum(national_pop_vals))
    
    for fac in TARGET_FACILITIES:
        access_vals = national_access_cache[fac]
        # Population-weighted mean.
        weighted_access = np.sum(access_vals * national_pop_vals) / np.sum(national_pop_vals) if np.sum(national_pop_vals) > 0 else 0
        national_rows.append({
            "continent": CONTINENT,
            "country": country_name,
            "facility_type": fac,
            "national_weighted_access": round(weighted_access, 6),
            "total_population": total_national_pop
        })
        print(f"  {fac:25s} | 国家加权平均: {weighted_access:.6f}")

    # Append to the global table, preserving existing records.
    df = pd.DataFrame(national_rows)
    file_exists = os.path.exists(GLOBAL_NATIONAL_CSV)
    import fcntl
    with open(GLOBAL_NATIONAL_CSV, 'a' if file_exists else 'w', encoding='utf-8-sig', newline='') as f:
        # Acquire the lock.
        fcntl.flock(f, fcntl.LOCK_EX)
        # Write records.
        df.to_csv(f, header=not file_exists, index=False)
        # Release the lock.
        fcntl.flock(f, fcntl.LOCK_UN)
    print(f"✅ 国家数据已写入全球总表：{GLOBAL_NATIONAL_CSV}")

    country_total_elapsed = time.time() - country_total_start
    print(f"\n{country_name} 总处理耗时: {country_total_elapsed:.2f}秒（成功）")
    return True

def parse_args():
    parser = argparse.ArgumentParser(description="Run sports-facility accessibility by continent.")
    parser.add_argument("--continent", required=True, choices=CONTINENTS,
                        help="Continent batch; quote names containing spaces.")
    parser.add_argument("--input-root", default="inputs",
                        help="Root for classified facilities, city boundaries and population.")
    parser.add_argument("--output-root", default="outputs",
                        help="Root for accessibility rasters and summary files.")
    parser.add_argument("--country", type=str, help="Country directory name within the selected continent.")
    parser.add_argument("--all", action="store_true", help="Process all countries in the selected continent.")
    parser.add_argument("--list", action="store_true", help="List country directories in the selected continent.")
    return parser.parse_args()

def main():
    args = parse_args()
    configure_paths(args.continent, args.input_root, args.output_root)
    countries = list_countries()
    print(f"Continent batch: {CONTINENT}")
    print(f"Accessibility output: {OUTPUT_ROOT}")
    print("=" * 70)
    print("脚本启动：全国预计算+城市切割+内置国家级汇总版")
    print("✅ 坐标系统一为EPSG:4326 | ✅ 内置国家加权平均 | ✅ 全球CSV自动追加")
    print("=" * 70)

    if args.list:
        print("运行模式：--list（仅列出国家）")
        print("可用国家目录：")
        for c in countries:
            print(c)
        return

    if args.all or args.country:
        os.makedirs(os.path.dirname(GLOBAL_NATIONAL_CSV), exist_ok=True)

    if args.all:
        print("运行模式：--all（逐个国家批处理）")
        countries, skipped = list_runnable_countries(countries)
        if skipped:
            print(f"预检查跳过 {len(skipped)} 个国家（输入不完整）: {', '.join(skipped)}")
        total = len(countries)
        if total == 0:
            print("未找到可运行国家：请检查全国设施文件、边界和人口数据目录是否齐全")
            return
        ok, failed = [], []
        for idx, c in enumerate(countries, start=1):
            print("\n" + "*" * 70)
            print(f"国家总进度: {idx}/{total} -> {c}")
            print("*" * 70)
            if process_country(c):
                ok.append(c)
            else:
                failed.append(c)
        print(f"\n全部国家运行完成：成功 {len(ok)}，失败 {len(failed)}")
        if failed:
            print("失败国家：")
            for c in failed:
                print(c)
        return

    if args.country:
        print(f"运行模式：--country（单国家） -> {args.country}")
        process_country(args.country)
        return

    print("请指定参数：--country <国家目录名> 或 --all 或 --list")

if __name__ == "__main__":
    main()