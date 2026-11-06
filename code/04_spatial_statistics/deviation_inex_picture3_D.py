import os
import glob
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
import warnings

warnings.filterwarnings("ignore")

# 1. Global paths and configuration
BASE_DIR = "/home/storageSDA1/fyz_zrh/experience_new"

# Country-level intermediate SDI rasters.
DEV_TEMP_ROOT = os.path.join(BASE_DIR, "result/UrbanRural_Deviation_Index_Global/temp_countries")
# OTSU classification directory.
OTSU_ROOT = os.path.join(BASE_DIR, "result/Output_UrbanRural_Accessibility")
# Population data root directory.
BASE_POP_DIR = os.path.join(BASE_DIR, "data/pop_data")
# Country boundaries.
BOUNDARIES_GPKG = os.path.join(BASE_DIR, "data/global_country_boundaries1.gpkg")

# Final CSV output path.
OUTPUT_CSV = os.path.join(BASE_DIR, "result/UrbanRural_Deviation_Index_Global/FigD_National_Weighted_Deviation.csv")

INTENSITIES = [
    "High_Intensity_Sports",
    "Medium_Intensity_Sports",
    "Low_Intensity_Sports"
]

ZONE_NAMES = {1: "Rural", 2: "Peri-urban", 3: "Urban"}
NODATA = -9999.0

# Population filename aliases.
POP_NAME_OVERRIDES = {
    "Algeria": "Algeria_DZA", "Angola": "Angola_AGO", "Burkina_Faso": "Burkina Faso_BFA",
    "Cape_Verde": "Cabo Verde_CPV", "Ivory_Coast": "Côte d'Ivoire_CIV",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo_COD",
    "Bosnia_Herzegovina": "Bosnia and Herzegovina_BIH", 
    "Czech_Republic": "Czechia_CZE", "Germany_Latest": "Germany_DEU",
    "Comores": "Comoros_COM",
    "East_Timor": "Timor-Leste_TLS",
    "Congo_Brazzaville": "Republic of the Congo_COG",
    "Ireland_And_Northern_Ireland": "Ireland_IRL",
    "Laos": "Lao People's Democratic Republic_LAO",
    "North_Korea": "Democratic People's Republic of Korea_PRK",
    "South_Korea": "Republic of Korea_KOR",
}

# Boundary-name aliases for the GPKG.
BOUNDARY_NAME_OVERRIDES = {
    # Map directory names to names in the GPKG attributes.
    "Bosnia_Herzegovina": "Bosnia and Herzegovina",
    "Cape_Verde": "Cabo Verde",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo", 
    "Czech_Republic": "Czechia",
    "Germany_Latest": "Germany",
    "Macedonia": "North Macedonia", 
    "Russia": "Russian Federation",
    "Bolivia": "Bolivia (Plurinational State of)", # Some sources use "Bolivia".
    "Comores": "Comoros",
    "Congo_Brazzaville": "Congo", # Distinguish from the Democratic Republic of the Congo.
    "East_Timor": "Timor-Leste", # Conventional country name.
    "Guinea_Bissau": "Guinea-Bissau", # Use a hyphen, not an underscore.
    "Iran": "Iran (Islamic Republic Of)", # Some sources use "Iran".
    "Isle_Of_Man": "Isle of Man",
    "Ivory_Coast": "Côte D'Ivoire",
    "Laos": "Lao People's Democratic Republic", # Some sources use "Lao PDR".
    "Micronesia": "Micronesia (Federated States of)",
    "Moldova": "Republic of Moldova",
    "Netherlands": "Netherlands (Kingdom of the)", # Some sources use "Netherlands (the)".
    "North_Korea": "Democratic People's Republic of Korea", # Full name of North Korea.
    "South_Korea": "Republic Of Korea", # Full name of South Korea.
    "Syria": "Syrian Arab Republic",
    "Tanzania": "United Republic of Tanzania",
    "United_Kingdom": "United Kingdom of Great Britain and Northern Ireland", # Some sources use "United Kingdom".
    "Us": "United States of America", # Some sources use "United States".
    "Venezuela": "Venezuela (Bolivarian Republic Of)",
    "Vietnam": "Viet Nam", # UN-style names generally contain spaces.

    # Special name-matching cases.
    "Ireland_And_Northern_Ireland": "Ireland", 

}
# 2. Utilities and input checks
def normalize_name(text):
    import re
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def find_population_tif(country_name):
    """Search recursively for population TIF files."""
    token = POP_NAME_OVERRIDES.get(country_name, country_name)
    targets = [normalize_name(token), normalize_name(country_name)]
    
    for root, dirs, files in os.walk(BASE_POP_DIR):
        folder_key = normalize_name(os.path.basename(root))
        if any(t in folder_key or folder_key in t for t in targets):
            tifs = [f for f in files if f.endswith(".tif")]
            if tifs:
                return os.path.join(root, tifs[0])
    return None

def get_country_geom(gdf, country_name):
    """Retrieve country boundary geometry with compatible name matching."""
    # 1. Resolve an alias; otherwise retain the original name
    search_name = BOUNDARY_NAME_OVERRIDES.get(country_name, country_name)
    
    try:
        # 2. Match gaul0_name exactly, retaining spaces
        geom = gdf[gdf['gaul0_name'] == search_name]
        if not geom.empty: return geom
        
        # 3. Retry gaul0_name with underscores replaced
        geom = gdf[gdf['gaul0_name'].str.replace(' ', '_') == search_name] 
        if not geom.empty: return geom
        
        # 4. Apply the same matching rules to NAME if available
        if 'NAME' in gdf.columns:
            geom = gdf[gdf['NAME'] == search_name]
            if not geom.empty: return geom
            
            geom = gdf[gdf['NAME'].str.replace(' ', '_') == search_name]
            if not geom.empty: return geom
            
    except Exception:
        pass
        
    return gpd.GeoDataFrame() # Return empty if no name matches.

def check_data_completeness(continent, country_name, gdf):
    """Check required country inputs and return missing items."""
    missing_items = []
    
    # 1. Check population data
    if not find_population_tif(country_name):
        missing_items.append("人口栅格(Pop TIF)")
        
    # 2. Check boundary data
    country_geom = get_country_geom(gdf, country_name)
    if country_geom.empty:
        missing_items.append("边界要素(Boundary)")

    # 3. Check all three intensity layers
    country_otsu_dir = os.path.join(OTSU_ROOT, continent, country_name)
    for intensity in INTENSITIES:
        short_name = intensity.split('_')[0] # Extract High/Medium/Low for concise error messages.
        
        # Check the SDI TIF.
        dev_tif = os.path.join(DEV_TEMP_ROOT, f"{intensity}_accessibility.tif", f"{country_name}_deviation.tif")
        if not os.path.exists(dev_tif):
            missing_items.append(f"偏离图({short_name})")
            
        # Check for at least one city-level OTSU classification of this intensity.
        otsu_paths = glob.glob(os.path.join(country_otsu_dir, "*", f"UrbanRural_OTSU_{intensity}_accessibility.tif"))
        if not otsu_paths:
            missing_items.append(f"OTSU分类({short_name})")
            
    return missing_items, country_geom

# 3. Core calculations
def load_population_points(pop_tif_path, country_geom):
    with rasterio.open(pop_tif_path) as src:
        geom_proj = country_geom.to_crs(src.crs)
        from rasterio.mask import mask
        try:
            out_image, out_transform = mask(src, [geom_proj.geometry.item()], crop=True)
            pop_array = out_image[0]
        except Exception:
            pop_array = src.read(1)
            out_transform = src.transform

        rows, cols = np.where(pop_array > 0)
        pop_vals = pop_array[rows, cols]
        xs, ys = rasterio.transform.xy(out_transform, rows, cols, offset="center")
        
        points_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(xs, ys, crs=src.crs)
        ).to_crs("EPSG:4326")
        
        return points_gdf.geometry.x.values, points_gdf.geometry.y.values, pop_vals

def process_country_statistics(continent, country_name, intensity, country_geom):
    dev_tif = os.path.join(DEV_TEMP_ROOT, f"{intensity}_accessibility.tif", f"{country_name}_deviation.tif")
    pop_tif = find_population_tif(country_name)
    country_otsu_dir = os.path.join(OTSU_ROOT, continent, country_name)
    otsu_paths = glob.glob(os.path.join(country_otsu_dir, "*", f"UrbanRural_OTSU_{intensity}_accessibility.tif"))
    
    pop_lons, pop_lats, pop_vals = load_population_points(pop_tif, country_geom)
    if len(pop_vals) == 0: return None

    # Sample SDI values.
    with rasterio.open(dev_tif) as src_dev:
        rows_d, cols_d = rasterio.transform.rowcol(src_dev.transform, pop_lons, pop_lats)
        rows_d, cols_d = np.array(rows_d), np.array(cols_d)
        mask_d = (rows_d >= 0) & (rows_d < src_dev.height) & (cols_d >= 0) & (cols_d < src_dev.width)
        dev_data = src_dev.read(1)
        dev_vals = np.full(len(pop_lons), np.nan)
        dev_vals[mask_d] = dev_data[rows_d[mask_d], cols_d[mask_d]]

    # Sample OTSU values.
    src_otsu_list = [WarpedVRT(rasterio.open(f), nodata=0) for f in otsu_paths]
    otsu_mosaic, otsu_transform = merge(src_otsu_list, method='first', nodata=0)
    for s in src_otsu_list: s.close()
    
    rows_o, cols_o = rasterio.transform.rowcol(otsu_transform, pop_lons, pop_lats)
    rows_o, cols_o = np.array(rows_o), np.array(cols_o)
    mask_o = (rows_o >= 0) & (rows_o < otsu_mosaic.shape[1]) & (cols_o >= 0) & (cols_o < otsu_mosaic.shape[2])
    otsu_vals = np.full(len(pop_lons), 0)
    otsu_vals[mask_o] = otsu_mosaic[0][rows_o[mask_o], cols_o[mask_o]]

    results = []
    for zone_id, zone_name in ZONE_NAMES.items():
        valid_mask = (otsu_vals == zone_id) & (dev_vals >= 0) & (dev_vals != NODATA) & (pop_vals > 0)
        if np.any(valid_mask):
            valid_dev = dev_vals[valid_mask]
            valid_pop = pop_vals[valid_mask]
            weighted_mean = np.sum(valid_dev * valid_pop) / np.sum(valid_pop)
            results.append({
                "Continent": continent,
                "Country": country_name,
                "Intensity": intensity,
                "Spatial_Category": zone_name,
                "Deviation_Index": weighted_mean,
                "Zone_Population": np.sum(valid_pop)
            })
    return results

# 4. Main workflow
def main():
    print("🌍 开始计算全球图 D (雨云图) 所需的国家人口加权偏离指数...")
    print("加载全球国家边界文件...")
    gdf = gpd.read_file(BOUNDARIES_GPKG)
    
    # Read completed countries to resume processing.
    processed_countries = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            existing_df = pd.read_csv(OUTPUT_CSV)
            processed_countries = set(existing_df['Country'].unique())
            print(f"\n📦 发现已有结果文件，已包含 {len(processed_countries)} 个国家，将自动跳过它们。")
        except Exception as e:
            print(f"读取历史 CSV 失败: {e}")
    # ----------------------------------------------------

    print("\n🔍 ============ 开始执行数据完整性全局预检 ============")
    continents = [d for d in os.listdir(OTSU_ROOT) if os.path.isdir(os.path.join(OTSU_ROOT, d))]
    
    valid_countries_cache = {} 
    missing_log = []
    
    for cont in continents:
        cont_path = os.path.join(OTSU_ROOT, cont)
        countries = [d for d in os.listdir(cont_path) if os.path.isdir(os.path.join(cont_path, d))]
        
        for coun in countries:
            # Skip checks and calculations for countries already in the CSV.
            if coun in processed_countries:
                continue 
            # ----------------------------------------------------------------

            missing_items, country_geom = check_data_completeness(cont, coun, gdf)
            if missing_items:
                missing_log.append(f"  ❌ {coun} 缺失: {', '.join(missing_items)}")
            else:
                valid_countries_cache[(cont, coun)] = country_geom

    if missing_log:
        print(f"\n⚠️ 发现 {len(missing_log)} 个国家数据缺失，将自动跳过这些国家：")
        for log in sorted(missing_log):
            print(log)
    
    print(f"\n✅ 预检完成：共有 {len(valid_countries_cache)} 个国家数据完全齐备。")
    print("====================================================\n")
    
    if not valid_countries_cache:
        print("🛑 没有找到数据完全齐备的国家，程序终止。请根据上方报错补充数据。")
        return

    # ----------------------------------------------------
    # Process countries that pass input checks.
    # ----------------------------------------------------
    all_results = []
    for intensity in INTENSITIES:
        print(f"\n🚀 开始处理设施强度: {intensity}")
        
        for (cont, coun), country_geom in valid_countries_cache.items():
            print(f"  正在处理: {cont} -> {coun}...", end="\r", flush=True)
            res = process_country_statistics(cont, coun, intensity, country_geom)
            if res:
                all_results.extend(res)
    
    # ----------------------------------------------------
    # Write output.
    # ----------------------------------------------------
    if all_results:
        os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
        df_out = pd.DataFrame(all_results)
        
        # Append records using mode='a'.
        file_exists = os.path.exists(OUTPUT_CSV)
        # Write the header only if the output file does not exist.
        df_out.to_csv(OUTPUT_CSV, mode='a', index=False, header=not file_exists, encoding="utf-8-sig")
        # -------------------------------------------------
        
        print(f"\n🎉 完美！新增国家的数据已成功追加并保存至: \n   {OUTPUT_CSV}")
    else:
        print("\n⚠️ 提取完成，没有新增的有效数据需要保存。")

if __name__ == "__main__":
    main()