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

# ================= 1. 全局路径与配置 =================
BASE_DIR = "/home/storageSDA1/fyz_zrh/experience_new"

# 之前文件1生成的偏离系数临时国家文件夹
DEV_TEMP_ROOT = os.path.join(BASE_DIR, "result/UrbanRural_Deviation_Index_Global/temp_countries")
# OTSU分类图所在路径
OTSU_ROOT = os.path.join(BASE_DIR, "result/Output_UrbanRural_Accessibility")
# 人口数据根目录
BASE_POP_DIR = os.path.join(BASE_DIR, "data/pop_data")
# 国家边界
BOUNDARIES_GPKG = os.path.join(BASE_DIR, "data/global_country_boundaries1.gpkg")

# 最终 CSV 输出路径
OUTPUT_CSV = os.path.join(BASE_DIR, "result/UrbanRural_Deviation_Index_Global/FigD_National_Weighted_Deviation.csv")

INTENSITIES = [
    "High_Intensity_Sports",
    "Medium_Intensity_Sports",
    "Low_Intensity_Sports"
]

ZONE_NAMES = {1: "Rural", 2: "Peri-urban", 3: "Urban"}
NODATA = -9999.0

# 人口名称映射字典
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

# 专门用于纠正边界 GPKG 内部名字的字典
BOUNDARY_NAME_OVERRIDES = {
    # 你的文件夹名字 : GPKG属性表里最可能的官方名字
    "Bosnia_Herzegovina": "Bosnia and Herzegovina",
    "Cape_Verde": "Cabo Verde",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo", 
    "Czech_Republic": "Czechia",
    "Germany_Latest": "Germany",
    "Macedonia": "North Macedonia", 
    "Russia": "Russian Federation",
    "Bolivia": "Bolivia (Plurinational State of)", # 有些数据源也直接叫 "Bolivia"
    "Comores": "Comoros",
    "Congo_Brazzaville": "Congo", # 区分于刚果金(Democratic Republic of the Congo)
    "East_Timor": "Timor-Leste", # 官方通行写法
    "Guinea_Bissau": "Guinea-Bissau", # 注意是连字符不是下划线
    "Iran": "Iran (Islamic Republic Of)", # 或者直接叫 "Iran"
    "Isle_Of_Man": "Isle of Man",
    "Ivory_Coast": "Côte D'Ivoire",
    "Laos": "Lao People's Democratic Republic", # 缩写可能是 "Lao PDR"
    "Micronesia": "Micronesia (Federated States of)",
    "Moldova": "Republic of Moldova",
    "Netherlands": "Netherlands (Kingdom of the)", # 有时官方叫 "Netherlands (the)"
    "North_Korea": "Democratic People's Republic of Korea", # 朝鲜全称
    "South_Korea": "Republic Of Korea", # 韩国全称
    "Syria": "Syrian Arab Republic",
    "Tanzania": "United Republic of Tanzania",
    "United_Kingdom": "United Kingdom of Great Britain and Northern Ireland", # 或简写 "United Kingdom"
    "Us": "United States of America", # 或者 "United States"
    "Venezuela": "Venezuela (Bolivarian Republic Of)",
    "Vietnam": "Viet Nam", # 联合国标准拼法中间通常有空格

    # ---- 需要特别注意的两个特殊情况 ----
    "Ireland_And_Northern_Ireland": "Ireland", 

}
# ================= 2. 辅助与预检函数 =================
def normalize_name(text):
    import re
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def find_population_tif(country_name):
    """全局搜索人口 TIF 文件"""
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
    """安全获取国家边界 geometry (增强兼容版)"""
    # 1. 优先去字典里找有没有官方真名，没有就用原名
    search_name = BOUNDARY_NAME_OVERRIDES.get(country_name, country_name)
    
    try:
        # 2. 尝试精确匹配 gaul0_name 字段 (不替换空格)
        geom = gdf[gdf['gaul0_name'] == search_name]
        if not geom.empty: return geom
        
        # 3. 尝试匹配替换下划线后的 gaul0_name
        geom = gdf[gdf['gaul0_name'].str.replace(' ', '_') == search_name] 
        if not geom.empty: return geom
        
        # 4. 如果有 NAME 字段，用同样的逻辑查一遍 NAME
        if 'NAME' in gdf.columns:
            geom = gdf[gdf['NAME'] == search_name]
            if not geom.empty: return geom
            
            geom = gdf[gdf['NAME'].str.replace(' ', '_') == search_name]
            if not geom.empty: return geom
            
    except Exception:
        pass
        
    return gpd.GeoDataFrame() # 如果各种姿势都找不到，返回空

def check_data_completeness(continent, country_name, gdf):
    """【新增】检查该国所需的所有数据是否齐备，返回缺失项列表"""
    missing_items = []
    
    # 1. 检查人口数据
    if not find_population_tif(country_name):
        missing_items.append("人口栅格(Pop TIF)")
        
    # 2. 检查边界数据
    country_geom = get_country_geom(gdf, country_name)
    if country_geom.empty:
        missing_items.append("边界要素(Boundary)")

    # 3. 检查三种强度的图层
    country_otsu_dir = os.path.join(OTSU_ROOT, continent, country_name)
    for intensity in INTENSITIES:
        short_name = intensity.split('_')[0] # 提取 High/Medium/Low 用于简写报错
        
        # 检查 Deviation TIF
        dev_tif = os.path.join(DEV_TEMP_ROOT, f"{intensity}_accessibility.tif", f"{country_name}_deviation.tif")
        if not os.path.exists(dev_tif):
            missing_items.append(f"偏离图({short_name})")
            
        # 检查 OTSU (至少需存在一个城市的对应强度分类)
        otsu_paths = glob.glob(os.path.join(country_otsu_dir, "*", f"UrbanRural_OTSU_{intensity}_accessibility.tif"))
        if not otsu_paths:
            missing_items.append(f"OTSU分类({short_name})")
            
    return missing_items, country_geom

# ================= 3. 核心计算逻辑 =================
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

    # 采样 Deviation 值
    with rasterio.open(dev_tif) as src_dev:
        rows_d, cols_d = rasterio.transform.rowcol(src_dev.transform, pop_lons, pop_lats)
        rows_d, cols_d = np.array(rows_d), np.array(cols_d)
        mask_d = (rows_d >= 0) & (rows_d < src_dev.height) & (cols_d >= 0) & (cols_d < src_dev.width)
        dev_data = src_dev.read(1)
        dev_vals = np.full(len(pop_lons), np.nan)
        dev_vals[mask_d] = dev_data[rows_d[mask_d], cols_d[mask_d]]

    # 采样 OTSU 值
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

# ================= 4. 主流程 =================
def main():
    print("🌍 开始计算全球图 D (雨云图) 所需的国家人口加权偏离指数...")
    print("加载全球国家边界文件...")
    gdf = gpd.read_file(BOUNDARIES_GPKG)
    
    # -------- 【新增：读取已完成名单，实现断点续传】 --------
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
            # -------- 【新增：如果已经在历史 CSV 中，直接跳过预检和计算】 --------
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
    # 正式计算阶段 (仅处理预检合格的国家)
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
    # 输出阶段
    # ----------------------------------------------------
    if all_results:
        os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
        df_out = pd.DataFrame(all_results)
        
        # -------- 【修改：改为追加模式 mode='a'】 --------
        file_exists = os.path.exists(OUTPUT_CSV)
        # mode='a' 表示追加，header=not file_exists 表示如果文件不存在才写表头
        df_out.to_csv(OUTPUT_CSV, mode='a', index=False, header=not file_exists, encoding="utf-8-sig")
        # -------------------------------------------------
        
        print(f"\n🎉 完美！新增国家的数据已成功追加并保存至: \n   {OUTPUT_CSV}")
    else:
        print("\n⚠️ 提取完成，没有新增的有效数据需要保存。")

if __name__ == "__main__":
    main()