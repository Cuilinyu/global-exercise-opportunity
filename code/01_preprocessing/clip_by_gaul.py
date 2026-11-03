import geopandas as gpd
import pandas as pd
import os
import re
import warnings
import time
from shapely.validation import make_valid

warnings.filterwarnings('ignore')

# ================= 超参数配置 =================
# GAUL 边界文件路径（全球）
GAUL_PATH = r"/home/storageSDA1/fyz_zrh/experience/data/boundaries-GAUL/GAUL_2024_L2.shp"

# 大洲名称（用于构建路径）
CONTINENT_NAME = "Central America(no grass)"

# 国家映射表文件路径（由上一个匹配脚本生成）
MAPPING_FILE = r"/home/storageSDA1/fyz_zrh/experience/data/gaul0_name(country)/Central_America_gaul0_name_country.csv"

# 分类文件名称映射（保持不变）
CLASS_FILES = {
    "High_Intensity_Sports": "High_Intensity_Sports.geojson",
    "Medium_Intensity_Sports": "Medium_Intensity_Sports.geojson",
    "Low_Intensity_Sports": "Low_Intensity_Sports.geojson"
}

# 基础路径（用于构建具体国家路径）
CLASS_BASE_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/classification/"      # 分类根目录
Boundaries_BASE = r"/home/storageSDA1/fyz_zrh/experience_new/data/city_boundary/Central America" # 边界输出根目录

# 坐标系配置
TARGET_CRS = "EPSG:4326"
# 【核心修改】设为 None，因为数据本身就是 EPSG:4326，禁止强制赋值错误坐标系
REAL_ORIGIN_CRS = None 

# 二级行政区字段名（可根据 GAUL 实际字段调整）
GAUL_NAME_FIELD = "gaul2_name"
ADD_CODE_IF_DUPLICATE = True   # 是否在重复城市名后添加 code
# ==============================================

def format_city_name(name):
    """规范化城市名称，用于文件夹命名"""
    if not isinstance(name, str):
        name = str(name)
    name = re.sub(r'[^\w\-]', '_', name)
    return name.strip('_')

def fix_geometry(geom):
    """修复无效几何对象"""
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        try:
            return make_valid(geom)
        except Exception:
            return geom.buffer(0)
    return geom

def process_country(gaul_country, osm_country, continent, gaul_gdf_global):
    """
    处理单个国家：根据 GAUL 国家名筛选边界，按二级行政区裁剪分类数据
    """
    print(f"\n{'='*60}")
    print(f"开始处理国家：GAUL = {gaul_country}，OSM = {osm_country}")
    print('='*60)

    # 构建该国家对应的路径
    national_class_dir = os.path.join(CLASS_BASE_DIR, continent, osm_country)
    output_base = os.path.join(CLASS_BASE_DIR, continent, osm_country, "facilities_by_gaul")
    boundary_output = os.path.join(Boundaries_BASE, osm_country)

    # 创建输出目录
    os.makedirs(output_base, exist_ok=True)
    os.makedirs(boundary_output, exist_ok=True)

    # -------------------- 1. 筛选目标国家 --------------------
    print("筛选目标国家边界...")
    if "gaul0_name" not in gaul_gdf_global.columns:
        raise ValueError("GAUL 文件中缺少 'gaul0_name' 字段")
    
    country_mask = gaul_gdf_global["gaul0_name"] == gaul_country
    if not country_mask.any():
        print(f"警告：GAUL 中未找到国家 '{gaul_country}'，跳过该国家。")
        return
    
    gaul_gdf = gaul_gdf_global[country_mask].copy()
    print(f"找到 {len(gaul_gdf)} 条记录属于国家 {gaul_country}")
    print(f"GAUL 国家边界坐标范围: {gaul_gdf.total_bounds}")

    # -------------------- 2. 确保 gaul2 名称不为空 --------------------
    if GAUL_NAME_FIELD not in gaul_gdf.columns:
        raise ValueError(f"GAUL 文件中缺少 '{GAUL_NAME_FIELD}' 字段")
    gaul_gdf = gaul_gdf[gaul_gdf[GAUL_NAME_FIELD].notna() & (gaul_gdf[GAUL_NAME_FIELD] != "")].copy()
    if gaul_gdf.empty:
        print("警告：筛选后无有效二级行政区，跳过。")
        return
    print(f"有效二级行政区数量（按记录数）: {len(gaul_gdf)}")

    # -------------------- 3. 按二级行政区融合几何 --------------------
    if "gaul2_code" in gaul_gdf.columns:
        group_field = "gaul2_code"
        name_field = GAUL_NAME_FIELD
    else:
        group_field = GAUL_NAME_FIELD
        name_field = GAUL_NAME_FIELD
        print("警告：未找到 'gaul2_code' 字段，将使用名称分组，可能导致同名区域被合并。")

    dissolved = gaul_gdf.dissolve(by=group_field, aggfunc='first')[['geometry', name_field]]
    dissolved = dissolved.reset_index().rename(columns={group_field: "city_code", name_field: "city_name"})

    # 修复融合后的几何
    dissolved['geometry'] = dissolved['geometry'].apply(fix_geometry)
    dissolved = dissolved[dissolved.is_valid & ~dissolved.is_empty].copy()
    print(f"融合后得到 {len(dissolved)} 个独立城市。")

    # -------------------- 4. 读取该国家的分类数据 (【修复】简化CRS逻辑) --------------------
    national_data = {}
    for cls_name, filename in CLASS_FILES.items():
        filepath = os.path.join(national_class_dir, filename)
        if not os.path.exists(filepath):
            print(f"警告：未找到分类文件 {filepath}，跳过该分类")
            continue
        
        print(f"\n===== 加载分类数据: {cls_name} =====")
        print(f"文件路径: {filepath}")
        
        try:
            gdf = gpd.read_file(filepath)
        except Exception as e:
            print(f"错误：读取文件失败 {e}")
            continue

        print(f"原始文件要素总数: {len(gdf)}")
        print(f"原始文件识别的CRS: {gdf.crs}")
        print(f"原始文件坐标范围: {gdf.total_bounds}")

        # 【修复后的逻辑】仅在文件无CRS时才尝试赋值，否则信任原生CRS
        if gdf.crs is None or gdf.crs == "":
            if REAL_ORIGIN_CRS:
                print(f"警告：文件无CRS信息，强制设置为 {REAL_ORIGIN_CRS}")
                gdf.set_crs(REAL_ORIGIN_CRS, inplace=True)
            else:
                print("错误：文件无CRS信息，且未配置 REAL_ORIGIN_CRS，无法处理！")
                continue

        # 统一转换到目标坐标系 (如果原生已经是4326，这步会自动跳过，不会有副作用)
        if gdf.crs != TARGET_CRS:
            print(f"执行 CRS 转换: {gdf.crs} -> {TARGET_CRS}")
            try:
                gdf = gdf.to_crs(TARGET_CRS)
            except Exception as e:
                print(f"错误：CRS转换失败 {e}")
                continue
        else:
            print(f"CRS 已是 {TARGET_CRS}，无需转换。")
        
        print(f"最终坐标范围: {gdf.total_bounds}")

        # 修复几何
        print(f"修复几何对象...")
        gdf['geometry'] = gdf['geometry'].apply(fix_geometry)
        gdf = gdf[gdf.is_valid & ~gdf.is_empty].copy()
        print(f"修复后有效要素数: {len(gdf)}")

        if not gdf.empty:
            national_data[cls_name] = gdf
        else:
            print(f"警告：{cls_name} 修复后无有效要素，跳过。")

    if not national_data:
        print("错误：没有加载到任何有效的分类数据！")
        return

    # -------------------- 5. 遍历每个城市进行裁剪 --------------------
    city_name_counter = {}
    for idx, row in dissolved.iterrows():
        city_raw = row["city_name"]
        city_code = row["city_code"]
        geom = row.geometry

        geom = fix_geometry(geom)
        
        print(f"\n处理城市: {city_raw} (code: {city_code})")
        print(f"  边界有效性: {geom.is_valid}, 面积: {geom.area:.6f}, 范围: {geom.bounds}")
        
        if geom.is_empty or geom.area <= 0:
            print(f"  警告：城市边界为空/无面积，跳过")
            continue

        # 生成唯一文件夹名
        city_folder = format_city_name(city_raw)
        if ADD_CODE_IF_DUPLICATE:
            if city_folder in city_name_counter:
                city_name_counter[city_folder] += 1
                city_folder = f"{city_folder}_{city_code}"
            else:
                city_name_counter[city_folder] = 1

        print(f"  输出文件夹: {city_folder}")

        # 保存城市边界
        city_boundary_dir = os.path.join(boundary_output, city_folder)
        os.makedirs(city_boundary_dir, exist_ok=True)
        boundary_gdf = gpd.GeoDataFrame([{'name': city_raw, 'code': city_code}], geometry=[geom], crs=TARGET_CRS)
        boundary_path = os.path.join(city_boundary_dir, f"{city_folder}_boundaries.gpkg")
        boundary_gdf.to_file(boundary_path, driver='GPKG')
        print(f"  已保存边界: {boundary_path}")

        # 创建城市输出文件夹
        city_out_dir = os.path.join(output_base, city_folder)
        os.makedirs(city_out_dir, exist_ok=True)

        combined_list = []
        for cls_name, gdf_cls in national_data.items():
            if gdf_cls.empty:
                continue

            # 预过滤：只保留与当前城市边界相交的要素
            try:
                intersects_mask = gdf_cls.intersects(geom)
            except Exception as e:
                print(f"  空间关系判断出错 ({cls_name}): {e}")
                continue
            
            intersect_count = intersects_mask.sum()
            print(f"  {cls_name}: 共 {len(gdf_cls)} 个要素，与边界相交 {intersect_count} 个")
            
            if intersect_count == 0:
                continue

            gdf_cls_filtered = gdf_cls[intersects_mask].copy()

            # 执行裁剪
            try:
                clipped = gpd.clip(gdf_cls_filtered, geom, keep_geom_type=True)
            except Exception as e:
                print(f"  裁剪失败（{cls_name}），错误：{e}")
                print("  尝试逐个要素裁剪...")
                valid_rows = []
                for _, feat in gdf_cls_filtered.iterrows():
                    try:
                        intersection = feat.geometry.intersection(geom)
                        if not intersection.is_empty:
                            new_feat = feat.copy()
                            new_feat.geometry = intersection
                            valid_rows.append(new_feat)
                    except Exception:
                        continue
                clipped = gpd.GeoDataFrame(valid_rows, crs=TARGET_CRS) if valid_rows else gpd.GeoDataFrame(columns=gdf_cls.columns, crs=TARGET_CRS)

            if clipped.empty:
                print(f"  {cls_name} 裁剪后结果为空，跳过保存。")
                continue

            out_path = os.path.join(city_out_dir, f"{cls_name}.geojson")
            clipped.to_file(out_path, driver='GeoJSON')
            combined_list.append(clipped)
            print(f"  保存 {cls_name}: {len(clipped)} 个要素 -> {out_path}")

        if combined_list:
            all_output = pd.concat(combined_list, ignore_index=True)
            all_out_path = os.path.join(city_out_dir, "all_optimized.geojson")
            all_output.to_file(all_out_path, driver='GeoJSON')
            print(f"  保存合并文件: {all_out_path}")
        else:
            print(f"  警告：城市 {city_raw} 内无任何分类要素")

    print(f"\n国家 {gaul_country} (OSM: {osm_country}) 处理完成。")

def main():
    start_time = time.time()

    # 1. 读取国家映射表
    if not os.path.exists(MAPPING_FILE):
        print(f"错误：映射文件 {MAPPING_FILE} 不存在！")
        return
    df_map = pd.read_csv(MAPPING_FILE, encoding='utf-8-sig')
    print("映射表预览：")
    print(df_map.head())

    # 2. 筛选出 GAUL_Country 非空的行（即有匹配的国家）
    df_map = df_map[df_map["GAUL_Country"].notna() & (df_map["GAUL_Country"] != "")]
    if df_map.empty:
        print("错误：映射表中没有有效的 GAUL 国家名！")
        return

    print(f"将处理 {len(df_map)} 个国家。")

    # 3. 全局只读取一次 GAUL 文件
    print("\n正在读取全球 GAUL 边界文件 (仅读取一次)...")
    if not os.path.exists(GAUL_PATH):
        print(f"错误：GAUL 文件 {GAUL_PATH} 不存在！")
        return

    gaul_gdf_global = gpd.read_file(GAUL_PATH)
    
    print(f"GAUL 原始 CRS: {gaul_gdf_global.crs}")
    if gaul_gdf_global.crs != TARGET_CRS:
        print(f"全局转换 GAUL 至 {TARGET_CRS}...")
        gaul_gdf_global = gaul_gdf_global.to_crs(TARGET_CRS)
    
    print("全局修复 GAUL 几何对象...")
    gaul_gdf_global['geometry'] = gaul_gdf_global['geometry'].apply(fix_geometry)
    gaul_gdf_global = gaul_gdf_global[gaul_gdf_global.is_valid & ~gaul_gdf_global.is_empty].copy()
    print("GAUL 数据加载与预处理完成。")

    # 4. 遍历每个国家进行处理
    for idx, row in df_map.iterrows():
        gaul_country = row["GAUL_Country"].strip()
        osm_country = row["OSM_Country"].strip()
        national_class_dir = os.path.join(CLASS_BASE_DIR, CONTINENT_NAME, osm_country)
        if not os.path.isdir(national_class_dir):
            print(f"跳过国家：未找到分类目录 {national_class_dir}")
            continue
        try:
            process_country(gaul_country, osm_country, CONTINENT_NAME, gaul_gdf_global)
        except Exception as e:
            print(f"处理国家 {gaul_country} (OSM: {osm_country}) 时出错：{e}")
            import traceback
            traceback.print_exc()
            continue

    elapsed = time.time() - start_time
    print(f"\n所有国家处理完成！总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")

if __name__ == "__main__":
    main()