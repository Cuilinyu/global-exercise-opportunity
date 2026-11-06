import os
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.merge import merge
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
import traceback

# 1. Paths
BASE_DIR = "/home/storageSDA1/fyz_zrh/experience_new"

OTSU_ROOT = os.path.join(BASE_DIR, "result/Output_UrbanRural_Accessibility")
ACC_ROOT  = os.path.join(BASE_DIR, "result/Population accessibility_gray_new(no grass)/Global(no grass)")
OUTPUT_ROOT = os.path.join(BASE_DIR, "result/UrbanRural_Deviation_Index_Global") # Global output path.
BOUNDARIES_GPKG = os.path.join(BASE_DIR, "data/global_country_boundaries1.gpkg")

INTENSITIES = [
    "High_Intensity_Sports_accessibility.tif",
    "Medium_Intensity_Sports_accessibility.tif",
    "Low_Intensity_Sports_accessibility.tif"
]

ZONE_NAMES = {1: "Rural", 2: "Suburban", 3: "Urban"}

# 2. Utilities
def get_acc_path_from_otsu(otsu_path):
    acc_path = otsu_path.replace(OTSU_ROOT, ACC_ROOT)
    file_name = os.path.basename(acc_path).replace("UrbanRural_OTSU_", "")
    return os.path.join(os.path.dirname(acc_path), file_name)

# 3. Core calculations
def process_single_country(continent, country_name, intensity):
    """Calculate a country's benchmark and generate its intermediate TIF."""
    country_otsu_dir = os.path.join(OTSU_ROOT, continent, country_name)
    if not os.path.exists(country_otsu_dir): return None

    # Step A: calculate the benchmark (Stage 1).
    zone_values = {1: [], 2: [], 3: []}
    acc_paths, otsu_paths = [], []

    for city_name in sorted(os.listdir(country_otsu_dir)):
        city_path = os.path.join(country_otsu_dir, city_name)
        if not os.path.isdir(city_path): continue
        o_file = os.path.join(city_path, f"UrbanRural_OTSU_{intensity}")
        a_file = get_acc_path_from_otsu(o_file)
        if os.path.exists(o_file) and os.path.exists(a_file):
            acc_paths.append(a_file); otsu_paths.append(o_file)
            try:
                with rasterio.open(o_file) as src_o, rasterio.open(a_file) as src_a:
                    o_data, a_data = src_o.read(1), src_a.read(1)
                    valid = (a_data > 0) & np.isfinite(a_data) & np.isin(o_data, [1, 2, 3])
                    for z in [1, 2, 3]:
                        mask = valid & (o_data == z)
                        if mask.any(): zone_values[z].extend(a_data[mask].astype(np.float64).tolist())
            except: continue

    if not any(zone_values.values()): return None

    means = {}
    for z in [1, 2, 3]:
        vals = np.array(zone_values[z]) if zone_values[z] else np.array([])
        if vals.size > 0:
            cap = max(np.percentile(vals, 95), 0.01)
            means[z] = {'mean': np.clip(vals, 0, cap).mean(), 'cap': cap}
        else:
            means[z] = {'mean': np.nan, 'cap': np.nan}

    # Step B: generate intermediate rasters (Stage 2).
    # Use a VRT to avoid block overwrite artefacts [cite: 38, 39].
    src_acc_list = [WarpedVRT(rasterio.open(f), nodata=0) for f in acc_paths]
    acc_mosaic, acc_transform = merge(src_acc_list, method='max', nodata=0)
    
    src_otsu_list = [WarpedVRT(rasterio.open(f), nodata=0) for f in otsu_paths]
    otsu_mosaic, otsu_transform = merge(src_otsu_list, method='first', nodata=0)

    for s in src_acc_list + src_otsu_list: s.close()

    acc, zone = acc_mosaic[0].astype(np.float32), otsu_mosaic[0].astype(np.uint8)
    valid = (acc >= 0) & np.isfinite(acc) & np.isin(zone, [1, 2, 3]) # Retain zero values to avoid gaps [cite: 41].
    out = np.full_like(acc, -9999.0, dtype=np.float32)

    for z in [1, 2, 3]:
        ms = means.get(z, {})
        if np.isnan(ms.get('mean', np.nan)): continue
        mask = valid & (zone == z)
        if mask.any():
            out[mask] = np.clip(acc[mask], 0, ms['cap']) / ms['mean']

    # Save country-level intermediate files.
    temp_dir = os.path.join(OUTPUT_ROOT, "temp_countries", intensity)
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"{country_name}_deviation.tif")
    
    profile = {'driver': 'GTiff', 'height': out.shape[0], 'width': out.shape[1],
               'count': 1, 'dtype': rasterio.float32, 'crs': "EPSG:4326",
               'transform': acc_transform, 'nodata': -9999.0, 'compress': 'lzw'}
    
    with rasterio.open(temp_path, 'w', **profile) as dst:
        dst.write(out, 1)
    
    return temp_path

# 4. Main workflow
if __name__ == "__main__":
    print("🌍 开始生成全球尺度城乡体育设施机会偏离指数图...")

    # A. Load country boundaries.
    gdf = gpd.read_file(BOUNDARIES_GPKG)
    # Identify countries with corresponding directories (continent, country).
    # Directory names must match gaul0_name or continent in the attribute table.
    print(f"✅ 已加载边界文件，共 {len(gdf)} 个要素。")

    for intensity in INTENSITIES:
        print(f"\n🚀 处理强度类型: {intensity}")
        country_tifs = []

        # B. Process continents and countries.
        # Traverse OTSU_ROOT and locate boundaries using the GPKG.
        continents = [d for d in os.listdir(OTSU_ROOT) if os.path.isdir(os.path.join(OTSU_ROOT, d))]
        
        for cont in continents:
            cont_path = os.path.join(OTSU_ROOT, cont)
            countries = [d for d in os.listdir(cont_path) if os.path.isdir(os.path.join(cont_path, d))]
            
            for coun in countries:
                print(f"  正在处理: {cont} -> {coun}...", end="\r")
                res_path = process_single_country(cont, coun, intensity)
                if res_path:
                    country_tifs.append(res_path)

        # C. Merge global output.
        if country_tifs:
            print(f"\n📦 开始执行全球合并 ({len(country_tifs)} 个国家)...")
            final_out_dir = os.path.join(OUTPUT_ROOT, "Global_Result")
            os.makedirs(final_out_dir, exist_ok=True)
            final_path = os.path.join(final_out_dir, f"Global_Deviation_{intensity}")

            # Open country-level intermediate rasters with a VRT.
            src_files = [rasterio.open(f) for f in country_tifs]
            # Country overlaps are limited; 'max' or 'first' can be used for merging.
            # Set nodata correctly to preserve valid zeros.
            global_mosaic, global_trans = merge(src_files, method='max', nodata=-9999.0)
            
            profile = src_files[0].profile.copy()
            profile.update({
                'height': global_mosaic.shape[1],
                'width': global_mosaic.shape[2],
                'transform': global_trans,
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512
            })

            with rasterio.open(final_path, 'w', **profile) as dst:
                dst.write(global_mosaic[0], 1)
            
            for s in src_files: s.close()
            print(f"✅ 全球总图已生成: {final_path}")
        else:
            print(f"⚠️ 未找到任何有效国家数据用于合并。")

    print("\n🎉 全球图层计算全部完成！")