import os
os.environ['VSI_CACHE'] = 'TRUE'
os.environ['VSI_CACHE_SIZE'] = '1000000000'
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'

import numpy as np
import rasterio
from rasterio.warp import reproject, transform_bounds
from rasterio.enums import Resampling as ResamplingEnum
from rasterio.windows import from_bounds
from skimage.filters import threshold_multiotsu
import warnings

warnings.filterwarnings("ignore")

# 1. File paths
# Select the continent and country batch; defaults show the Turkey example.
CONTINENT = os.environ.get("CONTINENT", "Europe")
COUNTRY = os.environ.get("COUNTRY", "Turkey")
INPUT_ROOT = os.environ.get("INPUT_ROOT", "inputs")
OUTPUT_BASE = os.environ.get("OUTPUT_ROOT", "outputs")
VIIRS_GLOBAL_PATH = os.path.join(INPUT_ROOT, "nightlights", "LongNTL_2022.tif")
INPUT_ROOT_DIR = os.path.join(
    OUTPUT_BASE, "accessibility", "no_grass", CONTINENT, COUNTRY
)
OUTPUT_ROOT_DIR = os.path.join(
    OUTPUT_BASE, "settlement_classification", "no_grass", CONTINENT, COUNTRY
)

INTENSITIES = [
    "High_Intensity_Sports_accessibility.tif",
    "Medium_Intensity_Sports_accessibility.tif",
    "Low_Intensity_Sports_accessibility.tif"
]

# 2. Algorithm parameters
CONFIG = {
    "min_light_threshold": 0.1,
    "max_light_threshold": 500,
    "min_valid_pixel": 100,
    "resampling_method": ResamplingEnum.bilinear,
    "force_crs_check": True,
    "out_nodata_value": 255
}

# 3. Read global night-time lights in windows to limit memory use
def read_viirs_area(global_viirs_src, target_bounds, target_crs):
    src_crs = global_viirs_src.crs
    dst_crs = target_crs
    if src_crs != dst_crs:
        left, bottom, right, top = transform_bounds(dst_crs, src_crs, *target_bounds)
    else:
        left, bottom, right, top = target_bounds
    
    window = from_bounds(left, bottom, right, top, global_viirs_src.transform)
    viirs_window_data = global_viirs_src.read(1, window=window, masked=True)
    viirs_window_transform = global_viirs_src.window_transform(window)
    
    viirs_data = viirs_window_data.filled(np.nan)
    src_nodata = global_viirs_src.nodata if global_viirs_src.nodata is not None else -3.4e38
    viirs_data[viirs_data == src_nodata] = np.nan
    
    finite_mask = np.isfinite(viirs_data) & (viirs_data > -1e30)
    viirs_data = np.where(finite_mask, viirs_data, 0.0)
    viirs_data = np.maximum(viirs_data, 0.0)
    
    return viirs_data, viirs_window_transform, src_crs

# 4. Align to the target TIF
def align_viirs_to_target(viirs_data, viirs_transform, viirs_crs, target_src):
    viirs_aligned = np.empty((target_src.height, target_src.width), dtype=np.float32)
    reproject(
        source=viirs_data,
        destination=viirs_aligned,
        src_transform=viirs_transform,
        src_crs=viirs_crs,
        src_nodata=np.nan,
        dst_transform=target_src.transform,
        dst_crs=target_src.crs,
        dst_nodata=np.nan,
        resampling=CONFIG["resampling_method"],
    )
    finite_mask = np.isfinite(viirs_aligned) & (viirs_aligned > -1e30)
    viirs_aligned = np.where(finite_mask, viirs_aligned, 0.0)
    viirs_aligned = np.maximum(viirs_aligned, 0.0)
    return viirs_aligned

# 5. Log-scale OTSU classification
def classify_urban_rural_otsu(viirs_array, city_name="", intensity_name=""):
    classified = np.ones_like(viirs_array, dtype=np.uint8)
    n_total = viirs_array.size
    
    valid_mask = (np.isfinite(viirs_array) & (viirs_array >= CONFIG["min_light_threshold"]) & (viirs_array <= CONFIG["max_light_threshold"]))
    valid_pixels = viirs_array[valid_mask]
    n_valid = len(valid_pixels)
    
    print(f"    ▶ [{city_name}] 有效灯光像素: {n_valid} / {n_total}")
    
    if n_valid < CONFIG["min_valid_pixel"]:
        print(f"      ⚠️ 警告: 有效像素不足，全部划为乡村。")
        return classified
    
    try:
        log_pixels = np.log1p(valid_pixels)
        log_thresholds = threshold_multiotsu(log_pixels, classes=3)
        th1 = np.expm1(log_thresholds[0])
        th2 = np.expm1(log_thresholds[1])
    except ValueError as e:
        p33, p67 = np.percentile(valid_pixels, [33, 67])
        th1, th2 = p33, p67
    
    mask_suburban = valid_mask & (viirs_array >= th1) & (viirs_array < th2)
    mask_urban = valid_mask & (viirs_array >= th2)
    
    classified[mask_suburban] = 2
    classified[mask_urban] = 3
    
    return classified

# 6. Global processing loop
def process_city_files():
    # Check that the input path exists.
    if not os.path.exists(INPUT_ROOT_DIR):
        print(f"\n❌ 致命错误：输入路径不存在！\n请检查这个路径是不是写错了：\n{INPUT_ROOT_DIR}\n")
        return

    if not os.path.exists(OUTPUT_ROOT_DIR):
        os.makedirs(OUTPUT_ROOT_DIR)

    # Check the number of input files.
    print(f"🔎 正在扫描文件夹：{INPUT_ROOT_DIR} ...")
    total_files_to_process = 0
    for root, dirs, files in os.walk(INPUT_ROOT_DIR):
        for intensity_file in INTENSITIES:
            # Match filename suffixes to allow different prefixes.
            if any(f.endswith(intensity_file) for f in files):
                total_files_to_process += 1
                
    if total_files_to_process == 0:
        print(f"\n❌ 致命错误：找到了 0 个文件！")
        print(f"在 {INPUT_ROOT_DIR} 下，没有任何文件匹配你设置的 INTENSITIES。")
        print("请检查：1. 文件夹是不是空的？ 2. 你的 TIF 文件到底叫什么名字？\n")
        return
        
    print(f"✅ 扫描完毕！共找到 {total_files_to_process} 个目标文件，开始处理...")

    with rasterio.open(VIIRS_GLOBAL_PATH) as viirs_global_src:
        print(f"🌍 成功加载全球灯光大文件: {VIIRS_GLOBAL_PATH}")
        
        for root, dirs, files in os.walk(INPUT_ROOT_DIR):
            for intensity_file in INTENSITIES:
                # Find the actual filename, allowing prefixes.
                target_filename = next((f for f in files if f.endswith(intensity_file)), None)
                if not target_filename:
                    continue
                
                target_tif_path = os.path.join(root, target_filename)
                rel_path = os.path.relpath(root, INPUT_ROOT_DIR)
                out_dir = os.path.join(OUTPUT_ROOT_DIR, rel_path)
                os.makedirs(out_dir, exist_ok=True)
                out_tif_path = os.path.join(out_dir, f"UrbanRural_OTSU_{intensity_file}")
                
                city_name = os.path.basename(root)
                print(f"\n📍 正在处理: {city_name} | {intensity_file}")
                
                try:
                    with rasterio.open(target_tif_path) as target_src:
                        target_bounds = target_src.bounds
                        viirs_city_data, viirs_city_transform, viirs_crs = read_viirs_area(viirs_global_src, target_bounds, target_src.crs)
                        viirs_aligned = align_viirs_to_target(viirs_city_data, viirs_city_transform, viirs_crs, target_src)
                        
                        urban_rural_mask = classify_urban_rural_otsu(viirs_aligned, city_name, intensity_file)
                        
                        acc_data = target_src.read(1)
                        acc_nodata = target_src.nodata
                        out_nodata_value = CONFIG["out_nodata_value"]
                        out_data = urban_rural_mask.astype(np.uint8)
                        
                        if acc_nodata is not None:
                            nodata_mask = (acc_data == acc_nodata) | np.isnan(acc_data) | (acc_data < 0)
                            out_data[nodata_mask] = out_nodata_value
                        
                        # Copy source raster metadata.
                        meta = target_src.meta.copy()
                        meta.update(
                            dtype=rasterio.uint8,
                            nodata=out_nodata_value,
                            compress='lzw'
                        )

                        with rasterio.open(out_tif_path, 'w', **meta) as dst:
                            dst.write(out_data, 1)
                            
                        print(f"    ✅ 结果已保存: UrbanRural_OTSU_{intensity_file}")
                            
                except Exception as e:
                    print(f"    ❌ {city_name} 处理失败: {e}")

if __name__ == "__main__":
    print("==================================================")
    print("🚀 开始运行: 全球 OTSU 城乡划分 (带防空跑拦截系统)")
    print("==================================================")
    process_city_files()
    print("==================================================")