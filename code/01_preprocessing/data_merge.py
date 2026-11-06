import os
import geopandas as gpd
import pandas as pd

# Paths
# China data directories.
CHINA_BOUNDARY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/data/city_boundary/Asia/China"  # Set the local path.
CHINA_FACILITY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/classification(no grass)/Asia(no grass)/China/" # Set the local path.

# Taiwan data directories.
TAIWAN_BOUNDARY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/data/city_boundary/Asia/Taiwan" # Set the local path.
TAIWAN_FACILITY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/classification(no grass)/Asia(no grass)/Taiwan/" # Set the local path.

# Facility classes used in the main workflow.
TARGET_FACILITIES = [
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
    "Low_Intensity_Sports",
]
# ==========================================================

def merge_boundaries():
    """Copy or merge Taiwan city boundaries into the China boundary directory."""
    print("\n" + "="*60)
    print("第一步：开始合并城市边界文件")
    print("="*60)

    # 1. Find Taiwan boundary files
    print(f"正在扫描台湾边界目录: {TAIWAN_BOUNDARY_DIR}")
    taiwan_boundary_files = []
    for ext in ["*.gpkg", "*.shp", "*.geojson"]:
        taiwan_boundary_files.extend(glob.glob(os.path.join(TAIWAN_BOUNDARY_DIR, "**", ext), recursive=True))
    
    if not taiwan_boundary_files:
        print("警告：未找到台湾的边界文件！")
        return

    print(f"找到 {len(taiwan_boundary_files)} 个台湾边界文件，开始处理...")

    # 2. Read and save boundaries to the China directory
    count = 0
    for bf_path in taiwan_boundary_files:
        try:
            # Use the parent directory name as the city name.
            city_name = os.path.basename(os.path.dirname(bf_path))
            file_ext = os.path.splitext(bf_path)[1]
            
            print(f"  处理城市: {city_name}")

            # Read Taiwan boundaries.
            gdf = gpd.read_file(bf_path)
            
            # Create the corresponding city directory under China.
            target_city_dir = os.path.join(CHINA_BOUNDARY_DIR, city_name)
            os.makedirs(target_city_dir, exist_ok=True)
            
            # Save boundaries to the China directory.
            # Use the expected filename: {city_name}_boundaries.gpkg.
            target_file_path = os.path.join(target_city_dir, f"{city_name}_boundaries.gpkg")
            gdf.to_file(target_file_path, driver="GPKG")
            
            count += 1
        except Exception as e:
            print(f"    跳过（出错）: {e}")
            continue

    print(f"\n边界文件合并完成！成功合并 {count} 个台湾城市边界到中国目录。")

def merge_facilities():
    """Append Taiwan facilities to the China files for all three intensity classes."""
    print("\n" + "="*60)
    print("第二步：开始合并运动设施文件")
    print("="*60)

    for fac_name in TARGET_FACILITIES:
        print(f"\n正在处理设施类别: {fac_name}")
        
        china_file = os.path.join(CHINA_FACILITY_DIR, f"{fac_name}.geojson")
        taiwan_file = os.path.join(TAIWAN_FACILITY_DIR, f"{fac_name}.geojson")

        # Check file existence.
        if not os.path.exists(china_file):
            print(f"  错误：中国设施文件不存在: {china_file}")
            continue
        if not os.path.exists(taiwan_file):
            print(f"  警告：台湾设施文件不存在，跳过: {taiwan_file}")
            continue

        try:
            # Read data.
            print("  读取中国设施...")
            gdf_china = gpd.read_file(china_file)
            print(f"    中国现有设施数: {len(gdf_china)}")

            print("  读取台湾设施...")
            gdf_taiwan = gpd.read_file(taiwan_file)
            print(f"    台湾现有设施数: {len(gdf_taiwan)}")

            # Concatenate data.
            print("  正在合并...")
            gdf_combined = gpd.GeoDataFrame(
                pd.concat([gdf_china, gdf_taiwan], ignore_index=True), 
                crs=gdf_china.crs
            )
            
            # Remove empty geometries.
            gdf_combined = gdf_combined[~gdf_combined.geometry.is_empty]
            gdf_combined = gdf_combined[gdf_combined.geometry.notna()]

            # Overwrite the China facility file.
            print(f"  正在保存合并后文件（共 {len(gdf_combined)} 个设施）...")
            gdf_combined.to_file(china_file, driver="GeoJSON")
            print("  完成！")

        except Exception as e:
            print(f"  处理失败: {e}")

if __name__ == "__main__":
    import glob # Import locally to limit global scope.
    
    print("开始执行：中国+台湾 数据合并脚本")
    
    # Merge files.
    merge_boundaries()
    merge_facilities()
    
    print("\n" + "="*60)
    print("所有合并操作已完成！")
    print("现在你可以直接运行主代码处理 --country China 了。")
    print("="*60)