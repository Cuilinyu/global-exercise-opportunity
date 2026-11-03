import os
import geopandas as gpd
import pandas as pd

# ================== 请在这里配置你的路径 ==================
# 中国的数据目录
CHINA_BOUNDARY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/data/city_boundary/Asia/China"  # 替换为实际路径
CHINA_FACILITY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/classification(no grass)/Asia(no grass)/China/" # 替换为实际路径

# 台湾的数据目录
TAIWAN_BOUNDARY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/data/city_boundary/Asia/Taiwan" # 替换为实际路径
TAIWAN_FACILITY_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/classification(no grass)/Asia(no grass)/Taiwan/" # 替换为实际路径

# 设施类型列表（和你主代码保持一致）
TARGET_FACILITIES = [
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
    "Low_Intensity_Sports",
]
# ==========================================================

def merge_boundaries():
    """合并城市边界：将台湾的边界文件复制/合并到中国的边界目录下"""
    print("\n" + "="*60)
    print("第一步：开始合并城市边界文件")
    print("="*60)

    # 1. 查找台湾所有的边界文件
    print(f"正在扫描台湾边界目录: {TAIWAN_BOUNDARY_DIR}")
    taiwan_boundary_files = []
    for ext in ["*.gpkg", "*.shp", "*.geojson"]:
        taiwan_boundary_files.extend(glob.glob(os.path.join(TAIWAN_BOUNDARY_DIR, "**", ext), recursive=True))
    
    if not taiwan_boundary_files:
        print("警告：未找到台湾的边界文件！")
        return

    print(f"找到 {len(taiwan_boundary_files)} 个台湾边界文件，开始处理...")

    # 2. 逐个读取并保存到中国目录下
    count = 0
    for bf_path in taiwan_boundary_files:
        try:
            # 提取城市名：和你主代码逻辑一致，取路径倒数第二层文件夹名
            city_name = os.path.basename(os.path.dirname(bf_path))
            file_ext = os.path.splitext(bf_path)[1]
            
            print(f"  处理城市: {city_name}")

            # 读取台湾的边界
            gdf = gpd.read_file(bf_path)
            
            # 在中国边界目录下创建对应的城市文件夹
            target_city_dir = os.path.join(CHINA_BOUNDARY_DIR, city_name)
            os.makedirs(target_city_dir, exist_ok=True)
            
            # 保存到中国目录下（保持原文件名或统一命名）
            # 这里统一用原主代码识别的命名风格：{city_name}_boundaries.gpkg
            target_file_path = os.path.join(target_city_dir, f"{city_name}_boundaries.gpkg")
            gdf.to_file(target_file_path, driver="GPKG")
            
            count += 1
        except Exception as e:
            print(f"    跳过（出错）: {e}")
            continue

    print(f"\n边界文件合并完成！成功合并 {count} 个台湾城市边界到中国目录。")

def merge_facilities():
    """合并设施文件：将台湾的三类设施追加到中国的设施文件中"""
    print("\n" + "="*60)
    print("第二步：开始合并运动设施文件")
    print("="*60)

    for fac_name in TARGET_FACILITIES:
        print(f"\n正在处理设施类别: {fac_name}")
        
        china_file = os.path.join(CHINA_FACILITY_DIR, f"{fac_name}.geojson")
        taiwan_file = os.path.join(TAIWAN_FACILITY_DIR, f"{fac_name}.geojson")

        # 检查文件是否存在
        if not os.path.exists(china_file):
            print(f"  错误：中国设施文件不存在: {china_file}")
            continue
        if not os.path.exists(taiwan_file):
            print(f"  警告：台湾设施文件不存在，跳过: {taiwan_file}")
            continue

        try:
            # 读取数据
            print("  读取中国设施...")
            gdf_china = gpd.read_file(china_file)
            print(f"    中国现有设施数: {len(gdf_china)}")

            print("  读取台湾设施...")
            gdf_taiwan = gpd.read_file(taiwan_file)
            print(f"    台湾现有设施数: {len(gdf_taiwan)}")

            # 合并（concat）
            print("  正在合并...")
            gdf_combined = gpd.GeoDataFrame(
                pd.concat([gdf_china, gdf_taiwan], ignore_index=True), 
                crs=gdf_china.crs
            )
            
            # 简单清洗：去除空几何
            gdf_combined = gdf_combined[~gdf_combined.geometry.is_empty]
            gdf_combined = gdf_combined[gdf_combined.geometry.notna()]

            # 覆盖保存回中国的文件
            print(f"  正在保存合并后文件（共 {len(gdf_combined)} 个设施）...")
            gdf_combined.to_file(china_file, driver="GeoJSON")
            print("  完成！")

        except Exception as e:
            print(f"  处理失败: {e}")

if __name__ == "__main__":
    import glob # 放在这里避免污染全局
    
    print("开始执行：中国+台湾 数据合并脚本")
    
    # 执行合并
    merge_boundaries()
    merge_facilities()
    
    print("\n" + "="*60)
    print("所有合并操作已完成！")
    print("现在你可以直接运行主代码处理 --country China 了。")
    print("="*60)