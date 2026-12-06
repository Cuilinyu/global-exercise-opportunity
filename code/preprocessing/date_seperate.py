
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
import geopandas as gpd
import pandas as pd

# Configuration
# 1. Boundary root directory with country subdirectories
# This preprocessing case splits the merged Senegal/Gambia facility data.
CONTINENT = os.environ.get("CONTINENT", "Africa")
INPUT_ROOT = os.environ.get("INPUT_ROOT", "inputs")
BOUNDARIES_ROOT = os.path.join(INPUT_ROOT, "city_boundaries", CONTINENT)

# 2. Directory containing merged facility files
SOURCE_FACILITY_DIR = os.path.join(
    INPUT_ROOT, "merged_facilities", "no_grass", CONTINENT, "Senegal_And_Gambia"
)

# 3. Output root for split files
OUTPUT_ROOT = os.path.join(INPUT_ROOT, "classified_facilities", "no_grass", CONTINENT)

# 4. Facility classes
TARGET_FACILITIES = [
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
    "Low_Intensity_Sports",
]

# 5. Countries to process; an empty list scans all boundary subdirectories
TARGET_COUNTRIES = ["Senegal","Gambia"]  # Example country subset.
# 6. Buffer distance (m)
BUFFER_METERS = 50
# ===========================================

def find_gpkg_files(country_boundary_dir):
    gpkg_paths = []
    for root, dirs, files in os.walk(country_boundary_dir):
        for file in files:
            if file.lower().endswith(".gpkg"):
                gpkg_paths.append(os.path.join(root, file))
    return gpkg_paths

def load_country_boundary(country_name, country_boundary_dir):
    """Load and merge one country's boundaries, retaining required columns."""
    print(f"\n▶️  处理国家: {country_name}")
    
    gpkg_files = find_gpkg_files(country_boundary_dir)
    if not gpkg_files:
        print(f"    ❌  未找到 .gpkg 文件")
        return None
    
    print(f"    找到 {len(gpkg_files)} 个城市边界")

    gdf_list = []
    target_crs = None

    for f in gpkg_files:
        try:
            gdf = gpd.read_file(f)
            if target_crs is None:
                try:
                    target_crs = gdf.estimate_utm_crs()
                except Exception:
                    target_crs = "EPSG:3857"

            gdf_proj = gdf.to_crs(target_crs)
            gdf_proj["geometry"] = gdf_proj.geometry.buffer(BUFFER_METERS)
            gdf_4326 = gdf_proj.to_crs("EPSG:4326")
            gdf_list.append(gdf_4326)
        except Exception:
            pass

    if not gdf_list:
        print(f"    ❌  读取失败")
        return None

    # Merge boundaries and retain geometry and country_name.
    combined = gpd.GeoDataFrame(pd.concat(gdf_list, ignore_index=True), crs="EPSG:4326")
    dissolved = combined.dissolve()
    
    # Create a two-column GeoDataFrame to avoid column-name conflicts.
    clean_boundary = gpd.GeoDataFrame(
        {'country_name': [country_name]}, 
        geometry=dissolved.geometry, 
        crs="EPSG:4326"
    )
    
    # Repair topology.
    clean_boundary["geometry"] = clean_boundary.geometry.buffer(0)
    clean_boundary = clean_boundary[clean_boundary.geometry.is_valid & ~clean_boundary.geometry.is_empty]
        
    print(f"    ✅  国家边界加载完成")
    return clean_boundary

def main():
    print("="*70)
    print("设施文件拆分 - 最终修复版")
    print("="*70)

    # 1. Identify countries
    countries_to_process = TARGET_COUNTRIES
    if not countries_to_process:
        countries_to_process = [d for d in os.listdir(BOUNDARIES_ROOT) if os.path.isdir(os.path.join(BOUNDARIES_ROOT, d))]
        print(f"自动扫描到 {len(countries_to_process)} 个国家")

    # 2. Load boundaries
    print("\n[第一步] 加载国家边界...")
    country_boundaries = {}
    all_countries_list = []
    
    for country in countries_to_process:
        country_dir = os.path.join(BOUNDARIES_ROOT, country)
        if not os.path.isdir(country_dir):
            continue
            
        boundary = load_country_boundary(country, country_dir)
        if boundary is not None:
            country_boundaries[country] = boundary
            all_countries_list.append(boundary)

    if not country_boundaries:
        print("\n❌  未加载到任何边界，退出")
        return
    
    all_countries_gdf = gpd.GeoDataFrame(pd.concat(all_countries_list, ignore_index=True), crs="EPSG:4326")
    print(f"\n✅  成功加载 {len(country_boundaries)} 个国家")

    # 3. Split facilities
    print("\n[第二步] 拆分设施...")
    for fac_name in TARGET_FACILITIES:
        source_path = os.path.join(SOURCE_FACILITY_DIR, f"{fac_name}.geojson")
        if not os.path.exists(source_path):
            print(f"\n跳过 {fac_name}: 文件不存在")
            continue

        print(f"\n📦 处理: {fac_name}")
        fac_gdf = gpd.read_file(source_path)
        if fac_gdf.crs != "EPSG:4326":
            fac_gdf = fac_gdf.to_crs("EPSG:4326")

        total_count = len(fac_gdf)
        print(f"    源设施总数: {total_count}")

        country_results = {c: [] for c in country_boundaries.keys()}
        assigned_ids = set()

        # Pass 1: match within boundaries.
        print(f"\n    --- 第一轮：边界内匹配 ---")
        for country, boundary in country_boundaries.items():
            try:
                # Retain geometry only.
                boundary_geom = boundary[['geometry']]
                clipped = gpd.sjoin(fac_gdf, boundary_geom, how="inner", predicate="intersects")
                clipped = clipped.drop(columns=['index_right'])
                clipped = clipped[~clipped.index.isin(assigned_ids)]
                
                if len(clipped) > 0:
                    country_results[country].append(clipped)
                    assigned_ids.update(clipped.index.tolist())
                    print(f"    ✅ {country}: {len(clipped)} 个")
            except Exception as e:
                print(f"    ⚠️ {country} 跳过: {e}")

        # Pass 2: nearest-neighbour fallback.
        unassigned_gdf = fac_gdf[~fac_gdf.index.isin(assigned_ids)].copy()
        if len(unassigned_gdf) > 0:
            print(f"\n    --- 第二轮：最近邻兜底 ({len(unassigned_gdf)} 个) ---")
            try:
                # 1. Reproject to Web Mercator (EPSG:3857) for distance calculations
                unassigned_proj = unassigned_gdf.to_crs("EPSG:3857")
                countries_proj = all_countries_gdf.to_crs("EPSG:3857")
                
                # 2. Match nearest neighbours
                nearest_result = gpd.sjoin_nearest(unassigned_proj, countries_proj, how="left")
                
                # 3. Assign features by country
                for country in country_boundaries.keys():
                    matched_idx = nearest_result[nearest_result['country_name'] == country].index
                    if len(matched_idx) > 0:
                        # Retrieve geometries from the source data.
                        nearest_for_country = unassigned_gdf.loc[matched_idx].copy()
                        country_results[country].append(nearest_for_country)
                        assigned_ids.update(matched_idx.tolist())
                        print(f"    ✅ {country}: 兜底 {len(nearest_for_country)} 个")
            except Exception as e:
                print(f"    ❌ 兜底失败: {e}")

        # Save results.
        print(f"\n    --- 保存文件 ---")
        final_assigned = 0
        for country, dfs_list in country_results.items():
            if not dfs_list:
                continue
            
            final_gdf = gpd.GeoDataFrame(pd.concat(dfs_list, ignore_index=True), crs="EPSG:4326")
            final_gdf = final_gdf.drop_duplicates(keep="first")
            
            out_dir = os.path.join(OUTPUT_ROOT, country)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{fac_name}.geojson")
            
            try:
                final_gdf.to_file(out_path, driver="GeoJSON")
                cnt = len(final_gdf)
                final_assigned += cnt
                print(f"    💾 {country}: 保存 {cnt} 个")
            except Exception as e:
                print(f"    ❌ {country} 保存失败: {e}")

        print(f"\n    📊 完成: 总计 {total_count} | 分配 {final_assigned} | 未分配 {total_count - final_assigned}")

    print("\n" + "="*70)
    print("🎉 全部处理完成！")
    print("="*70)

if __name__ == "__main__":
    main()