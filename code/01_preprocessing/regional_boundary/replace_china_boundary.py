from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# Paths.
# ============================================================

BASE = Path(
    "/mnt/orico2/fyz_zrh/experience_new"
)

GLOBAL_GPKG = (
    BASE /
    "data/global_country_boundaries1.gpkg"
)

CHINA_GEOJSON = (
    BASE /
    "data/China_city.geojson"
)

OUT_GPKG = (
    BASE /
    "data/global_country_boundaries_china_replaced.gpkg"
)


# ============================================================
# Settings.
# ============================================================

COUNTRY_FIELD = "gaul0_name"

# Boundary names to remove before inserting the replacement China geometry.
CHINA_NAMES = [
    "China",
    "Taiwan",
    "Taiwan Province of China",
]


# ============================================================
# 1. Read global boundaries
# ============================================================

print("=" * 70)
print("1. 读取原全球边界")
print("=" * 70)

world = gpd.read_file(
    GLOBAL_GPKG
)

print("国家/地区数量：", len(world))
print("CRS：", world.crs)
print("字段：")
print(world.columns.tolist())

print("\n几何类型：")
print(
    world.geometry.geom_type.value_counts(
        dropna=False
    )
)


if COUNTRY_FIELD not in world.columns:
    raise KeyError(
        f"找不到字段：{COUNTRY_FIELD}"
    )


# ============================================================
# 2. Inspect China-related source records
# ============================================================

china_old_mask = (
    world[COUNTRY_FIELD]
    .astype(str)
    .isin(CHINA_NAMES)
)

china_old = (
    world.loc[
        china_old_mask
    ]
    .copy()
)

print("\n原文件中的中国相关记录：")

if china_old.empty:
    print("⚠️ 没找到精确名称，搜索包含 China/Taiwan 的名称：")

    candidates = world[
        world[COUNTRY_FIELD]
        .astype(str)
        .str.contains(
            "China|Taiwan",
            case=False,
            na=False
        )
    ]

    print(
        candidates[
            [COUNTRY_FIELD]
        ].to_string(
            index=False
        )
    )

else:

    print(
        china_old[
            [COUNTRY_FIELD]
        ].to_string(
            index=False
        )
    )


# ============================================================
# 3. Read the China publication GeoJSON
# ============================================================

print("\n" + "=" * 70)
print("2. 读取 China_city.geojson")
print("=" * 70)

china = gpd.read_file(
    CHINA_GEOJSON
)

print("要素数量：", len(china))
print("CRS：", china.crs)

print("\n几何类型：")

print(
    china.geometry.geom_type.value_counts(
        dropna=False
    )
)


# ============================================================
# 4. Repair geometries
# ============================================================

china["geometry"] = (
    china.geometry.make_valid()
)


# ============================================================
# 5. Retain Polygon/MultiPolygon geometries
# ============================================================

polygon_mask = (
    china.geometry.geom_type.isin(
        [
            "Polygon",
            "MultiPolygon",
        ]
    )
)

china_polygon = (
    china.loc[
        polygon_mask
    ]
    .copy()
)

print(
    "\n用于国家边界的 Polygon 数量：",
    len(china_polygon)
)

if china_polygon.empty:
    raise RuntimeError(
        "China_city.geojson "
        "中没有可用的面要素。"
    )


# ============================================================
# 6. Check CRS
# ============================================================

if china_polygon.crs is None:
    raise RuntimeError(
        "China_city.geojson 没有 CRS。"
    )

if world.crs is None:
    raise RuntimeError(
        "global_country_boundaries1.gpkg 没有 CRS。"
    )


# ============================================================
# 7. Reproject the China GeoJSON to the global boundary CRS
# ============================================================

print(
    "\n中国边界：",
    china_polygon.crs,
    "→",
    world.crs
)

china_polygon = (
    china_polygon.to_crs(
        world.crs
    )
)


# ============================================================
# 8. Dissolve 375 administrative units into one China geometry
# ============================================================

print("\n" + "=" * 70)
print("3. 合并中国行政区")
print("=" * 70)

china_geometry = (
    china_polygon
    .geometry
    .union_all()
)

print(
    "合并后几何类型：",
    china_geometry.geom_type
)


# ============================================================
# 9. Create the country-level China record
# ============================================================
#
# Preserve source attributes.
# Copy fields from the original China record.
# Replace only the geometry.
#
# Retain other GPKG attributes.
# ============================================================

if not china_old.empty:

    # Prefer the original China record.
    exact_china = china_old[
        china_old[COUNTRY_FIELD]
        .astype(str)
        .eq("China")
    ]

    if not exact_china.empty:
        template = (
            exact_china
            .iloc[[0]]
            .copy()
        )

    else:
        template = (
            china_old
            .iloc[[0]]
            .copy()
        )

else:

    # If no China record exists,
    # create an empty record.
    template = gpd.GeoDataFrame(
        {
            col: [None]
            for col in world.columns
            if col != "geometry"
        },
        geometry=[None],
        crs=world.crs
    )


# Set the country name to China.
template.loc[
    template.index[0],
    COUNTRY_FIELD
] = "China"

# Replace geometry.
template.loc[
    template.index[0],
    "geometry"
] = china_geometry


# ============================================================
# 10. Remove the original China/Taiwan records
# ============================================================

print("\n" + "=" * 70)
print("4. 删除原 China / Taiwan")
print("=" * 70)

world_without_china = (
    world.loc[
        ~china_old_mask
    ]
    .copy()
)

print(
    "删除前：",
    len(world)
)

print(
    "删除后：",
    len(world_without_china)
)


# ============================================================
# 11. Insert the replacement China geometry
# ============================================================

world_new = pd.concat(
    [
        world_without_china,
        template,
    ],
    ignore_index=True
)

world_new = gpd.GeoDataFrame(
    world_new,
    geometry="geometry",
    crs=world.crs
)


# ============================================================
# 12. Repair final geometries
# ============================================================

world_new["geometry"] = (
    world_new.geometry.make_valid()
)


# ============================================================
# 13. Check that exactly one China record remains
# ============================================================

china_check = world_new[
    world_new[COUNTRY_FIELD]
    .astype(str)
    .eq("China")
]

print("\n最终 China 数量：", len(china_check))

if len(china_check) != 1:
    raise RuntimeError(
        "最终 China 记录数量不是 1，"
        "请检查国家名称。"
    )


# ============================================================
# 14. Check for remaining separate Taiwan records
# ============================================================

taiwan_check = world_new[
    world_new[COUNTRY_FIELD]
    .astype(str)
    .str.contains(
        "Taiwan",
        case=False,
        na=False
    )
]

print(
    "最终单独 Taiwan 记录数量：",
    len(taiwan_check)
)

if not taiwan_check.empty:

    print(
        taiwan_check[
            [COUNTRY_FIELD]
        ]
    )


# ============================================================
# 15. Compare source and replacement areas using EPSG:6933
# ============================================================

AREA_CRS = "EPSG:6933"

print("\n" + "=" * 70)
print("5. 面积检查")
print("=" * 70)

new_china_area = (
    china_check
    .to_crs(AREA_CRS)
    .geometry
    .area
    .sum()
    / 1e6
)

print(
    f"新 China 面积："
    f"{new_china_area:,.2f} km²"
)


if not china_old.empty:

    old_area = (
        china_old
        .to_crs(AREA_CRS)
        .geometry
        .area
        .sum()
        / 1e6
    )

    print(
        f"原 China + Taiwan 面积："
        f"{old_area:,.2f} km²"
    )

    print(
        f"面积差："
        f"{new_china_area - old_area:,.2f} km²"
    )


# ============================================================
# 16. Export the new GPKG
# ============================================================

print("\n" + "=" * 70)
print("6. 保存新全球边界")
print("=" * 70)

world_new.to_file(
    OUT_GPKG,
    driver="GPKG"
)

print(
    "✅ 已保存：",
    OUT_GPKG
)


# ============================================================
# 17. Reload and validate
# ============================================================

print("\n" + "=" * 70)
print("7. 重新读取验证")
print("=" * 70)

check = gpd.read_file(
    OUT_GPKG
)

print(
    "重新读取国家/地区数量：",
    len(check)
)

print(
    "重新读取 CRS：",
    check.crs
)

print(
    "China 数量：",
    (
        check[COUNTRY_FIELD]
        .astype(str)
        .eq("China")
        .sum()
    )
)

print(
    "Taiwan 单独数量：",
    (
        check[COUNTRY_FIELD]
        .astype(str)
        .str.contains(
            "Taiwan",
            case=False,
            na=False
        )
        .sum()
    )
)

print("\n✅ 全部完成")