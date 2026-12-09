
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import re
import argparse
import time
import html
import unicodedata
import difflib

import numpy as np
import pandas as pd
import geopandas as gpd
import cartopy.crs as ccrs

from shapely.geometry import (
    Polygon, MultiPolygon, GeometryCollection,
    LineString, MultiLineString
)
from shapely.ops import unary_union, linemerge


# ============================================================
# 1. Paths
# ============================================================
BASE = Path(repository_path('inputs/raw'))
CLASS_DIR = BASE / "classification(no grass)"

BOUNDARY_NEW = BASE / "data/global_country_boundaries_china_clipped.gpkg"
BOUNDARY_OLD = BASE / "data/global_country_boundaries1.gpkg"
BOUNDARY = BOUNDARY_NEW if BOUNDARY_NEW.exists() else BOUNDARY_OLD

OUT = Path(repository_path('outputs/total_sports_facility_ratio'))
OUT.mkdir(parents=True, exist_ok=True)

COUNTRY_CSV = OUT / "Country_Total_Sports_Facility_Ratio.csv"
CONTINENT_CSV = OUT / "Continent_Total_Sports_Facility_Ratio.csv"
SVG = OUT / "Total_Sports_Facility_Area_Ratio_balanced1.svg"

AREA_CRS = "EPSG:6933"

FILES = {
    "low_area_m2": "Low_Intensity_Sports.geojson",
    "medium_area_m2": "Medium_Intensity_Sports.geojson",
    "high_area_m2": "High_Intensity_Sports.geojson",
}


# ============================================================
# Colour palette
# ============================================================
COLORS = [
    "#3691D0",
    "#8BCECB",
    "#D9EBCF",
    "#E8CF81",
    "#E09E5A",
    "#D1624E",
]

NODATA = "#E6E6E6"
OCEAN = "#DCEFF7"
EDGE = "#777777"
FRAME = "#666666"


# ============================================================
# SVG optimization parameters
#
# Prioritize boundary fidelity.
# Do not use aggressive 20-30 km simplification.
# ============================================================
FILL_SIMPLIFY_M = 5000       # Simplify filled outlines at approximately 5 km.
BORDER_SIMPLIFY_M = 2000     # Simplify borders at approximately 2 km to balance detail and size.

# Filter only genuinely tiny fragments.
MIN_PART_AREA_M2 = 1.0e5     # 0.1 km²
MIN_HOLE_AREA_M2 = 1.0e5

COORD_DECIMALS = 2  # Reduce jagged edges caused by SVG coordinate rounding.

SVG_WIDTH = 1417
SVG_HEIGHT = 760

MAP_LEFT = 18
MAP_RIGHT = 1399
MAP_TOP = 10
MAP_BOTTOM = 635

FONT = "Arial"


# ============================================================
# Country names
# ============================================================
ALIASES = {
    "Bolivia": "Bolivia (Plurinational State of)",
    "Bosnia_Herzegovina": "Bosnia and Herzegovina",
    "Burkina_Faso": "Burkina Faso",
    "Cape_Verde": "Cabo Verde",
    "Central_African_Republic": "Central African Republic",
    "Comores": "Comoros",
    "Congo_Brazzaville": "Congo",
    "Congo_Democratic_Republic": "Democratic Republic of the Congo",
    "Cook_Islands": "Cook Islands",
    "Costa_Rica": "Costa Rica",
    "Czech_Republic": "Czechia",
    "East_Timor": "Timor-Leste",
    "El_Salvador": "El Salvador",
    "Equatorial_Guinea": "Equatorial Guinea",
    "Faroe_Islands": "Faroe Islands",
    "Germany_Latest": "Germany",
    "Guinea_Bissau": "Guinea-Bissau",
    "Ile_De_Clipperton": "Clipperton Island",
    "Iran": "Iran (Islamic Republic Of)",
    "Isle_Of_Man": "Isle of Man",
    "Ivory_Coast": "Côte d'Ivoire",
    "Laos": "Lao People's Democratic Republic",
    "Macedonia": "North Macedonia",
    "Marshall_Islands": "Marshall Islands",
    "Micronesia": "Micronesia (Federated States of)",
    "Moldova": "Republic of Moldova",
    "Netherlands": "Netherlands (Kingdom of the)",
    "New_Caledonia": "New Caledonia",
    "New_Zealand": "New Zealand",
    "North_Korea": "Democratic People's Republic of Korea",
    "Papua_New_Guinea": "Papua New Guinea",
    "Pitcairn_Islands": "Pitcairn",
    "Polynesie_Francaise": "French Polynesia",
    "Russia": "Russian Federation",
    "Sao_Tome_And_Principe": "Sao Tome And Principe",
    "Sierra_Leone": "Sierra Leone",
    "Solomon_Islands": "Solomon Islands",
    "South_Africa": "South Africa",
    "South_Korea": "Republic Of Korea",
    "South_Sudan": "South Sudan",
    "Sri_Lanka": "Sri Lanka",
    "Syria": "Syrian Arab Republic",
    "Taiwan": "China",
    "Tanzania": "United Republic of Tanzania",
    "Turkey": "Türkiye",
    "United_Kingdom": "United Kingdom of Great Britain and Northern Ireland",
    "Us": "United States of America",
    "Venezuela": "Venezuela (Bolivarian Republic Of)",
    "Vietnam": "Viet Nam",
    "Swaziland": "Eswatini",
    "Wallis_Et_Futuna": "Wallis and Futuna Islands",
    "Saint_Helena_Ascension_And_Tristan_Da_Cunha": "Saint Helena",
    "American_Oceania": "American Samoa",
    "Azores": "Portugal",
    "Canary_Islands": "Spain",
    "Senegal_And_Gambia": "Senegal",
    "Malaysia_Singapore_Brunei": "Malaysia",
    "Israel_And_Palestine": "Israel",
    "Haiti_And_Domrep": "Haiti",
    "Ireland_And_Northern_Ireland": "Ireland",
    "Guernsey_Jersey": "Guernsey",
    "Gcc_States": "Saudi Arabia",
}

BOUNDARY_MERGE = {
    "Taiwan Province of China": "China",
    "Taiwan": "China",
}


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("_", " ").replace("’", "'")
    s = re.sub(r"[^A-Za-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def continent_name(s):
    s = norm_name(s)

    if "central america" in s or "north america" in s:
        return "North America"
    if "south america" in s:
        return "South America"
    if "africa" in s:
        return "Africa"
    if "asia" in s:
        return "Asia"
    if "europe" in s:
        return "Europe"
    if any(x in s for x in ["oceania", "australia", "pacific"]):
        return "Oceania"

    return None


# ============================================================
# Global boundaries
# ============================================================
def load_world():
    print(f"使用边界：{BOUNDARY}")

    w = gpd.read_file(BOUNDARY).to_crs("EPSG:4326")

    try:
        w["geometry"] = w.geometry.make_valid()
    except Exception:
        pass

    w["gaul0_name"] = w["gaul0_name"].replace(BOUNDARY_MERGE)

    w = (
        w[["gaul0_name", "geometry"]]
        .dissolve("gaul0_name")
        .reset_index()
    )

    # Always calculate area from the original unsimplified geometry.
    w["country_area_m2"] = (
        w.to_crs(AREA_CRS)
        .geometry.area
        .values
    )

    return w


# ============================================================
# Sports-facility area
# ============================================================
def collect_facilities(world):
    lookup = {
        norm_name(x): x
        for x in world["gaul0_name"]
    }

    rows = []

    for cdir in CLASS_DIR.iterdir():
        if not cdir.is_dir():
            continue

        continent = continent_name(cdir.name)
        if not continent:
            continue

        for d in cdir.iterdir():
            if not d.is_dir():
                continue

            target = ALIASES.get(d.name, d.name)
            key = norm_name(target)

            if key in lookup:
                country = lookup[key]

            else:
                close = difflib.get_close_matches(
                    key,
                    lookup.keys(),
                    n=1,
                    cutoff=0.60,
                )

                if not close:
                    print(f"⚠️ 未匹配：{d.name}")
                    continue

                country = lookup[close[0]]

            row = {
                "continent": continent,
                "gaul0_name": country,
                "source_folder": d.name,
            }

            found = False

            for col, filename in FILES.items():
                p = d / filename
                area = 0.0

                if p.exists():
                    try:
                        g = gpd.read_file(p)
                        g = g[g.geometry.notna()].copy()

                        if not g.empty:
                            try:
                                g["geometry"] = g.geometry.make_valid()
                            except Exception:
                                pass

                            area = (
                                g.to_crs(AREA_CRS)
                                .geometry.area
                                .sum()
                            )

                        found = True

                    except Exception as e:
                        print(f"⚠️ 读取失败：{p}: {e}")

                row[col] = float(area)

            if found:
                row["total_facility_area_m2"] = sum(
                    row[x] for x in FILES
                )

                rows.append(row)

    fac = pd.DataFrame(rows)

    if fac.empty:
        raise RuntimeError("没有成功读取体育设施数据。")

    return (
        fac.groupby(
            ["continent", "gaul0_name"],
            as_index=False,
        )
        .agg(
            low_area_m2=("low_area_m2", "sum"),
            medium_area_m2=("medium_area_m2", "sum"),
            high_area_m2=("high_area_m2", "sum"),
            total_facility_area_m2=("total_facility_area_m2", "sum"),
            source_folders=(
                "source_folder",
                lambda x: " + ".join(sorted(set(x))),
            ),
        )
    )


# ============================================================
# Statistics
# ============================================================
def make_tables(world, fac):
    x = world.merge(
        fac,
        on="gaul0_name",
        how="left",
    )

    x["ratio_pct"] = (
        x["total_facility_area_m2"]
        / x["country_area_m2"]
        * 100
    )

    valid = x["ratio_pct"].dropna()

    qs = np.quantile(
        valid,
        [0, 1/6, 2/6, 3/6, 4/6, 5/6, 1],
    )

    qs = np.maximum.accumulate(qs)

    for i in range(1, len(qs)):
        if qs[i] <= qs[i - 1]:
            qs[i] = np.nextafter(
                qs[i - 1],
                np.inf,
            )

    labels = [
        f"{qs[i]:.3g}–{qs[i + 1]:.3g}"
        for i in range(6)
    ]

    x["ratio_class"] = pd.cut(
        x["ratio_pct"],
        bins=qs,
        labels=labels,
        include_lowest=True,
    )

    # Country table
    for col in [
        "country_area_m2",
        "low_area_m2",
        "medium_area_m2",
        "high_area_m2",
        "total_facility_area_m2",
    ]:
        x[col.replace("_m2", "_km2")] = x[col] / 1e6

    x[
        [
            "continent",
            "gaul0_name",
            "country_area_km2",
            "low_area_km2",
            "medium_area_km2",
            "high_area_km2",
            "total_facility_area_km2",
            "ratio_pct",
            "ratio_class",
            "source_folders",
        ]
    ].to_csv(
        COUNTRY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # Continent table
    v = x.dropna(
        subset=[
            "continent",
            "total_facility_area_m2",
        ]
    )

    c = v.groupby(
        "continent",
        as_index=False,
    ).agg(
        n_countries=("gaul0_name", "nunique"),
        continent_area_m2=("country_area_m2", "sum"),
        low_area_m2=("low_area_m2", "sum"),
        medium_area_m2=("medium_area_m2", "sum"),
        high_area_m2=("high_area_m2", "sum"),
        total_facility_area_m2=("total_facility_area_m2", "sum"),
    )

    c["ratio_pct"] = (
        c["total_facility_area_m2"]
        / c["continent_area_m2"]
        * 100
    )

    c["share_of_global_facility_pct"] = (
        c["total_facility_area_m2"]
        / c["total_facility_area_m2"].sum()
        * 100
    )

    for col in [
        "continent_area_m2",
        "low_area_m2",
        "medium_area_m2",
        "high_area_m2",
        "total_facility_area_m2",
    ]:
        c[col.replace("_m2", "_km2")] = c[col] / 1e6

    c.to_csv(
        CONTINENT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n六分位阈值：")
    for i in range(6):
        print(
            f"{i + 1}: "
            f"{qs[i]:.8g} – {qs[i + 1]:.8g}"
        )

    return x, labels


# ============================================================
# Geometry helpers
# ============================================================
def iter_polygons(g):
    if g is None or g.is_empty:
        return

    if isinstance(g, Polygon):
        yield g

    elif isinstance(g, MultiPolygon):
        for p in g.geoms:
            yield from iter_polygons(p)

    elif isinstance(g, GeometryCollection):
        for p in g.geoms:
            yield from iter_polygons(p)


def iter_lines(g):
    if g is None or g.is_empty:
        return

    if isinstance(g, LineString):
        yield g

    elif isinstance(g, MultiLineString):
        for line in g.geoms:
            yield line

    elif isinstance(g, GeometryCollection):
        for x in g.geoms:
            yield from iter_lines(x)


def clean_polygon(
    p,
    simplify=FILL_SIMPLIFY_M,
):
    'Apply mild simplification to a projected country polygon while preserving islands and coastlines where possible.'
    if p.area < MIN_PART_AREA_M2:
        return None

    holes = []

    for ring in p.interiors:
        try:
            if Polygon(ring).area >= MIN_HOLE_AREA_M2:
                holes.append(list(ring.coords))
        except Exception:
            pass

    try:
        p = Polygon(
            list(p.exterior.coords),
            holes,
        )
    except Exception:
        pass

    try:
        p = p.simplify(
            simplify,
            preserve_topology=True,
        )
    except Exception:
        pass

    return None if p.is_empty else p


def clean_country_geometry(g):
    if g is None or g.is_empty:
        return None

    polys = []

    for p in iter_polygons(g):
        p = clean_polygon(p)

        if p is not None:
            polys.append(p)

    if not polys:
        return None

    return unary_union(polys)


def project_safe(g, proj, src):
    if g is None or g.is_empty:
        return None

    try:
        return proj.project_geometry(
            g,
            src,
        )
    except Exception as e:
        print("⚠️ 投影失败：", e)
        return None


# ============================================================
# Build lightweight map layers.
#
# Main steps:
# Group filled polygons by class.
# Represent national borders as a shared line network.
# Remove duplicate borders with unary_union.
# ============================================================
def build_layers(world, labels):
    proj = ccrs.Robinson()
    src = ccrs.PlateCarree()

    countries = []

    for _, row in world.iterrows():

        pg = project_safe(
            row.geometry,
            proj,
            src,
        )

        if pg is None:
            continue

        pg = clean_country_geometry(pg)

        if pg is None:
            continue

        countries.append({
            "class": (
                None
                if pd.isna(row["ratio_class"])
                else str(row["ratio_class"])
            ),
            "geometry": pg,
        })

    # ========================================================
    # Filled-polygon layer
    #
    # Write one SVG path per class
    # without a second aggressive simplification pass.
    # ========================================================
    layers = []

    nodata = [
        r["geometry"]
        for r in countries
        if r["class"] is None
    ]

    if nodata:
        layers.append(
            (
                "No data",
                NODATA,
                unary_union(nodata),
            )
        )

    for label, color in zip(
        labels,
        COLORS,
    ):
        geoms = [
            r["geometry"]
            for r in countries
            if r["class"] == label
        ]

        if geoms:
            layers.append(
                (
                    label,
                    color,
                    unary_union(geoms),
                )
            )

    # ========================================================
    # National-border layer
    #
    # Extract exterior rings from every country
    # and apply unary_union once.
    #
    # The China-Mongolia border previously had two coincident lines;
    # ↓
    # retain only one line.
    # ========================================================
    border_lines = []

    for r in countries:

        for p in iter_polygons(
            r["geometry"]
        ):
            try:
                border_lines.append(
                    LineString(
                        [c[:2] for c in p.exterior.coords]
                    )
                )
            except Exception:
                pass

    print(
        f"原始国家边界线段："
        f"{len(border_lines)}"
    )

    border_network = unary_union(
        border_lines
    )

    # Apply mild simplification to the merged border network.
    try:
        border_network = (
            border_network.simplify(
                BORDER_SIMPLIFY_M,
                preserve_topology=False,
            )
        )
    except Exception:
        pass

    # Merge connected segments into longer lines where possible.
    try:
        border_network = linemerge(
            border_network
        )
    except Exception:
        pass

    return (
        layers,
        border_network,
        proj,
    )


# ============================================================
# 10. SVG path
# ============================================================
def fmt(x):
    s = (
        f"{x:.{COORD_DECIMALS}f}"
        .rstrip("0")
        .rstrip(".")
    )

    return "0" if s == "-0" else s


def ring_path(coords, transform):
    coords = list(coords)

    if len(coords) < 2:
        return ""

    x, y = coords[0][:2]
    x, y = transform(x, y)

    out = [
        f"M{fmt(x)},{fmt(y)}"
    ]

    for c in coords[1:]:
        x, y = c[:2]
        x, y = transform(x, y)

        out.append(
            f"L{fmt(x)},{fmt(y)}"
        )

    out.append("Z")

    return "".join(out)


def polygon_path(
    poly,
    transform,
):
    parts = [
        ring_path(
            poly.exterior.coords,
            transform,
        )
    ]

    for hole in poly.interiors:
        parts.append(
            ring_path(
                hole.coords,
                transform,
            )
        )

    return "".join(parts)


def geom_path(
    g,
    transform,
):
    if g is None or g.is_empty:
        return ""

    return "".join(
        polygon_path(
            p,
            transform,
        )
        for p in iter_polygons(g)
    )


def line_path(
    line,
    transform,
):
    coords = list(line.coords)

    if len(coords) < 2:
        return ""

    x, y = coords[0][:2]
    x, y = transform(x, y)

    out = [
        f"M{fmt(x)},{fmt(y)}"
    ]

    for c in coords[1:]:
        x, y = c[:2]
        x, y = transform(x, y)

        out.append(
            f"L{fmt(x)},{fmt(y)}"
        )

    return "".join(out)


def lines_path(
    g,
    transform,
):
    if g is None or g.is_empty:
        return ""

    return "".join(
        line_path(
            line,
            transform,
        )
        for line in iter_lines(g)
    )


# ============================================================
# Robinson projection frame
# ============================================================
def projection_boundary(proj):
    try:
        b = proj.boundary

        if b is None or b.is_empty:
            return None

        return Polygon(
            [c[:2] for c in b.coords]
        )

    except Exception as e:
        print(
            "⚠️ Robinson外框失败：",
            e,
        )

        return None


# ============================================================
# Write the SVG.
# ============================================================
def write_svg(
    layers,
    borders,
    proj,
    labels,
):
    boundary = projection_boundary(
        proj
    )

    minx, maxx = proj.x_limits
    miny, maxy = proj.y_limits

    aw = MAP_RIGHT - MAP_LEFT
    ah = MAP_BOTTOM - MAP_TOP

    scale = min(
        aw / (maxx - minx),
        ah / (maxy - miny),
    )

    real_w = (
        (maxx - minx)
        * scale
    )

    real_h = (
        (maxy - miny)
        * scale
    )

    x0 = (
        MAP_LEFT
        + (aw - real_w) / 2
    )

    y0 = (
        MAP_TOP
        + (ah - real_h) / 2
    )

    def transform(x, y):
        return (
            x0 + (x - minx) * scale,
            y0 + (maxy - y) * scale,
        )

    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        (
            f'<svg '
            f'xmlns="http://www.w3.org/2000/svg" '
            f'width="{SVG_WIDTH}" '
            f'height="{SVG_HEIGHT}" '
            f'viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}">'
        ),
        (
            f'<rect width="{SVG_WIDTH}" '
            f'height="{SVG_HEIGHT}" '
            f'fill="#FFFFFF"/>'
        ),
    ]

    # ========================================================
    # Ocean
    # ========================================================
    bd = ""

    if boundary is not None:

        bd = geom_path(
            boundary,
            transform,
        )

        if bd:
            parts.append(
                f'<path d="{bd}" '
                f'fill="{OCEAN}" '
                f'stroke="none"/>'
            )

    # ========================================================
    # Country fills
    # ========================================================
    for _, color, g in layers:

        d = geom_path(
            g,
            transform,
        )

        if not d:
            continue

        parts.append(
            f'<path d="{d}" '
            f'fill="{color}" '
            f'fill-rule="evenodd" '
            f'stroke="none"/>'
        )

    # ========================================================
    # Deduplicated national borders
    # ========================================================
    border_d = lines_path(
        borders,
        transform,
    )

    if border_d:

        parts.append(
            f'<path d="{border_d}" '
            f'fill="none" '
            f'stroke="{EDGE}" '
            f'stroke-width="0.35" '
            f'stroke-linejoin="round" '
            f'stroke-linecap="round"/>'
        )

    # ========================================================
    # Caspian water masks national fills and boundary lines inside the lake.
    # ========================================================
    water_d = geom_path(caspian_geometry(proj), transform)
    parts.append(f'<path id="caspian-water" d="{water_d}" fill="{OCEAN}" stroke="{EDGE}" stroke-width="0.35" fill-rule="evenodd"/>')

    # Robinson projection frame
    # ========================================================
    if bd:

        parts.append(
            f'<path d="{bd}" '
            f'fill="none" '
            f'stroke="{FRAME}" '
            f'stroke-width="1.1"/>'
        )

    # ========================================================
    # Colour scale
    # ========================================================
    CB_X = 245
    CB_Y = 684
    CB_W = 850
    CB_H = 20
    CELL = CB_W / 6

    parts.append(
        f'<text '
        f'x="{CB_X + CB_W / 2}" '
        f'y="{CB_Y - 15}" '
        f'text-anchor="middle" '
        f'font-family="{FONT}" '
        f'font-size="18">'
        f'Total sports-facility area ratio (%)'
        f'</text>'
    )

    for i, color in enumerate(COLORS):

        parts.append(
            f'<rect '
            f'x="{fmt(CB_X + i * CELL)}" '
            f'y="{CB_Y}" '
            f'width="{fmt(CELL)}" '
            f'height="{CB_H}" '
            f'fill="{color}"/>'
        )

    parts.append(
        f'<rect '
        f'x="{CB_X}" '
        f'y="{CB_Y}" '
        f'width="{CB_W}" '
        f'height="{CB_H}" '
        f'fill="none" '
        f'stroke="#333333" '
        f'stroke-width="0.7"/>'
    )

    for i, label in enumerate(labels):

        x = (
            CB_X
            + (i + 0.5) * CELL
        )

        parts.append(
            f'<text '
            f'x="{fmt(x)}" '
            f'y="{CB_Y + CB_H + 19}" '
            f'text-anchor="middle" '
            f'font-family="{FONT}" '
            f'font-size="14">'
            f'{html.escape(str(label))}'
            f'</text>'
        )

    # ========================================================
    # No data
    # ========================================================
    ND_X = 1150
    ND_Y = 682

    parts.append(
        f'<rect '
        f'x="{ND_X}" '
        f'y="{ND_Y}" '
        f'width="22" '
        f'height="22" '
        f'fill="{NODATA}"/>'
    )

    parts.append(
        f'<text '
        f'x="{ND_X + 31}" '
        f'y="{ND_Y + 17}" '
        f'font-family="{FONT}" '
        f'font-size="15">'
        f'No data'
        f'</text>'
    )

    parts.append(
        "</svg>"
    )

    SVG.write_text(
        "\n".join(parts),
        encoding="utf-8",
    )


# ============================================================
# 13. MAIN
# ============================================================

def load_saved_statistics(world):
    """Redraw only: preserve saved ratios/classes; never write statistics."""
    saved = pd.read_csv(COUNTRY_CSV, float_precision="round_trip")
    if set(saved.gaul0_name) != set(world.gaul0_name):
        raise ValueError("Saved statistics and boundary countries differ; run full calculation")
    x = saved[["gaul0_name", "country_area_km2", "ratio_pct", "ratio_class"]].merge(world, on="gaul0_name", how="left", validate="many_to_one", sort=False)
    if not np.allclose(x.country_area_m2 / 1e6, x.country_area_km2, rtol=1e-10, atol=1e-8):
        raise ValueError("Boundary areas changed; run full calculation")
    qs = np.quantile(x.ratio_pct.dropna(), [0, 1/6, 2/6, 3/6, 4/6, 5/6, 1])
    qs = np.maximum.accumulate(qs)
    for i in range(1, len(qs)):
        if qs[i] <= qs[i-1]:
            qs[i] = np.nextafter(qs[i-1], np.inf)
    labels = [f"{qs[i]:.3g}–{qs[i+1]:.3g}" for i in range(6)]
    expected = pd.cut(x.ratio_pct, bins=qs, labels=labels, include_lowest=True)
    if not expected.astype("string").fillna("").equals(x.ratio_class.astype("string").fillna("")):
        raise ValueError("Saved classes do not match original quantile algorithm")
    print(f"Reusing {COUNTRY_CSV}: {len(x)} countries; ratios and classes verified")
    return x, labels


def caspian_geometry(proj):
    # Natural Earth 110m LAKES omits the Caspian; it is an interior ring of LAND.
    # Display overlay only: country-area denominators and statistics are untouched.
    from cartopy.io import shapereader
    from shapely.geometry import Point
    land = shapereader.natural_earth(resolution="110m", category="physical", name="land")
    matches = []
    for geom in shapereader.Reader(land).geometries():
        for polygon in iter_polygons(geom):
            for ring in polygon.interiors:
                water = Polygon(ring)
                if water.contains(Point(51, 42)):
                    matches.append(water)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Caspian water polygon, found {len(matches)}")
    return project_safe(matches[0], proj, ccrs.PlateCarree())

def main():
    global SVG
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description="Sports area ratio map; --plot-only reuses existing statistics")
    parser.add_argument("--plot-only", action="store_true", help="Skip facility GeoJSON and table writes; reuse and validate Country CSV")
    parser.add_argument("--output-svg", type=Path, help="Optional SVG output path")
    args = parser.parse_args()
    if args.output_svg:
        SVG = args.output_svg
        SVG.parent.mkdir(parents=True, exist_ok=True)


    print("1/5 读取全球边界...")
    world = load_world()

    if args.plot_only:
        world, labels = load_saved_statistics(world)
    else:
        print("2/5 汇总体育设施...")
        fac = collect_facilities(world)
        print("3/5 生成统计表...")
        world, labels = make_tables(world, fac)

    print(
        "4/5 Robinson投影 + "
        "低强度简化 + 去重复国界..."
    )

    layers, borders, proj = build_layers(
        world,
        labels,
    )

    print(
        "5/5 写出轻量纯矢量SVG..."
    )

    write_svg(
        layers,
        borders,
        proj,
        labels,
    )

    print(f"Elapsed: {time.perf_counter() - started:.2f} s")
    size = (
        SVG.stat().st_size
        / 1024
    )

    print("\n==============================")
    print(f"✅ SVG：{SVG}")
    print(f"✅ SVG大小：{size:.1f} KB")
    print(
        f"✅ 填色简化："
        f"{FILL_SIMPLIFY_M / 1000:.1f} km"
    )
    print(
        f"✅ 国界简化："
        f"{BORDER_SIMPLIFY_M / 1000:.1f} km"
    )
    print(
        f"✅ 最小岛屿："
        f"{MIN_PART_AREA_M2 / 1e6:.1f} km²"
    )
    print("✅ 国家共同边界已去重")
    print("✅ 真矢量SVG")
    print("==============================")


if __name__ == "__main__":
    main()