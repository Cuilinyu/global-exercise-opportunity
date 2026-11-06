from pathlib import Path
from collections import defaultdict
import re

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform

# ============================================================
# 1. Paths and parameters
# ============================================================

ROOT = Path("/mnt/orico2/fyz_zrh/experience_new")

MASK_ROOT = ROOT / "result/Output_UrbanRural_Accessibility"
POP_TIF = ROOT / "data/population_data/population_aligned_Global_accessibility.tif"

GDP_CSV = ROOT / "data/economy_data/GDP 数据(OSM).csv"
GDP_YEAR = 2022
GDP_THRESHOLD = 13845.0   # Economic classification of the Global North and Global South.

OUT_DIR = ROOT / "result/urban_suburban_rural_accessibility_tables_logscale"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIFS = {
    "High": ROOT / "result/distribution_map_corrected/Global_High_Intensity_Sports_accessibility.tif",
    "Medium": ROOT / "result/distribution_map_corrected/Global_Medium_Intensity_Sports_accessibility.tif",
    "Low": ROOT / "result/distribution_map_corrected/Global_Low_Intensity_Sports_accessibility.tif",
}

COMPOSITE_TIF = (
    ROOT
    / "result/accessibility_colour/global_regional_statistics/"
      "Global_Composite_Accessibility_raw.tif"
)

MASK_NAME = "UrbanRural_OTSU_High_Intensity_Sports_accessibility.tif"

SETTLEMENTS = {
    1: "Rural",
    2: "Suburban",
    3: "Urban",
}

METRICS = ["High", "Medium", "Low", "Composite"]

LOWER_Q, UPPER_Q = 0.001, 0.999
SAMPLE_SIZE = 1500

REGION_RENAME = {
    "Central America": "North America"
}

REGION_ORDER = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "Oceania",
    "South America",
    "Global",
]


# ============================================================
# 2. Classify countries by GDP per capita
# ============================================================

def norm_name(x):
    x = str(x).strip().lower()
    x = re.sub(r"[\s\-_.,'’()]+", "", x)
    return x


COUNTRY_ALIASES = {
    norm_name("United States of America"): norm_name("United States"),
    norm_name("Russian Federation"): norm_name("Russia"),
    norm_name("Republic of Korea"): norm_name("South Korea"),
    norm_name("Korea, Republic of"): norm_name("South Korea"),
    norm_name("Democratic People's Republic of Korea"): norm_name("North Korea"),
    norm_name("Iran (Islamic Republic of)"): norm_name("Iran"),
    norm_name("Viet Nam"): norm_name("Vietnam"),
    norm_name("Lao People's Democratic Republic"): norm_name("Laos"),
    norm_name("Syrian Arab Republic"): norm_name("Syria"),
    norm_name("United Republic of Tanzania"): norm_name("Tanzania"),
    norm_name("Bolivia (Plurinational State of)"): norm_name("Bolivia"),
    norm_name("Venezuela (Bolivarian Republic of)"): norm_name("Venezuela"),
    norm_name("Côte d'Ivoire"): norm_name("Cote dIvoire"),
    norm_name("Czechia"): norm_name("Czech Republic"),
}


def clean_numeric(series):
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan}),
        errors="coerce",
    )


def load_gdp_groups():
    """Read the World Bank WDI GDP-per-capita CSV: rows 1-4 contain metadata and row 5
    contains Country Name, Country Code, Indicator Name, Indicator Code and year columns
    (1960 ... 2025). Classify 2022 GDP per capita (current US$) using US$13,845: North
    >=13,845; South <13,845.
    """

    # The first four rows of the World Bank file are metadata.
    gdp = pd.read_csv(
        GDP_CSV,
        skiprows=4,
        encoding="utf-8-sig",
    )

    required = [
        "Country Name",
        "Indicator Code",
        str(GDP_YEAR),
    ]

    missing = [
        c for c in required
        if c not in gdp.columns
    ]

    if missing:
        raise ValueError(
            f"GDP CSV 缺少字段：{missing}\n"
            f"当前字段：{list(gdp.columns)}"
        )

    # Retain GDP per capita (current US$) only.
    # Filter the indicator explicitly in case the CSV contains additional indicators.
    if "Indicator Code" in gdp.columns:
        gdp = gdp[
            gdp["Indicator Code"]
            .astype(str)
            .str.strip()
            .eq("NY.GDP.PCAP.CD")
        ].copy()

    tmp = gdp[
        [
            "Country Name",
            str(GDP_YEAR),
        ]
    ].copy()

    tmp.columns = [
        "Country",
        "GDP",
    ]

    tmp["GDP"] = clean_numeric(
        tmp["GDP"]
    )

    # Regional aggregate rows have missing Country Name values.
    # Exclude these rows and countries without 2022 GDP data.
    tmp["Country"] = (
        tmp["Country"]
        .astype("string")
        .str.strip()
    )

    tmp = tmp[
        tmp["Country"].notna()
        & tmp["Country"].ne("")
        & tmp["GDP"].notna()
    ].copy()

    groups = {}
    values = {}

    for _, row in tmp.iterrows():
        key = norm_name(
            row["Country"]
        )

        key = COUNTRY_ALIASES.get(
            key,
            key,
        )

        value = float(
            row["GDP"]
        )

        group = (
            "North"
            if value >= GDP_THRESHOLD
            else "South"
        )

        groups[key] = group
        values[key] = value

    print(
        f"✅ GDP分组完成："
        f"{GDP_YEAR}年 GDP per capita，"
        f"阈值={GDP_THRESHOLD:,.0f} 美元；"
        f"有效国家={len(groups)}，"
        f"North={sum(v == 'North' for v in groups.values())}，"
        f"South={sum(v == 'South' for v in groups.values())}"
    )

    return groups, values


def get_ns_group(country, gdp_groups):
    key = norm_name(country)
    key = COUNTRY_ALIASES.get(key, key)
    return gdp_groups.get(key)


# ============================================================
# 3. Raster utilities
# ============================================================

def read(src, window=None):
    a = src.read(1, window=window, masked=True)
    return np.asarray(a.filled(np.nan), dtype=np.float64)


def check_alignment(paths):
    with rasterio.open(paths[0]) as r:
        ref = (r.width, r.height, r.crs, r.transform)

    for p in paths[1:]:
        with rasterio.open(p) as s:
            if (
                s.width != ref[0]
                or s.height != ref[1]
                or s.crs != ref[2]
                or not s.transform.almost_equals(ref[3])
            ):
                raise ValueError(f"栅格未对齐：{p}")

    print("✅ H/M/L、Composite 与 Population 已对齐")


def clip_limits():
    """Transform high-, medium- and low-intensity accessibility using log1p and clip at
    P0.1/P99.9; do not apply 0-1 normalization.
    """
    out = {}

    for name, path in TIFS.items():
        with rasterio.open(path) as s:
            scale = min(
                SAMPLE_SIZE / s.width,
                SAMPLE_SIZE / s.height,
                1.0,
            )

            a = s.read(
                1,
                out_shape=(
                    max(1, int(s.height * scale)),
                    max(1, int(s.width * scale)),
                ),
                masked=True,
                resampling=Resampling.nearest,
            )

        a = np.asarray(a.filled(np.nan), dtype=np.float64)

        x = np.log1p(
            a[
                np.isfinite(a)
                & (a >= 0)
            ]
        )

        lo, hi = np.quantile(x, [LOWER_Q, UPPER_Q])
        out[name] = (float(lo), float(hi))

        print(
            f"{name}: log1p clip = "
            f"{lo:.6f} ~ {hi:.6f}"
        )

    return out


def transform_hml(a, lo, hi):
    out = np.full(a.shape, np.nan, dtype=np.float64)

    m = (
        np.isfinite(a)
        & (a >= 0)
    )

    out[m] = np.clip(
        np.log1p(a[m]),
        lo,
        hi,
    )

    return out


def transform_composite(a):
    """Use the raw composite score without further transformation."""
    out = np.full(a.shape, np.nan, dtype=np.float64)

    m = np.isfinite(a)
    out[m] = a[m]

    return out


def parse(mask_path):
    p = mask_path.relative_to(MASK_ROOT).parts

    if len(p) < 4:
        return None, None, None

    region = REGION_RENAME.get(p[0], p[0])

    return region, p[1], p[-2]


def align_mask(mask_path, ref):
    with rasterio.open(mask_path) as s:
        b = s.bounds

        if s.crs != ref.crs:
            b = transform_bounds(
                s.crs,
                ref.crs,
                *b,
                densify_pts=21,
            )

        w = (
            from_bounds(*b, transform=ref.transform)
            .round_offsets()
            .round_lengths()
        )

        try:
            w = w.intersection(
                Window(
                    0,
                    0,
                    ref.width,
                    ref.height,
                )
            )
        except Exception:
            return None, None

        dst = np.full(
            (int(w.height), int(w.width)),
            255,
            dtype=np.uint8,
        )

        reproject(
            rasterio.band(s, 1),
            dst,
            src_transform=s.transform,
            src_crs=s.crs,
            src_nodata=s.nodata,
            dst_transform=window_transform(w, ref.transform),
            dst_crs=ref.crs,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )

        return w, dst


# ============================================================
# 4. Statistical accumulators
# ============================================================

def new_stat():
    return {
        "pop": 0.0,
        "ws": 0.0,
        "sum": 0.0,
        "n": 0,
    }


def add(st, x, p, m):
    if not np.any(m):
        return

    v = x[m]
    w = p[m]

    st["pop"] += float(w.sum())
    st["ws"] += float(np.sum(v * w))
    st["sum"] += float(v.sum())
    st["n"] += int(v.size)


# ============================================================
# 5. Collect data
# ============================================================

def collect():
    check_alignment([
        *TIFS.values(),
        COMPOSITE_TIF,
        POP_TIF,
    ])

    gdp_groups, gdp_values = load_gdp_groups()
    limits = clip_limits()

    masks = sorted(
        MASK_ROOT.rglob(MASK_NAME)
    )

    if not masks:
        raise RuntimeError(
            f"未找到 {MASK_NAME}"
        )

    country = defaultdict(new_stat)
    region = defaultdict(new_stat)

    # North / South:
    # key = (Group, Settlement, Metric)
    ns_stats = defaultdict(new_stat)

    seen = defaultdict(set)
    unmatched_countries = set()

    with rasterio.open(TIFS["High"]) as sh, \
         rasterio.open(TIFS["Medium"]) as sm, \
         rasterio.open(TIFS["Low"]) as sl, \
         rasterio.open(COMPOSITE_TIF) as sc, \
         rasterio.open(POP_TIF) as sp:

        srcs = {
            "High": sh,
            "Medium": sm,
            "Low": sl,
        }

        for i, mp in enumerate(masks, 1):

            rg, ct, city = parse(mp)

            if rg is None:
                continue

            ns_group = get_ns_group(
                ct,
                gdp_groups,
            )

            if ns_group is None:
                unmatched_countries.add(ct)

            if i == 1 or i % 100 == 0:
                print(
                    f"[{i}/{len(masks)}] "
                    f"{rg} | {ct} | {city} | "
                    f"{ns_group or 'GDP unmatched'}"
                )

            w, settle = align_mask(mp, sh)

            if w is None:
                continue

            arr = {
                k: transform_hml(
                    read(v, w),
                    *limits[k],
                )
                for k, v in srcs.items()
            }

            arr["Composite"] = transform_composite(
                read(sc, w)
            )

            pop = read(sp, w)

            # Jointly valid high-, medium- and low-intensity pixels.
            base_valid = (
                np.isfinite(arr["High"])
                & np.isfinite(arr["Medium"])
                & np.isfinite(arr["Low"])
                & np.isfinite(pop)
                & (pop > 0)
                & np.isin(
                    settle,
                    [1, 2, 3],
                )
            )

            if not np.any(base_valid):
                continue

            # Deduplicate pixels within each country.
            rows = np.arange(
                int(w.row_off),
                int(w.row_off + w.height),
            )

            cols = np.arange(
                int(w.col_off),
                int(w.col_off + w.width),
            )

            rr, cc = np.meshgrid(
                rows,
                cols,
                indexing="ij",
            )

            ids = (
                rr.astype(np.int64)
                * sh.width
                + cc.astype(np.int64)
            )

            keep = np.zeros(
                base_valid.size,
                dtype=bool,
            )

            used = seen[(rg, ct)]

            for idx in np.where(
                base_valid.ravel()
            )[0]:

                pid = int(
                    ids.ravel()[idx]
                )

                if pid not in used:
                    used.add(pid)
                    keep[idx] = True

            base_valid &= keep.reshape(
                base_valid.shape
            )

            for cls, stype in SETTLEMENTS.items():

                settlement_valid = (
                    base_valid
                    & (settle == cls)
                )

                # ---------------- H / M / L ----------------
                for metric in [
                    "High",
                    "Medium",
                    "Low",
                ]:

                    add(
                        country[(rg, ct, stype, metric)],
                        arr[metric],
                        pop,
                        settlement_valid,
                    )

                    add(
                        region[(rg, stype, metric)],
                        arr[metric],
                        pop,
                        settlement_valid,
                    )

                    add(
                        region[("Global", stype, metric)],
                        arr[metric],
                        pop,
                        settlement_valid,
                    )

                    if ns_group is not None:
                        add(
                            ns_stats[(ns_group, stype, metric)],
                            arr[metric],
                            pop,
                            settlement_valid,
                        )

                # ---------------- Composite ----------------
                composite_valid = (
                    settlement_valid
                    & np.isfinite(
                        arr["Composite"]
                    )
                )

                add(
                    country[(rg, ct, stype, "Composite")],
                    arr["Composite"],
                    pop,
                    composite_valid,
                )

                add(
                    region[(rg, stype, "Composite")],
                    arr["Composite"],
                    pop,
                    composite_valid,
                )

                add(
                    region[("Global", stype, "Composite")],
                    arr["Composite"],
                    pop,
                    composite_valid,
                )

                if ns_group is not None:
                    add(
                        ns_stats[(ns_group, stype, "Composite")],
                        arr["Composite"],
                        pop,
                        composite_valid,
                    )

    if unmatched_countries:
        print("\n⚠️ 以下国家未能匹配 GDP 表，因此不进入 North/South 统计：")
        for x in sorted(unmatched_countries):
            print("  -", x)

    return country, region, ns_stats


# ============================================================
# 6. Country and continent long-format tables
# ============================================================

def to_long(stats, level):
    rows = []

    if level == "country":

        groups = sorted(
            set(
                (r, c)
                for r, c, s, m in stats
            )
        )

        for r, c in groups:

            for metric in METRICS:

                tp = sum(
                    stats[(r, c, s, metric)]["pop"]
                    for s in SETTLEMENTS.values()
                )

                tw = sum(
                    stats[(r, c, s, metric)]["ws"]
                    for s in SETTLEMENTS.values()
                )

                for s in SETTLEMENTS.values():

                    st = stats[
                        (
                            r,
                            c,
                            s,
                            metric,
                        )
                    ]

                    p = st["pop"]
                    ws = st["ws"]

                    rows.append({
                        "Region": r,
                        "Country": c,
                        "Settlement_type": s,
                        "Metric": metric,
                        "Population": p,

                        "Population_share_within_country_pct":
                            p / tp * 100
                            if tp
                            else np.nan,

                        "Population_weighted_mean_accessibility":
                            ws / p
                            if p
                            else np.nan,

                        "Spatial_unweighted_mean_accessibility":
                            st["sum"] / st["n"]
                            if st["n"]
                            else np.nan,

                        "Contribution_to_country_mean":
                            ws / tp
                            if tp
                            else np.nan,

                        "Country_metric_population_weighted_mean":
                            tw / tp
                            if tp
                            else np.nan,
                    })

    else:

        groups = sorted(
            set(
                r
                for r, s, m
                in stats
            )
        )

        for r in groups:

            for metric in METRICS:

                tp = sum(
                    stats[(r, s, metric)]["pop"]
                    for s in SETTLEMENTS.values()
                )

                tw = sum(
                    stats[(r, s, metric)]["ws"]
                    for s in SETTLEMENTS.values()
                )

                for s in SETTLEMENTS.values():

                    st = stats[
                        (
                            r,
                            s,
                            metric,
                        )
                    ]

                    p = st["pop"]
                    ws = st["ws"]

                    rows.append({
                        "Region": r,
                        "Settlement_type": s,
                        "Metric": metric,
                        "Population": p,

                        "Population_share_within_region_pct":
                            p / tp * 100
                            if tp
                            else np.nan,

                        "Population_weighted_mean_accessibility":
                            ws / p
                            if p
                            else np.nan,

                        "Spatial_unweighted_mean_accessibility":
                            st["sum"] / st["n"]
                            if st["n"]
                            else np.nan,

                        "Contribution_to_region_mean":
                            ws / tp
                            if tp
                            else np.nan,

                        "Region_metric_population_weighted_mean":
                            tw / tp
                            if tp
                            else np.nan,
                    })

    return pd.DataFrame(rows)


def plot_table(region_long):

    c = region_long.pivot(
        index=["Region", "Metric"],
        columns="Settlement_type",
        values="Contribution_to_region_mean",
    )

    c.columns = [
        f"{x}_contribution"
        for x in c.columns
    ]

    m = region_long.pivot(
        index=["Region", "Metric"],
        columns="Settlement_type",
        values="Population_weighted_mean_accessibility",
    )

    m.columns = [
        f"{x}_mean"
        for x in m.columns
    ]

    out = (
        c.join(m)
        .reset_index()
    )

    out["Overall_population_weighted_mean"] = sum(
        out.get(
            f"{s}_contribution",
            0,
        )
        for s in [
            "Urban",
            "Suburban",
            "Rural",
        ]
    )

    out["Region"] = pd.Categorical(
        out["Region"],
        categories=REGION_ORDER,
        ordered=True,
    )

    out["Metric"] = pd.Categorical(
        out["Metric"],
        categories=METRICS,
        ordered=True,
    )

    return (
        out.sort_values(
            ["Region", "Metric"]
        )
        .reset_index(drop=True)
    )


# ============================================================
# 7. Global North and Global South summaries
# ============================================================

def safe_mean(st):
    return (
        st["ws"] / st["pop"]
        if st["pop"] > 0
        else np.nan
    )


def build_north_south_table(ns_stats):
    rows = []

    for metric in METRICS:

        row = {
            "Metric": metric,
            "GDP_year": GDP_YEAR,
            "GDP_threshold": GDP_THRESHOLD,
        }

        for group in ["North", "South"]:

            total_pop = sum(
                ns_stats[
                    (
                        group,
                        s,
                        metric,
                    )
                ]["pop"]
                for s in SETTLEMENTS.values()
            )

            total_ws = sum(
                ns_stats[
                    (
                        group,
                        s,
                        metric,
                    )
                ]["ws"]
                for s in SETTLEMENTS.values()
            )

            row[
                f"{group}_mean_accessibility"
            ] = (
                total_ws / total_pop
                if total_pop > 0
                else np.nan
            )

            row[
                f"{group}_population"
            ] = total_pop

            for settlement in [
                "Urban",
                "Suburban",
                "Rural",
            ]:
                st = ns_stats[
                    (
                        group,
                        settlement,
                        metric,
                    )
                ]

                row[
                    f"{group}_{settlement}_mean"
                ] = safe_mean(st)

                row[
                    f"{group}_{settlement}_population"
                ] = st["pop"]

        rows.append(row)

    out = pd.DataFrame(rows)

    # Add a formatted column for Table 1.
    out["Mean_accessibility_North_South"] = (
        out["North_mean_accessibility"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
        + "/"
        + out["South_mean_accessibility"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
    )

    out["North_urban_periurban_rural_mean"] = (
        out["North_Urban_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
        + "/"
        + out["North_Suburban_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
        + "/"
        + out["North_Rural_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
    )

    out["South_urban_periurban_rural_mean"] = (
        out["South_Urban_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
        + "/"
        + out["South_Suburban_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
        + "/"
        + out["South_Rural_mean"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
        )
    )

    return out


# ============================================================
# 8. Main workflow
# ============================================================

def main():

    for p in [
        *TIFS.values(),
        COMPOSITE_TIF,
        POP_TIF,
        GDP_CSV,
        MASK_ROOT,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    cstats, rstats, ns_stats = collect()

    c = to_long(
        cstats,
        "country",
    )

    r = to_long(
        rstats,
        "region",
    )

    p = plot_table(
        r
    )

    ns = build_north_south_table(
        ns_stats
    )

    c.to_csv(
        OUT_DIR
        / "country_settlement_accessibility_statistics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    r.to_csv(
        OUT_DIR
        / "region_settlement_accessibility_statistics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    p.to_csv(
        OUT_DIR
        / "region_accessibility_contribution_for_plot.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    ns.to_csv(
        OUT_DIR
        / "north_south_accessibility_statistics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    print("\n✅ 完成")
    print("✅ Central America 已并入 North America")
    print("✅ 已新增 Global")
    print("✅ 已加入 Composite raw score")
    print(
        f"✅ North/South：2022 GDP，阈值={GDP_THRESHOLD:,.0f}"
    )

    print(
        "\n===== North / South accessibility ====="
    )

    print(
        ns[[
            "Metric",
            "Mean_accessibility_North_South",
            "North_urban_periurban_rural_mean",
            "South_urban_periurban_rural_mean",
        ]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
