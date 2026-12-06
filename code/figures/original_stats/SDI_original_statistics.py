
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform

# ========================= 1. Paths =========================

ROOT = Path("/mnt/orico2/fyz_zrh/experience_new")

SDI_TIFS = {
    "High": ROOT / "result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_High_Intensity_Sports_accessibility.tif",
    "Medium": ROOT / "result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Medium_Intensity_Sports_accessibility.tif",
    "Low": ROOT / "result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Low_Intensity_Sports_accessibility.tif",
    "Composite": ROOT / "result/UrbanRural_Deviation_Index_Global/Regional_Composite_Analysis/Global_Composite_Deviation_Index_raw.tif",
}

POP_TIF = ROOT / "data/population_data/population_aligned_Global_accessibility.tif"
MASK_ROOT = ROOT / "result/Output_UrbanRural_Accessibility"

OUT_DIR = ROOT / "result/UrbanRural_Deviation_Index_Global/Global_Result"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "continent_settlement_sdi_statistics.csv"
OUT_SUMMARY = OUT_DIR / "continent_settlement_sdi_summary.csv"
OUT_THRESHOLD = OUT_DIR / "continent_population_sdi_thresholds.csv"

MASK_NAME = "UrbanRural_OTSU_High_Intensity_Sports_accessibility.tif"

SETTLEMENTS = {
    1: "Rural",
    2: "Suburban",
    3: "Urban",
}

METRICS = ["High", "Medium", "Low", "Composite"]
EPS = 1e-4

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


# ========================= 2. Helpers =========================

def read(src, window=None):
    a = src.read(1, window=window, masked=True)
    return np.asarray(a.filled(np.nan), dtype=np.float64)


def check_alignment(paths):
    with rasterio.open(paths[0]) as ref:
        base = (
            ref.width,
            ref.height,
            ref.crs,
            ref.transform,
        )

    for p in paths[1:]:
        with rasterio.open(p) as src:
            if (
                src.width != base[0]
                or src.height != base[1]
                or src.crs != base[2]
                or not src.transform.almost_equals(base[3])
            ):
                raise ValueError(f"栅格未对齐：{p}")

    print("✅ H/M/L/Composite SDI 与 Population 已对齐")


def parse(mask_path):
    p = mask_path.relative_to(MASK_ROOT).parts

    if len(p) < 4:
        return None, None, None

    region = REGION_RENAME.get(p[0], p[0])
    return region, p[1], p[-2]


def align_mask(mask_path, ref):
    with rasterio.open(mask_path) as src:
        b = src.bounds

        if src.crs != ref.crs:
            b = transform_bounds(
                src.crs,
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
                Window(0, 0, ref.width, ref.height)
            )
        except Exception:
            return None, None

        dst = np.full(
            (int(w.height), int(w.width)),
            255,
            dtype=np.uint8,
        )

        reproject(
            rasterio.band(src, 1),
            dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=window_transform(w, ref.transform),
            dst_crs=ref.crs,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )

        return w, dst


def new_stat():
    return {
        "pop": 0.0,
        "sum_wx": 0.0,
        "sum_wx2": 0.0,
        "sum_wlog": 0.0,
        "sum_wlog2": 0.0,
        "pop_lt_05": 0.0,
        "pop_lt_1": 0.0,
        "pop_gt_1": 0.0,
        "pop_gt_12": 0.0,
        "n": 0,
    }


def add(st, x, p, m):
    if not np.any(m):
        return

    v = x[m].astype(np.float64)
    w = p[m].astype(np.float64)
    lv = np.log(np.maximum(v, EPS))

    st["pop"] += float(w.sum())
    st["sum_wx"] += float(np.sum(w * v))
    st["sum_wx2"] += float(np.sum(w * v * v))
    st["sum_wlog"] += float(np.sum(w * lv))
    st["sum_wlog2"] += float(np.sum(w * lv * lv))
    st["pop_lt_05"] += float(w[v < 0.5].sum())
    st["pop_lt_1"] += float(w[v < 1.0].sum())
    st["pop_gt_1"] += float(w[v > 1.0].sum())
    st["pop_gt_12"] += float(w[v > 1.2].sum())
    st["n"] += int(v.size)


# ========================= 3. Main statistics =========================

def main():
    required = [
        *SDI_TIFS.values(),
        POP_TIF,
        MASK_ROOT,
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    check_alignment([
        *SDI_TIFS.values(),
        POP_TIF,
    ])

    masks = sorted(
        MASK_ROOT.rglob(MASK_NAME)
    )

    if not masks:
        raise RuntimeError(
            f"未找到 {MASK_NAME}"
        )

    stats = defaultdict(new_stat)
    seen = defaultdict(set)

    with rasterio.open(SDI_TIFS["High"]) as sh, \
         rasterio.open(SDI_TIFS["Medium"]) as sm, \
         rasterio.open(SDI_TIFS["Low"]) as sl, \
         rasterio.open(SDI_TIFS["Composite"]) as sc, \
         rasterio.open(POP_TIF) as sp:

        srcs = {
            "High": sh,
            "Medium": sm,
            "Low": sl,
            "Composite": sc,
        }

        for i, mp in enumerate(masks, 1):
            region, country, city = parse(mp)

            if region is None:
                continue

            if i == 1 or i % 100 == 0:
                print(
                    f"[{i}/{len(masks)}] "
                    f"{region} | {country} | {city}"
                )

            w, settlement = align_mask(
                mp,
                sh,
            )

            if w is None:
                continue

            arr = {
                k: read(v, w)
                for k, v in srcs.items()
            }

            pop = read(
                sp,
                w,
            )

            valid = (
                np.isfinite(arr["High"])
                & (arr["High"] >= 0)
                & np.isfinite(arr["Medium"])
                & (arr["Medium"] >= 0)
                & np.isfinite(arr["Low"])
                & (arr["Low"] >= 0)
                & np.isfinite(arr["Composite"])
                & (arr["Composite"] >= 0)
                & np.isfinite(pop)
                & (pop > 0)
                & np.isin(
                    settlement,
                    [1, 2, 3],
                )
            )

            if not np.any(valid):
                continue

            # Deduplicate within each country.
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
                valid.size,
                dtype=bool,
            )

            used = seen[
                (region, country)
            ]

            for idx in np.where(
                valid.ravel()
            )[0]:

                pid = int(
                    ids.ravel()[idx]
                )

                if pid not in used:
                    used.add(pid)
                    keep[idx] = True

            valid &= keep.reshape(
                valid.shape
            )

            # Accumulate continental and global statistics together.
            for cls, stype in SETTLEMENTS.items():
                m = (
                    valid
                    & (settlement == cls)
                )

                for metric in METRICS:
                    add(
                        stats[
                            (
                                region,
                                stype,
                                metric,
                            )
                        ],
                        arr[metric],
                        pop,
                        m,
                    )

                    add(
                        stats[
                            (
                                "Global",
                                stype,
                                metric,
                            )
                        ],
                        arr[metric],
                        pop,
                        m,
                    )

    # =========================
    # 4. Continent by settlement type by activity intensity
    # =========================

    rows = []

    for (
        region,
        stype,
        metric,
    ), st in stats.items():

        p = st["pop"]

        if p <= 0:
            continue

        mean = (
            st["sum_wx"]
            / p
        )

        var = max(
            st["sum_wx2"] / p
            - mean * mean,
            0.0,
        )

        log_mean = (
            st["sum_wlog"]
            / p
        )

        log_var = max(
            st["sum_wlog2"] / p
            - log_mean * log_mean,
            0.0,
        )

        rows.append({
            "Region": region,
            "Settlement_type": stype,
            "Metric": metric,

            "Population": p,

            "Population_weighted_mean_SDI":
                mean,

            "Population_weighted_SD_SDI":
                np.sqrt(var),

            "Population_weighted_log_SD":
                np.sqrt(log_var),

            "Population_SDI_lt_0.5":
                st["pop_lt_05"],

            "Population_share_SDI_lt_0.5_pct":
                st["pop_lt_05"]
                / p
                * 100,

            "Population_SDI_lt_1.0":
                st["pop_lt_1"],

            "Population_share_SDI_lt_1.0_pct":
                st["pop_lt_1"]
                / p
                * 100,

            "Population_SDI_gt_1.0":
                st["pop_gt_1"],

            "Population_share_SDI_gt_1.0_pct":
                st["pop_gt_1"]
                / p
                * 100,

            "Population_SDI_gt_1.2":
                st["pop_gt_12"],

            "Population_share_SDI_gt_1.2_pct":
                st["pop_gt_12"]
                / p
                * 100,

            "Valid_pixel_count":
                st["n"],
        })

    df = pd.DataFrame(
        rows
    )

    df["Region"] = pd.Categorical(
        df["Region"],
        categories=REGION_ORDER,
        ordered=True,
    )

    df["Settlement_type"] = pd.Categorical(
        df["Settlement_type"],
        categories=[
            "Urban",
            "Suburban",
            "Rural",
        ],
        ordered=True,
    )

    df["Metric"] = pd.Categorical(
        df["Metric"],
        categories=METRICS,
        ordered=True,
    )

    df = (
        df.sort_values(
            [
                "Region",
                "Settlement_type",
                "Metric",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    df.to_csv(
        OUT_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    # =========================
    # 5. Summarize by settlement type.
    # =========================

    summary = (
        df.groupby(
            [
                "Region",
                "Settlement_type",
            ],
            observed=True,
            as_index=False,
        )
        .agg({
            "Population_weighted_mean_SDI":
                "mean",

            "Population_weighted_log_SD":
                "mean",

            "Population_share_SDI_lt_0.5_pct":
                "mean",

            "Population_share_SDI_lt_1.0_pct":
                "mean",

            "Population_share_SDI_gt_1.2_pct":
                "mean",
        })
    )

    summary.to_csv(
        OUT_SUMMARY,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    # =========================
    # 6. Population-based SDI threshold statistics by continent and globally
    # =========================

    threshold_rows = []

    for region in REGION_ORDER:
        for metric in METRICS:

            total_pop = 0.0
            pop_lt_05 = 0.0
            pop_lt_1 = 0.0
            pop_gt_12 = 0.0

            for stype in SETTLEMENTS.values():
                st = stats[
                    (
                        region,
                        stype,
                        metric,
                    )
                ]

                total_pop += (
                    st["pop"]
                )

                pop_lt_05 += (
                    st["pop_lt_05"]
                )

                pop_lt_1 += (
                    st["pop_lt_1"]
                )

                pop_gt_12 += (
                    st["pop_gt_12"]
                )

            if total_pop <= 0:
                continue

            threshold_rows.append({
                "Region":
                    region,

                "Metric":
                    metric,

                "Total_population":
                    total_pop,

                "Population_SDI_lt_0.5":
                    pop_lt_05,

                "Population_share_SDI_lt_0.5_pct":
                    pop_lt_05
                    / total_pop
                    * 100,

                "Population_SDI_lt_1.0":
                    pop_lt_1,

                "Population_share_SDI_lt_1.0_pct":
                    pop_lt_1
                    / total_pop
                    * 100,

                "Population_SDI_gt_1.2":
                    pop_gt_12,

                "Population_share_SDI_gt_1.2_pct":
                    pop_gt_12
                    / total_pop
                    * 100,
            })

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    threshold_df["Region"] = pd.Categorical(
        threshold_df["Region"],
        categories=REGION_ORDER,
        ordered=True,
    )

    threshold_df["Metric"] = pd.Categorical(
        threshold_df["Metric"],
        categories=METRICS,
        ordered=True,
    )

    threshold_df = (
        threshold_df.sort_values(
            [
                "Region",
                "Metric",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    threshold_df.to_csv(
        OUT_THRESHOLD,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    print("\n✅ 完成并覆盖：")
    print(OUT_CSV)
    print(OUT_SUMMARY)
    print(OUT_THRESHOLD)

    print(
        "\n✅ 已加入 Composite SDI："
        "Global_Composite_Deviation_Index_raw.tif"
    )

    print(
        "✅ Central America "
        "已并入 North America"
    )

    print(
        "✅ 已新增 Global "
        "（直接由全部有效像元汇总）"
    )

    print(
        "\n===== 大洲 / Global 人口 SDI 阈值统计 ====="
    )

    print(
        threshold_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
