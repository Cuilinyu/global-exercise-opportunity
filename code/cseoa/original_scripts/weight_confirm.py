
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window


# ============================================================
# 1. Path configuration
# ============================================================

# ------------------------------------------------------------
# 1.1 Accessibility rasters
# ------------------------------------------------------------

ACCESS_HIGH = Path(
    repository_path('inputs/raw/result/distribution_map_corrected/global_no_grass_high_intensity_1km_gray_float32.tif')
)

ACCESS_MEDIUM = Path(
    repository_path('inputs/raw/result/distribution_map_corrected/global_no_grass_medium_intensity_1km_gray_float32.tif')
)

ACCESS_LOW = Path(
    repository_path('inputs/raw/result/distribution_map_corrected/global_no_grass_low_intensity_1km_gray_float32.tif')
)


# ------------------------------------------------------------
# 1.2 SDI rasters
# ------------------------------------------------------------

SDI_HIGH = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_High_Intensity_Sports_accessibility.tif')
)

SDI_MEDIUM = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Medium_Intensity_Sports_accessibility.tif')
)

SDI_LOW = Path(
    repository_path('inputs/raw/result/UrbanRural_Deviation_Index_Global/Global_Result/Global_Deviation_Low_Intensity_Sports_accessibility.tif')
)


# ------------------------------------------------------------
# 1.3 Original global population-count raster
# ------------------------------------------------------------
# Configure the downloaded global 1-km population-count raster.
# Use population counts, not population density.

POPULATION_RAW = Path(
    repository_path('inputs/raw/data/population_data/global_pop_2022_CN_1km_R2025A_UA_v1.tif')
)


# ------------------------------------------------------------
# 1.4 Automatically generated aligned population rasters
# ------------------------------------------------------------
# These files are generated automatically and need not exist beforehand.

POP_ALIGNED_ACCESS = Path(
    repository_path('inputs/raw/data/population_data/population_aligned_accessibility.tif')
)

POP_ALIGNED_SDI = Path(
    repository_path('inputs/raw/data/population_data/population_aligned_sdi.tif')
)


# ------------------------------------------------------------
# 1.5 Output paths
# ------------------------------------------------------------

OUTPUT_DIR = Path(
    repository_path('inputs/raw/result/composite_weights')
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "population_weighted_PCA_weights.csv"
)


# ============================================================
# 2. Parameters
# ============================================================

# Block size.
BLOCK_SIZE = 1024

# Quantiles for robust clipping.
# Limit extreme-tail influence on PCA without removing pixels.
LOWER_QUANTILE = 0.001
UPPER_QUANTILE = 0.999

# Maximum random sample size for global quantile estimation.
MAX_SAMPLE_SIZE = 2_000_000

# Random seed for reproducibility.
RANDOM_SEED = 42

# Reprojection thread count.
REPROJECT_THREADS = 4


# ============================================================
# 3. File and raster checks
# ============================================================

def check_file_exists(path, name):
    'Check whether a file exists.'

    if not path.exists():
        raise FileNotFoundError(
            f"{name}不存在：\n{path}"
        )


def check_all_input_files():
    'Check all input files.'

    files = {
        "高强度可达性栅格": ACCESS_HIGH,
        "中强度可达性栅格": ACCESS_MEDIUM,
        "低强度可达性栅格": ACCESS_LOW,
        "高强度SDI栅格": SDI_HIGH,
        "中强度SDI栅格": SDI_MEDIUM,
        "低强度SDI栅格": SDI_LOW,
        "全球人口栅格": POPULATION_RAW,
    }

    for name, path in files.items():
        check_file_exists(path, name)

    print("所有输入文件均存在。")


def rasters_are_aligned(path_1, path_2):
    'Check whether two rasters have identical dimensions, CRS and affine transforms.'

    with rasterio.open(path_1) as src1:
        with rasterio.open(path_2) as src2:

            return (
                src1.width == src2.width
                and src1.height == src2.height
                and src1.crs == src2.crs
                and src1.transform.almost_equals(
                    src2.transform
                )
            )


def print_raster_info(path, name):
    'Print raster metadata for inspection.'

    with rasterio.open(path) as src:

        print("\n" + "-" * 70)
        print(name)
        print("-" * 70)
        print(f"路径：{path}")
        print(f"宽度：{src.width}")
        print(f"高度：{src.height}")
        print(f"CRS：{src.crs}")
        print(f"分辨率：{src.res}")
        print(f"范围：{src.bounds}")
        print(f"NoData：{src.nodata}")
        print(f"数据类型：{src.dtypes[0]}")
        print(f"Transform：{src.transform}")


def check_group_alignment(raster_paths, group_name):
    'Check alignment of high-, medium- and low-intensity rasters within a group.'

    reference_path = raster_paths[0]

    with rasterio.open(reference_path) as ref:

        ref_width = ref.width
        ref_height = ref.height
        ref_crs = ref.crs
        ref_transform = ref.transform

    for path in raster_paths[1:]:

        with rasterio.open(path) as src:

            same_shape = (
                src.width == ref_width
                and src.height == ref_height
            )

            same_crs = src.crs == ref_crs

            same_transform = (
                src.transform.almost_equals(
                    ref_transform
                )
            )

            if not (
                same_shape
                and same_crs
                and same_transform
            ):
                raise ValueError(
                    f"\n{group_name}的高、中、低强度栅格"
                    f"没有完全对齐：\n"
                    f"基准栅格：{reference_path}\n"
                    f"不一致栅格：{path}\n"
                    f"尺寸一致：{same_shape}\n"
                    f"CRS一致：{same_crs}\n"
                    f"Transform一致：{same_transform}"
                )

    print(
        f"{group_name}高、中、低三个强度栅格网格一致。"
    )


# ============================================================
# 4. Align population rasters
# ============================================================

def align_population_raster(
    population_path,
    reference_path,
    output_path,
):
    'Align global population counts to the reference raster using sum resampling. Return\n    the source path if grids already match; otherwise create an aligned raster.\n    '

    if rasters_are_aligned(
        population_path,
        reference_path,
    ):
        print(
            f"\n人口栅格已经与参考栅格对齐：\n"
            f"{reference_path}"
        )

        return population_path

    print(
        f"\n人口栅格未与参考栅格对齐，"
        f"开始重投影：\n{reference_path}"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rasterio.open(reference_path) as ref:
        with rasterio.open(population_path) as pop_src:

            profile = ref.profile.copy()

            profile.update(
                driver="GTiff",
                dtype="float32",
                count=1,
                nodata=0.0,
                compress="deflate",
                predictor=3,
                tiled=True,
                BIGTIFF="YES",
            )

            with rasterio.open(
                output_path,
                "w",
                **profile,
            ) as dst:

                reproject(
                    source=rasterio.band(
                        pop_src,
                        1,
                    ),
                    destination=rasterio.band(
                        dst,
                        1,
                    ),
                    src_transform=pop_src.transform,
                    src_crs=pop_src.crs,
                    src_nodata=pop_src.nodata,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    dst_nodata=0.0,
                    resampling=Resampling.sum,
                    num_threads=REPROJECT_THREADS,
                )

    if not rasters_are_aligned(
        output_path,
        reference_path,
    ):
        raise RuntimeError(
            f"人口栅格对齐失败：\n{output_path}"
        )

    print(f"人口栅格已保存：{output_path}")

    return output_path


# ============================================================
# 5. Iterate over blocks
# ============================================================

def iter_windows(
    width,
    height,
    block_size=1024,
):
    'Iterate over large global rasters in blocks.'

    for row_off in range(
        0,
        height,
        block_size,
    ):

        window_height = min(
            block_size,
            height - row_off,
        )

        for col_off in range(
            0,
            width,
            block_size,
        ):

            window_width = min(
                block_size,
                width - col_off,
            )

            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=window_width,
                height=window_height,
            )


# ============================================================
# 6. Read jointly valid pixels
# ============================================================

def read_common_pixels(
    indicator_sources,
    population_source,
    window,
):
    'Read the three intensity indicators and population weights; retain jointly valid\n    pixels with positive population.\n    '

    arrays = []
    common_valid = None

    for src in indicator_sources:

        masked_data = src.read(
            1,
            window=window,
            masked=True,
        )

        array = np.asarray(
            masked_data.filled(np.nan),
            dtype=np.float64,
        )

        valid = (
            np.isfinite(array)
            & (~np.ma.getmaskarray(masked_data))
        )

        if (
            src.nodata is not None
            and np.isfinite(src.nodata)
        ):
            valid &= array != src.nodata

        if common_valid is None:
            common_valid = valid
        else:
            common_valid &= valid

        arrays.append(array)

    pop_masked = population_source.read(
        1,
        window=window,
        masked=True,
    )

    population = np.asarray(
        pop_masked.filled(np.nan),
        dtype=np.float64,
    )

    pop_valid = (
        np.isfinite(population)
        & (~np.ma.getmaskarray(pop_masked))
        & (population > 0)
    )

    if (
        population_source.nodata is not None
        and np.isfinite(
            population_source.nodata
        )
    ):
        pop_valid &= (
            population
            != population_source.nodata
        )

    common_valid &= pop_valid

    if not np.any(common_valid):
        return None, None

    X = np.column_stack(
        [
            array[common_valid]
            for array in arrays
        ]
    )

    population_weights = population[
        common_valid
    ]

    return X, population_weights


# ============================================================
# 7. Transform indicators
# ============================================================

def transform_indicator(
    X,
    indicator_type,
):
    'Transform accessibility as ln(1 + accessibility) and SDI as ln(SDI). SDI is pixel\n    accessibility divided by the national mean for the same settlement type. SDI = 1\n    maps to 0; values above/below 1 map to positive/negative values.\n    '

    X = X.astype(
        np.float64,
        copy=True,
    )

    if indicator_type == "accessibility":

        # Accessibility must be non-negative.
        X[X < 0] = np.nan

        return np.log1p(X)

    if indicator_type == "sdi":

        # SDI must be strictly positive before log transformation.
        X[X <= 0] = np.nan

        return np.log(X)

    raise ValueError(
        "indicator_type必须为："
        "'accessibility' 或 'sdi'"
    )


# ============================================================
# 8. Estimate global clipping quantiles by random sampling
# ============================================================

def estimate_clip_limits(
    raster_paths,
    population_path,
    indicator_type,
):
    'Estimate intensity-specific clipping bounds from a random sample of populated\n    pixels. Quantiles define clipping bounds only; PCA moments and correlations use all\n    valid pixels.\n    '

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    samples = []
    collected_count = 0

    indicator_sources = [
        rasterio.open(path)
        for path in raster_paths
    ]

    population_source = rasterio.open(
        population_path
    )

    try:
        width = indicator_sources[0].width
        height = indicator_sources[0].height

        total_grid_pixels = width * height

        sample_probability = min(
            1.0,
            MAX_SAMPLE_SIZE
            / max(total_grid_pixels, 1),
        )

        for window in iter_windows(
            width,
            height,
            BLOCK_SIZE,
        ):

            X, population = read_common_pixels(
                indicator_sources,
                population_source,
                window,
            )

            if X is None:
                continue

            X = transform_indicator(
                X,
                indicator_type,
            )

            valid = (
                np.all(
                    np.isfinite(X),
                    axis=1,
                )
                & np.isfinite(population)
                & (population > 0)
            )

            if not np.any(valid):
                continue

            X = X[valid]

            selected = (
                rng.random(len(X))
                < sample_probability
            )

            if np.any(selected):

                selected_values = X[selected]

                samples.append(
                    selected_values
                )

                collected_count += len(
                    selected_values
                )

            if (
                collected_count
                >= MAX_SAMPLE_SIZE * 1.2
            ):
                break

    finally:

        for src in indicator_sources:
            src.close()

        population_source.close()

    if not samples:
        raise ValueError(
            "未找到可用于计算分位数的有效像元。"
        )

    sample = np.vstack(samples)

    if len(sample) > MAX_SAMPLE_SIZE:

        selected_index = rng.choice(
            len(sample),
            size=MAX_SAMPLE_SIZE,
            replace=False,
        )

        sample = sample[selected_index]

    lower = np.quantile(
        sample,
        LOWER_QUANTILE,
        axis=0,
    )

    upper = np.quantile(
        sample,
        UPPER_QUANTILE,
        axis=0,
    )

    if np.any(upper <= lower):
        raise ValueError(
            "某个指标的稳健上下限无效。"
        )

    print("\n稳健截断范围：")

    for name, low, high in zip(
        ["High", "Medium", "Low"],
        lower,
        upper,
    ):
        print(
            f"{name:>6s}: "
            f"{low:.8f} ～ {high:.8f}"
        )

    return lower, upper


# ============================================================
# 9. Global population-weighted PCA
# ============================================================

def fit_population_weighted_pca(
    raster_paths,
    population_path,
    indicator_type,
):
    'Fit global population-weighted PCA: transform and clip indicators, calculate\n    weighted means and standard deviations, standardize variables, form the weighted\n    correlation matrix, and normalize absolute PC1 loadings as weights.\n    '

    group_name = (
        "可达性"
        if indicator_type == "accessibility"
        else "SDI"
    )

    check_group_alignment(
        raster_paths,
        group_name,
    )

    if not rasters_are_aligned(
        raster_paths[0],
        population_path,
    ):
        raise ValueError(
            f"{group_name}对应的人口栅格"
            f"没有正确对齐。"
        )

    lower, upper = estimate_clip_limits(
        raster_paths=raster_paths,
        population_path=population_path,
        indicator_type=indicator_type,
    )

    indicator_sources = [
        rasterio.open(path)
        for path in raster_paths
    ]

    population_source = rasterio.open(
        population_path
    )

    width = indicator_sources[0].width
    height = indicator_sources[0].height

    total_population = 0.0

    weighted_sum = np.zeros(
        3,
        dtype=np.float64,
    )

    weighted_square_sum = np.zeros(
        3,
        dtype=np.float64,
    )

    valid_pixel_count = 0

    try:
        # ====================================================
        # First pass.
        # Calculate population-weighted means and standard deviations.
        # ====================================================

        for window in iter_windows(
            width,
            height,
            BLOCK_SIZE,
        ):

            X, population = read_common_pixels(
                indicator_sources,
                population_source,
                window,
            )

            if X is None:
                continue

            X = transform_indicator(
                X,
                indicator_type,
            )

            valid = (
                np.all(
                    np.isfinite(X),
                    axis=1,
                )
                & np.isfinite(population)
                & (population > 0)
            )

            if not np.any(valid):
                continue

            X = X[valid]
            population = population[valid]

            # Clip extreme values without removing pixels.
            X = np.clip(
                X,
                lower,
                upper,
            )

            block_population = (
                population.sum()
            )

            total_population += (
                block_population
            )

            weighted_sum += np.sum(
                X * population[:, None],
                axis=0,
            )

            weighted_square_sum += np.sum(
                X ** 2
                * population[:, None],
                axis=0,
            )

            valid_pixel_count += len(X)

        if total_population <= 0:
            raise ValueError(
                "有效人口权重总和为0。"
            )

        weighted_mean = (
            weighted_sum
            / total_population
        )

        weighted_variance = (
            weighted_square_sum
            / total_population
            - weighted_mean ** 2
        )

        # Guard against small negative values from floating-point error.
        weighted_variance = np.maximum(
            weighted_variance,
            0.0,
        )

        weighted_std = np.sqrt(
            weighted_variance
        )

        if np.any(weighted_std <= 0):
            raise ValueError(
                "某一个强度指标标准差为0，"
                "无法执行PCA。"
            )

        # ====================================================
        # Second pass.
        # Calculate the population-weighted correlation matrix of standardized variables.
        # ====================================================

        covariance_sum = np.zeros(
            (3, 3),
            dtype=np.float64,
        )

        for window in iter_windows(
            width,
            height,
            BLOCK_SIZE,
        ):

            X, population = read_common_pixels(
                indicator_sources,
                population_source,
                window,
            )

            if X is None:
                continue

            X = transform_indicator(
                X,
                indicator_type,
            )

            valid = (
                np.all(
                    np.isfinite(X),
                    axis=1,
                )
                & np.isfinite(population)
                & (population > 0)
            )

            if not np.any(valid):
                continue

            X = X[valid]
            population = population[valid]

            X = np.clip(
                X,
                lower,
                upper,
            )

            Z = (
                X - weighted_mean
            ) / weighted_std

            covariance_sum += (
                Z.T
                @ (
                    Z
                    * population[:, None]
                )
            )

        correlation_matrix = (
            covariance_sum
            / total_population
        )

    finally:

        for src in indicator_sources:
            src.close()

        population_source.close()

    # Enforce matrix symmetry.
    correlation_matrix = (
        correlation_matrix
        + correlation_matrix.T
    ) / 2.0

    # PCA eigendecomposition.
    eigenvalues, eigenvectors = (
        np.linalg.eigh(
            correlation_matrix
        )
    )

    # Sort in descending order.
    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # First principal component loadings.
    pc1_loadings = (
        eigenvectors[:, 0]
    )

    # The sign of a PCA component is arbitrary.
    # Orient the component so that the sum of its loadings is positive.
    if pc1_loadings.sum() < 0:
        pc1_loadings *= -1

    # Normalize absolute loadings to obtain weights.
    pca_weights = (
        np.abs(pc1_loadings)
        / np.abs(pc1_loadings).sum()
    )

    explained_variance_ratio = (
        eigenvalues
        / eigenvalues.sum()
    )

    return {
        "indicator_type":
            indicator_type,

        "weights":
            pca_weights,

        "pc1_loadings":
            pc1_loadings,

        "eigenvalues":
            eigenvalues,

        "explained_variance_ratio":
            explained_variance_ratio,

        "correlation_matrix":
            correlation_matrix,

        "weighted_mean":
            weighted_mean,

        "weighted_std":
            weighted_std,

        "clip_lower":
            lower,

        "clip_upper":
            upper,

        "valid_pixel_count":
            valid_pixel_count,

        "total_population":
            total_population,
    }


# ============================================================
# 10. Print results
# ============================================================

def print_pca_result(
    title,
    result,
):
    'Print PCA weights and diagnostics.'

    names = [
        "High",
        "Medium",
        "Low",
    ]

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"共同有效人口像元数："
        f"{result['valid_pixel_count']:,}"
    )

    print(
        f"有效人口权重总和："
        f"{result['total_population']:,.0f}"
    )

    print(
        f"第一主成分解释率："
        f"{result['explained_variance_ratio'][0] * 100:.2f}%"
    )

    print("\n人口加权均值：")

    for name, value in zip(
        names,
        result["weighted_mean"],
    ):
        print(
            f"{name:>6s}: {value:.8f}"
        )

    print("\n人口加权标准差：")

    for name, value in zip(
        names,
        result["weighted_std"],
    ):
        print(
            f"{name:>6s}: {value:.8f}"
        )

    print("\nPC1载荷：")

    for name, value in zip(
        names,
        result["pc1_loadings"],
    ):
        print(
            f"{name:>6s}: {value:.6f}"
        )

    print("\n归一化权重：")

    for name, value in zip(
        names,
        result["weights"],
    ):
        print(
            f"{name:>6s}: {value:.6f}"
        )

    print("\n人口加权相关矩阵：")

    print(
        np.array2string(
            result[
                "correlation_matrix"
            ],
            precision=4,
            suppress_small=True,
        )
    )

    weight_high = result["weights"][0]
    weight_medium = result["weights"][1]
    weight_low = result["weights"][2]

    print("\n综合指数权重表达式：")

    print(
        f"Composite = "
        f"{weight_high:.6f} × High + "
        f"{weight_medium:.6f} × Medium + "
        f"{weight_low:.6f} × Low"
    )


# ============================================================
# 11. Save results
# ============================================================

def save_results(
    accessibility_result,
    sdi_result,
    output_csv,
):
    'Save accessibility and SDI weights.'

    intensity_names = [
        "High",
        "Medium",
        "Low",
    ]

    result_table = pd.DataFrame(
        {
            "Intensity":
                intensity_names,

            "Accessibility_PC1_loading":
                accessibility_result[
                    "pc1_loadings"
                ],

            "Accessibility_weight":
                accessibility_result[
                    "weights"
                ],

            "SDI_PC1_loading":
                sdi_result[
                    "pc1_loadings"
                ],

            "SDI_weight":
                sdi_result[
                    "weights"
                ],
        }
    )

    result_table[
        "Accessibility_PC1_explained_percent"
    ] = (
        accessibility_result[
            "explained_variance_ratio"
        ][0] * 100
    )

    result_table[
        "SDI_PC1_explained_percent"
    ] = (
        sdi_result[
            "explained_variance_ratio"
        ][0] * 100
    )

    result_table[
        "Accessibility_valid_pixels"
    ] = accessibility_result[
        "valid_pixel_count"
    ]

    result_table[
        "SDI_valid_pixels"
    ] = sdi_result[
        "valid_pixel_count"
    ]

    result_table[
        "Accessibility_effective_population"
    ] = accessibility_result[
        "total_population"
    ]

    result_table[
        "SDI_effective_population"
    ] = sdi_result[
        "total_population"
    ]

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_table.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 70)
    print("最终权重结果")
    print("=" * 70)

    print(
        result_table.round(6).to_string(
            index=False
        )
    )

    print(
        f"\nCSV结果已保存：\n{output_csv}"
    )


# ============================================================
# 12. Main workflow
# ============================================================

def main():

    print("\n开始计算全球人口加权PCA权重……")

    # --------------------------------------------------------
    # Step 1: check input files.
    # --------------------------------------------------------

    check_all_input_files()


    # --------------------------------------------------------
    # Step 2: check grid alignment within each indicator group.
    # --------------------------------------------------------

    accessibility_paths = [
        ACCESS_HIGH,
        ACCESS_MEDIUM,
        ACCESS_LOW,
    ]

    sdi_paths = [
        SDI_HIGH,
        SDI_MEDIUM,
        SDI_LOW,
    ]

    check_group_alignment(
        accessibility_paths,
        "可达性",
    )

    check_group_alignment(
        sdi_paths,
        "SDI",
    )


    # --------------------------------------------------------
    # Step 3: align population to each reference grid.
    # --------------------------------------------------------

    population_access = (
        align_population_raster(
            population_path=POPULATION_RAW,
            reference_path=ACCESS_HIGH,
            output_path=POP_ALIGNED_ACCESS,
        )
    )

    population_sdi = (
        align_population_raster(
            population_path=POPULATION_RAW,
            reference_path=SDI_HIGH,
            output_path=POP_ALIGNED_SDI,
        )
    )


    # --------------------------------------------------------
    # Step 4: optionally print grid metadata.
    # --------------------------------------------------------

    print_raster_info(
        ACCESS_HIGH,
        "可达性参考栅格",
    )

    print_raster_info(
        population_access,
        "可达性对应人口栅格",
    )

    print_raster_info(
        SDI_HIGH,
        "SDI参考栅格",
    )

    print_raster_info(
        population_sdi,
        "SDI对应人口栅格",
    )


    # --------------------------------------------------------
    # Step 5: population-weighted PCA for accessibility.
    # --------------------------------------------------------

    accessibility_result = (
        fit_population_weighted_pca(
            raster_paths=
                accessibility_paths,

            population_path=
                population_access,

            indicator_type=
                "accessibility",
        )
    )

    print_pca_result(
        title=
            "全球可达性人口加权PCA",

        result=
            accessibility_result,
    )


    # --------------------------------------------------------
    # Step 6: population-weighted PCA for SDI.
    # --------------------------------------------------------

    sdi_result = (
        fit_population_weighted_pca(
            raster_paths=
                sdi_paths,

            population_path=
                population_sdi,

            indicator_type=
                "sdi",
        )
    )

    print_pca_result(
        title=
            "全球SDI人口加权PCA",

        result=
            sdi_result,
    )


    # --------------------------------------------------------
    # Step 7: save results.
    # --------------------------------------------------------

    save_results(
        accessibility_result=
            accessibility_result,

        sdi_result=
            sdi_result,

        output_csv=
            OUTPUT_CSV,
    )

    print("\n全部计算完成。")


if __name__ == "__main__":
    main()