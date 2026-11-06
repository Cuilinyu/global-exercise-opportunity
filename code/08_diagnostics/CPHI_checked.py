# -*- coding: utf-8 -*-

"""Audit CPHI samples using Development-PC1 = PCA[log(GDP), Urbanization, Motorization].
Read existing arithmetic and distance-to-ideal CPHI values. Construct Health_complete,
Validation_complete and Formal_GAM_complete samples. Compare CPHI associations with life
expectancy, inactivity, obesity, HALE and premature NCD mortality using Pearson r and
Spearman rho. Assess whether the formal GAM complete-case sample changes the CPHI
correlation structure.
"""


import os
import re
import numpy as np
import pandas as pd

from difflib import SequenceMatcher
from scipy.stats import pearsonr, spearmanr


# =============================================================================
# 0. Paths
# =============================================================================

CPHI_FILE = (
    r"D:\科研小组\数据\数据来源\Composite_Health_Index"
    r"\01_composite_health_indices_by_country.csv"
)

HALE_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\Healthy life expectancy (HALE) data.csv"
)

NCD_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\Dying between the exact ages 30 and 70 years from cardiovascular diseases, "
    r"cancer, diabetes, or chronic respiratory diseases, probability data.csv"
)

ACCESS_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\global_national_accessibility_combined(no grass).csv"
)

GDP_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\GDP 数据(OSM).csv"
)

URBAN_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\2022年城市化率.csv"
)

MOTOR_FILE = (
    r"D:\科研小组\数据\数据来源"
    r"\2022年人均机动车拥有量.csv"
)

OUTPUT_DIR = (
    r"D:\科研小组\数据\数据来源"
    r"\CPHI_sample_audit_motorization"
)


HEALTH_YEAR = 2021
DEV_YEAR = 2022

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# 1. Country-name mappings
# =============================================================================

COUNTRY_MAPPING = {

    "Bahamas, The": "Bahamas",

    "Bolivia (Plurinational State of)": "Bolivia",

    "Bosnia_Herzegovina":
        "Bosnia and Herzegovina",

    "Brunei Darussalam":
        "Brunei",

    "Burkina_Faso":
        "Burkina Faso",

    "Cape_Verde":
        "Cabo Verde",

    "Central_African_Republic":
        "Central African Republic",

    "China, Hong Kong SAR":
        "Hong Kong",

    "China, Macao SAR":
        "Macao",

    "Congo, Dem. Rep.":
        "Democratic Republic of the Congo",

    "Congo, Rep.":
        "Republic of the Congo",

    "Congo_Brazzaville":
        "Republic of the Congo",

    "Congo_Democratic_Republic":
        "Democratic Republic of the Congo",

    "Costa_Rica":
        "Costa Rica",

    "Côte d'Ivoire":
        "Cote d'Ivoire",

    "Czech Republic":
        "Czechia",

    "Czech_Republic":
        "Czechia",

    "East_Timor":
        "Timor Leste",

    "Egypt, Arab Rep.":
        "Egypt",

    "El_Salvador":
        "El Salvador",

    "Equatorial_Guinea":
        "Equatorial Guinea",

    "Gambia, The":
        "Gambia",

    "Guinea_Bissau":
        "Guinea-Bissau",

    "Hong Kong SAR, China":
        "Hong Kong",

    "Iran (Islamic Republic of)":
        "Iran",

    "Iran, Islamic Rep.":
        "Iran",

    "Ivory_Coast":
        "Cote d'Ivoire",

    "Korea, Dem. People's Rep.":
        "Democratic People's Republic of Korea",

    "Korea, Rep.":
        "Republic of Korea",

    "Kyrgyz Republic":
        "Kyrgyzstan",

    "Lao PDR":
        "Lao People's Democratic Republic",

    "Macao SAR, China":
        "Macao",

    "Marshall_Islands":
        "Marshall Islands",

    "Micronesia, Fed. Sts.":
        "Micronesia (Federated States of)",

    "New_Zealand":
        "New Zealand",

    "Republic of Moldova":
        "Moldova",

    "Russian Federation":
        "Russia",

    "Sao_Tome_And_Principe":
        "Sao Tome and Principe",

    "Sierra_Leone":
        "Sierra Leone",

    "Slovak Republic":
        "Slovakia",

    "Solomon_Islands":
        "Solomon Islands",

    "Somalia, Fed. Rep.":
        "Somalia",

    "South_Africa":
        "South Africa",

    "South_Korea":
        "Republic of Korea",

    "South_Sudan":
        "South Sudan",

    "Sri_Lanka":
        "Sri Lanka",

    "St. Kitts and Nevis":
        "Saint Kitts and Nevis",

    "St. Lucia":
        "Saint Lucia",

    "St. Vincent and the Grenadines":
        "Saint Vincent and the Grenadines",

    "State of Palestine":
        "Palestine",

    "Syrian Arab Republic":
        "Syria",

    "Timor-Leste":
        "Timor Leste",

    "Türkiye":
        "Turkey",

    "Turkiye":
        "Turkey",

    "United Kingdom of Great Britain and Northern Ireland":
        "United Kingdom",

    "United Republic of Tanzania":
        "Tanzania",

    "United States of America":
        "United States",

    "United_Kingdom":
        "United Kingdom",

    "Us":
        "United States",

    "Venezuela (Bolivarian Republic of)":
        "Venezuela",

    "Venezuela, RB":
        "Venezuela",

    "Viet Nam":
        "Vietnam",

    "Yemen, Rep.":
        "Yemen",
}


REGION_KEYWORDS = [

    "africa",
    "asia",
    "europe",
    "america",
    "income",
    "oecd",
    "world",
    "union",
    "region",
    "caribbean",
    "pacific",
    "middle east",
    "north africa",
    "sub-saharan",
    "small states",
    "least developed",
    "landlocked",
    "euro area",
    "demographic dividend",
    "ida",
    "ibrd",
    "not classified",

]


FACILITY_MAPPING = {

    "Formal Sports Facilities":
        "High_Intensity_Sports_accessibility",

    "Sports Grounds & Fields":
        "Medium_Intensity_Sports_accessibility",

    "Public Open Exercise Space":
        "Low_Intensity_Sports_accessibility",

    "High_Intensity_Sports":
        "High_Intensity_Sports_accessibility",

    "Medium_Intensity_Sports":
        "Medium_Intensity_Sports_accessibility",

    "Low_Intensity_Sports":
        "Low_Intensity_Sports_accessibility",

}


# =============================================================================
# 2. Shared utilities
# =============================================================================

def robust_read_csv(
    path,
    **kwargs
):

    last_error = None

    encodings = [

        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030",
        "latin1",

    ]

    for encoding in encodings:

        try:

            df = pd.read_csv(
                path,
                encoding=encoding,
                **kwargs
            )

            print(
                f"读取成功：{os.path.basename(path)} "
                f"[encoding={encoding}]"
            )

            return df

        except Exception as exc:

            last_error = exc

    raise ValueError(

        f"无法读取文件：\n"
        f"{path}\n\n"
        f"最后错误：{last_error}"

    )


def clean_country(name):

    if pd.isna(name):
        return None

    return re.sub(
        r"\s+",
        " ",
        str(name)
        .strip()
        .replace("_", " ")
    )


def standard_country(name):

    if pd.isna(name):
        return None

    original = clean_country(name)

    if original in COUNTRY_MAPPING:

        return COUNTRY_MAPPING[
            original
        ]

    best_match = None
    best_ratio = 0.90

    for key, value in COUNTRY_MAPPING.items():

        ratio = SequenceMatcher(
            None,
            original.lower(),
            key.lower()
        ).ratio()

        if ratio > best_ratio:

            best_match = value
            best_ratio = ratio

    return (
        best_match
        or original
    )


def is_region(name):

    if pd.isna(name):
        return True

    lower = str(name).lower()

    return any(
        keyword in lower
        for keyword in REGION_KEYWORDS
    )


def parse_numeric(series):

    return pd.to_numeric(

        series
        .astype(str)
        .str.replace(
            ",",
            "",
            regex=False
        )
        .str.replace(
            "%",
            "",
            regex=False
        )
        .str.extract(
            r"([-+]?\d*\.?\d+)"
        )[0],

        errors="coerce"

    )


def find_column(
    df,
    keywords,
    exclude=()
):

    for col in df.columns:

        text = str(
            col
        ).lower()

        if (
            any(
                keyword in text
                for keyword in keywords
            )
            and
            not any(
                keyword in text
                for keyword in exclude
            )
        ):

            return col

    return None


def safe_corr(
    x,
    y,
    method
):

    tmp = pd.DataFrame({

        "x":
            pd.to_numeric(
                x,
                errors="coerce"
            ),

        "y":
            pd.to_numeric(
                y,
                errors="coerce"
            ),

    }).dropna()

    n = len(tmp)

    if n < 3:

        return (
            np.nan,
            np.nan,
            n
        )

    if method == "Pearson":

        coefficient, p_value = (
            pearsonr(
                tmp["x"],
                tmp["y"]
            )
        )

    elif method == "Spearman":

        coefficient, p_value = (
            spearmanr(
                tmp["x"],
                tmp["y"]
            )
        )

    else:

        raise ValueError(
            f"未知相关方法：{method}"
        )

    return (
        float(coefficient),
        float(p_value),
        n
    )


# =============================================================================
# 3. CPHI
# =============================================================================

def load_cphi():

    df = robust_read_csv(
        CPHI_FILE
    )

    required = [

        "Country",
        "ISO3",

        "Life_expectancy",
        "Inactivity",
        "Obesity",

        "CHI_arithmetic_100",
        "CHI_distance_100",

    ]

    missing = [

        col
        for col in required
        if col not in df.columns

    ]

    if missing:

        raise ValueError(

            "CPHI 文件缺少以下列：\n"
            +
            "\n".join(
                missing
            )

        )

    out = df[
        required
    ].copy()

    out[
        "Standard_Country"
    ] = (
        out["Country"]
        .apply(
            standard_country
        )
    )

    out["ISO3"] = (

        out["ISO3"]
        .astype(str)
        .str.strip()
        .str.upper()

    )

    numeric_cols = [

        "Life_expectancy",
        "Inactivity",
        "Obesity",

        "CHI_arithmetic_100",
        "CHI_distance_100",

    ]

    for col in numeric_cols:

        out[col] = pd.to_numeric(
            out[col],
            errors="coerce"
        )

    out = (

        out
        .dropna(
            subset=numeric_cols
        )
        .drop_duplicates(
            subset="ISO3"
        )
        .reset_index(
            drop=True
        )

    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "CPHI HEALTH DATA"
    )

    print(
        "=" * 80
    )

    print(
        f"完整健康样本：N={len(out)}"
    )

    return out


# =============================================================================
# 4. HALE
# =============================================================================

def load_hale():

    df = robust_read_csv(
        HALE_FILE
    )

    df["Period"] = pd.to_numeric(
        df["Period"],
        errors="coerce"
    )

    result = df[
        (
            df["IndicatorCode"]
            .astype(str)
            .eq(
                "WHOSIS_000002"
            )
        )
        &
        (
            df["Location type"]
            .astype(str)
            .eq(
                "Country"
            )
        )
        &
        (
            df["Period"]
            .eq(
                HEALTH_YEAR
            )
        )
        &
        (
            df["Dim1"]
            .astype(str)
            .eq(
                "Both sexes"
            )
        )
    ].copy()

    result = result[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ].copy()

    result.columns = [

        "HALE_Country",
        "ISO3",
        "HALE"

    ]

    result["ISO3"] = (

        result["ISO3"]
        .astype(str)
        .str.strip()
        .str.upper()

    )

    result["HALE"] = (
        pd.to_numeric(
            result["HALE"],
            errors="coerce"
        )
    )

    result = (

        result
        .dropna(
            subset=[
                "ISO3",
                "HALE"
            ]
        )
        .drop_duplicates(
            subset="ISO3"
        )

    )

    print(
        f"HALE validation：N={len(result)}"
    )

    return result


# =============================================================================
# 5. NCD premature mortality
# =============================================================================

def load_ncd():

    df = robust_read_csv(
        NCD_FILE
    )

    df["Period"] = pd.to_numeric(
        df["Period"],
        errors="coerce"
    )

    result = df[
        (
            df["IndicatorCode"]
            .astype(str)
            .eq(
                "NCDMORT3070"
            )
        )
        &
        (
            df["Location type"]
            .astype(str)
            .eq(
                "Country"
            )
        )
        &
        (
            df["Period"]
            .eq(
                HEALTH_YEAR
            )
        )
        &
        (
            df["Dim1"]
            .astype(str)
            .eq(
                "Both sexes"
            )
        )
    ].copy()

    result = result[
        [
            "Location",
            "SpatialDimValueCode",
            "FactValueNumeric"
        ]
    ].copy()

    result.columns = [

        "NCD_Country",
        "ISO3",
        "Premature_NCD_mortality"

    ]

    result["ISO3"] = (

        result["ISO3"]
        .astype(str)
        .str.strip()
        .str.upper()

    )

    result[
        "Premature_NCD_mortality"
    ] = pd.to_numeric(

        result[
            "Premature_NCD_mortality"
        ],

        errors="coerce"

    )

    result = (

        result
        .dropna(
            subset=[
                "ISO3",
                "Premature_NCD_mortality"
            ]
        )
        .drop_duplicates(
            subset="ISO3"
        )

    )

    print(
        f"NCD validation：N={len(result)}"
    )

    return result


# =============================================================================
# 6. GDP
# =============================================================================

def load_gdp():

    df = robust_read_csv(
        GDP_FILE,
        skiprows=4
    )

    year = str(
        DEV_YEAR
    )

    if year not in df.columns:

        candidates = [

            col
            for col in df.columns
            if str(col).strip() == year

        ]

        if not candidates:

            raise ValueError(

                f"GDP 文件中找不到 "
                f"{DEV_YEAR} 年列。\n"
                f"实际列名：{df.columns.tolist()}"

            )

        year = candidates[0]

    out = df[
        [
            "Country Name",
            year
        ]
    ].copy()

    out.columns = [

        "Standard_Country",
        "GDP_per_capita_USD"

    ]

    out[
        "Standard_Country"
    ] = (
        out[
            "Standard_Country"
        ]
        .apply(
            standard_country
        )
    )

    out[
        "GDP_per_capita_USD"
    ] = pd.to_numeric(

        out[
            "GDP_per_capita_USD"
        ],

        errors="coerce"

    )

    out = out[
        (
            ~out[
                "Standard_Country"
            ].apply(
                is_region
            )
        )
        &
        (
            out[
                "GDP_per_capita_USD"
            ].gt(0)
        )
    ].copy()

    out = (

        out.groupby(
            "Standard_Country",
            as_index=False
        )[
            "GDP_per_capita_USD"
        ]
        .mean()

    )

    print(
        f"GDP {DEV_YEAR}：N={len(out)}"
    )

    return out


# =============================================================================
# 7. Urbanization
# =============================================================================

def load_urbanization():

    df = robust_read_csv(
        URBAN_FILE
    )

    print(
        "\n城市化率文件列名："
    )

    print(
        df.columns.tolist()
    )

    country_col = find_column(

        df,

        [
            "country",
            "nation",
            "area",
            "location",
            "entity"
        ]

    )

    if country_col is None:

        country_col = (
            df.columns[0]
        )

    value_col = find_column(

        df,

        [
            "urban",
            "rate",
            "value",
            "percent",
            "ratio"
        ],

        exclude=[
            "country",
            "code",
            "year"
        ]

    )

    if value_col is None:

        candidates = [

            col
            for col in df.columns
            if col != country_col

        ]

        if not candidates:

            raise ValueError(
                "城市化率文件无可用数值列。"
            )

        value_col = (
            candidates[0]
        )

    print(
        f"识别城市化率："
        f"Country={country_col}, "
        f"Urbanization={value_col}"
    )

    out = df[
        [
            country_col,
            value_col
        ]
    ].copy()

    out.columns = [

        "Standard_Country",
        "Urbanization_Rate"

    ]

    out[
        "Standard_Country"
    ] = (
        out[
            "Standard_Country"
        ]
        .apply(
            standard_country
        )
    )

    out[
        "Urbanization_Rate"
    ] = parse_numeric(

        out[
            "Urbanization_Rate"
        ]

    )

    out = out[
        out[
            "Urbanization_Rate"
        ].between(
            0,
            100,
            inclusive="both"
        )
    ].copy()

    out = (

        out
        .dropna(
            subset=[
                "Standard_Country",
                "Urbanization_Rate"
            ]
        )
        .groupby(
            "Standard_Country",
            as_index=False
        )[
            "Urbanization_Rate"
        ]
        .mean()

    )

    print(
        f"Urbanization：N={len(out)}"
    )

    return out


# =============================================================================
# 8. Motorization
# =============================================================================

def load_motorization():

    df = robust_read_csv(
        MOTOR_FILE
    )

    print(
        "\n机动车文件列名："
    )

    print(
        df.columns.tolist()
    )

    # -------------------------------------------------------------------------
    # Input-file schema.
    #
    # Country_EN
    # Country_EN（Origin）
    # Vehicles per 1,000 people
    # Total_Vehicles
    # Year
    # -------------------------------------------------------------------------

    preferred_country_columns = [

        "Country_EN",
        "Country",
        "Country Name",
        "Location"

    ]

    country_col = None

    for col in preferred_country_columns:

        if col in df.columns:

            country_col = col
            break

    if country_col is None:

        country_col = find_column(

            df,

            [
                "country",
                "nation",
                "location",
                "area"
            ]

        )

    if country_col is None:

        raise ValueError(

            "无法识别机动车文件国家列。\n"
            f"实际列名：{df.columns.tolist()}"

        )

    # Prefer the indicator present in the source file.
    preferred_motor_columns = [

        "Vehicles per 1,000 people",

        "Vehicles per 1000 people",

        "Vehicles_per_1000_people",

        "Motorization",

        "Motorization_Rate",

    ]

    motor_col = None

    for col in preferred_motor_columns:

        if col in df.columns:

            motor_col = col
            break

    if motor_col is None:

        motor_col = find_column(

            df,

            [
                "vehicle",
                "motor",
                "car"
            ],

            exclude=[
                "total",
                "year",
                "country"
            ]

        )

    if motor_col is None:

        raise ValueError(

            "无法识别机动车拥有量指标列。\n"
            f"实际列名：{df.columns.tolist()}"

        )

    print(
        f"识别机动车数据："
        f"Country={country_col}, "
        f"Motorization={motor_col}"
    )

    selected_columns = [

        country_col,
        motor_col

    ]

    if "Year" in df.columns:

        selected_columns.append(
            "Year"
        )

    out = df[
        selected_columns
    ].copy()

    rename_dict = {

        country_col:
            "Standard_Country",

        motor_col:
            "Motorization_Rate",

    }

    out = out.rename(
        columns=rename_dict
    )

    out[
        "Standard_Country"
    ] = (
        out[
            "Standard_Country"
        ]
        .apply(
            standard_country
        )
    )

    out[
        "Motorization_Rate"
    ] = parse_numeric(

        out[
            "Motorization_Rate"
        ]

    )

    # Motorization must be non-negative.
    out.loc[
        out[
            "Motorization_Rate"
        ] < 0,
        "Motorization_Rate"
    ] = np.nan

    # -------------------------------------------------------------------------
    # Year handling.
    # The filename includes 2022, but observation years vary by country.
    # Do not restrict all records to Year == 2022.
    # A global year filter would discard many countries.
    #
    # Resolve duplicate country records.
    # Prefer the year closest to DEV_YEAR.
    # -------------------------------------------------------------------------

    if "Year" in out.columns:

        out["Year"] = pd.to_numeric(
            out["Year"],
            errors="coerce"
        )

        out[
            "Year_Distance"
        ] = (
            out["Year"]
            - DEV_YEAR
        ).abs()

        out = (

            out.sort_values(

                [
                    "Standard_Country",
                    "Year_Distance"
                ],

                ascending=[
                    True,
                    True
                ]

            )
            .drop_duplicates(
                subset="Standard_Country",
                keep="first"
            )

        )

    else:

        out = (

            out.groupby(
                "Standard_Country",
                as_index=False
            )[
                "Motorization_Rate"
            ]
            .mean()

        )

    out = out.dropna(
        subset=[
            "Standard_Country",
            "Motorization_Rate"
        ]
    ).copy()

    print(
        f"Motorization：N={len(out)}"
    )

    if "Year" in out.columns:

        print(
            "机动车数据年份范围："
            f"{int(out['Year'].min())}"
            "–"
            f"{int(out['Year'].max())}"
        )

        print(
            "年份中位数："
            f"{out['Year'].median():.0f}"
        )

    keep = [

        "Standard_Country",
        "Motorization_Rate"

    ]

    if "Year" in out.columns:

        keep.append(
            "Year"
        )

    return out[
        keep
    ]


# =============================================================================
# 9. Accessibility
# =============================================================================

def load_accessibility():

    raw = robust_read_csv(
        ACCESS_FILE
    )

    cols = {

        str(c)
        .lower()
        .strip():
            c

        for c in raw.columns

    }

    country_col = cols.get(
        "country"
    )

    type_col = cols.get(

        "facility_type",

        cols.get(
            "type"
        )

    )

    value_col = cols.get(

        "national_weighted_access",

        cols.get(
            "value"
        )

    )

    if not all(
        [
            country_col,
            type_col,
            value_col
        ]
    ):

        raise ValueError(

            "无法识别可达性文件中的 "
            "Country / Type / Value。\n"
            f"实际列名：{raw.columns.tolist()}"

        )

    df = raw[
        [
            country_col,
            type_col,
            value_col
        ]
    ].copy()

    df.columns = [

        "Standard_Country",
        "Facility_Type",
        "Access_Value"

    ]

    df[
        "Standard_Country"
    ] = (
        df[
            "Standard_Country"
        ]
        .apply(
            standard_country
        )
    )

    df[
        "Facility_Type"
    ] = (

        df[
            "Facility_Type"
        ]
        .astype(str)
        .str.strip()
        .replace(
            FACILITY_MAPPING
        )

    )

    df[
        "Access_Value"
    ] = pd.to_numeric(

        df[
            "Access_Value"
        ],

        errors="coerce"

    )

    df = df[
        df[
            "Access_Value"
        ].ge(0)
    ].dropna(

        subset=[
            "Standard_Country",
            "Access_Value"
        ]

    )

    wide = (

        df.pivot_table(

            index=
                "Standard_Country",

            columns=
                "Facility_Type",

            values=
                "Access_Value",

            aggfunc=
                "mean"

        )
        .reset_index()

    )

    wide.columns.name = None

    required_access = [

        "High_Intensity_Sports_accessibility",

        "Medium_Intensity_Sports_accessibility",

        "Low_Intensity_Sports_accessibility",

    ]

    missing = [

        col
        for col in required_access
        if col not in wide.columns

    ]

    if missing:

        raise ValueError(

            "可达性文件缺少以下类型：\n"
            +
            "\n".join(
                missing
            )

        )

    wide[
        "Has_Accessibility"
    ] = (

        wide[
            required_access
        ]
        .notna()
        .all(
            axis=1
        )

    )

    print(
        "三种SEOA全部完整："
        f"N={int(wide['Has_Accessibility'].sum())}"
    )

    return wide[
        [
            "Standard_Country",
            "Has_Accessibility",
            *required_access
        ]
    ]


# =============================================================================
# 10. Development background
# =============================================================================

def load_development():

    gdp = load_gdp()

    urban = load_urbanization()

    motor = load_motorization()

    dev = (

        gdp
        .merge(

            urban,

            on=
                "Standard_Country",

            how=
                "outer"

        )
        .merge(

            motor,

            on=
                "Standard_Country",

            how=
                "outer"

        )

    )

    dev[
        "Log_GDP"
    ] = np.where(

        dev[
            "GDP_per_capita_USD"
        ] > 0,

        np.log(
            dev[
                "GDP_per_capita_USD"
            ]
        ),

        np.nan

    )

    dev[
        "Has_Formal_Development"
    ] = (

        dev[
            [
                "Log_GDP",
                "Urbanization_Rate",
                "Motorization_Rate"
            ]
        ]
        .notna()
        .all(
            axis=1
        )

    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "DEVELOPMENT BACKGROUND"
    )

    print(
        "=" * 80
    )

    print(
        "定义：log(GDP) + "
        "Urbanization + Motorization"
    )

    print(
        "GDP有效：",
        int(
            dev[
                "Log_GDP"
            ].notna().sum()
        )
    )

    print(
        "Urbanization有效：",
        int(
            dev[
                "Urbanization_Rate"
            ].notna().sum()
        )
    )

    print(
        "Motorization有效：",
        int(
            dev[
                "Motorization_Rate"
            ].notna().sum()
        )
    )

    print(
        "三项全部完整：",
        int(
            dev[
                "Has_Formal_Development"
            ].sum()
        )
    )

    return dev


# =============================================================================
# 11. Build samples
# =============================================================================

def build_samples():

    health = load_cphi()

    hale = load_hale()

    ncd = load_ncd()

    access = load_accessibility()

    development = (
        load_development()
    )

    # -------------------------------------------------------------------------
    # A. Full health sample
    # -------------------------------------------------------------------------

    health_sample = (
        health.copy()
    )

    # -------------------------------------------------------------------------
    # B. External validation sample
    # -------------------------------------------------------------------------

    validation_sample = (

        health
        .merge(

            hale[
                [
                    "ISO3",
                    "HALE"
                ]
            ],

            on="ISO3",

            how="inner"

        )
        .merge(

            ncd[
                [
                    "ISO3",
                    "Premature_NCD_mortality"
                ]
            ],

            on="ISO3",

            how="inner"

        )
        .dropna(

            subset=[
                "HALE",
                "Premature_NCD_mortality"
            ]

        )
        .copy()

    )

    # -------------------------------------------------------------------------
    # C. Formal GAM sample
    # -------------------------------------------------------------------------

    gam = (

        health
        .merge(

            access,

            on=
                "Standard_Country",

            how=
                "left"

        )
        .merge(

            development,

            on=
                "Standard_Country",

            how=
                "left"

        )

    )

    gam[
        "Included_Formal_GAM"
    ] = (

        gam[
            "Has_Accessibility"
        ].fillna(
            False
        )

        &

        gam[
            "Has_Formal_Development"
        ].fillna(
            False
        )

    )

    gam_sample = gam[
        gam[
            "Included_Formal_GAM"
        ]
    ].copy()

    # Add external indicators.
    gam_sample = (

        gam_sample
        .merge(

            hale[
                [
                    "ISO3",
                    "HALE"
                ]
            ],

            on="ISO3",

            how="left"

        )
        .merge(

            ncd[
                [
                    "ISO3",
                    "Premature_NCD_mortality"
                ]
            ],

            on="ISO3",

            how="left"

        )

    )

    return (

        health,

        health_sample,

        validation_sample,

        gam,

        gam_sample

    )


# =============================================================================
# 12. Correlation analysis
# =============================================================================

def calculate_correlations(

    health_sample,

    validation_sample,

    gam_sample

):

    samples = {

        "Health_complete":
            health_sample,

        "Validation_complete":
            validation_sample,

        "Formal_GAM_complete":
            gam_sample,

    }

    indices = {

        "Arithmetic":
            "CHI_arithmetic_100",

        "Distance":
            "CHI_distance_100",

    }

    targets = [

        "Life_expectancy",

        "Inactivity",

        "Obesity",

        "HALE",

        "Premature_NCD_mortality",

    ]

    rows = []

    for sample_name, df in samples.items():

        for index_name, index_col in indices.items():

            for target in targets:

                if target not in df.columns:

                    continue

                for method in [

                    "Pearson",

                    "Spearman"

                ]:

                    coef, p, n = safe_corr(

                        df[
                            index_col
                        ],

                        df[
                            target
                        ],

                        method

                    )

                    rows.append({

                        "Sample":
                            sample_name,

                        "Index":
                            index_name,

                        "Correlation":
                            method,

                        "Target":
                            target,

                        "N":
                            n,

                        "Coefficient":
                            coef,

                        "P_value":
                            p,

                    })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 13. Main
# =============================================================================

def main():

    print(
        "\n"
        + "=" * 90
    )

    print(
        "CPHI CORRELATION / SAMPLE AUDIT"
    )

    print(
        "Development = GDP + Urbanization + Motorization"
    )

    print(
        "=" * 90
    )

    (
        health,
        health_sample,
        validation_sample,
        gam_all,
        gam_sample

    ) = build_samples()

    # =========================================================================
    # Sample size
    # =========================================================================

    sample_sizes = pd.DataFrame({

        "Sample": [

            "Health_complete",

            "Validation_complete",

            "Formal_GAM_complete",

        ],

        "N": [

            len(
                health_sample
            ),

            len(
                validation_sample
            ),

            len(
                gam_sample
            ),

        ]

    })

    print(
        "\n===== SAMPLE SIZES ====="
    )

    print(
        sample_sizes.to_string(
            index=False
        )
    )

    sample_sizes.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "01_sample_sizes.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    # =========================================================================
    # Correlations
    # =========================================================================

    corr = calculate_correlations(

        health_sample,

        validation_sample,

        gam_sample

    )

    corr.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "02_all_correlations_long.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    wide = corr.pivot_table(

        index=[
            "Sample",
            "Index",
            "Correlation"
        ],

        columns=
            "Target",

        values=
            "Coefficient"

    ).reset_index()

    wide.columns.name = None

    wanted_order = [

        "Sample",

        "Index",

        "Correlation",

        "Life_expectancy",

        "Inactivity",

        "Obesity",

        "HALE",

        "Premature_NCD_mortality",

    ]

    wide = wide[
        [
            col
            for col in wanted_order
            if col in wide.columns
        ]
    ]

    wide.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "03_correlation_comparison_table.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    print(
        "\n===== CORRELATION COMPARISON ====="
    )

    print(
        wide
        .round(4)
        .to_string(
            index=False
        )
    )

    # =========================================================================
    # Included / excluded
    # =========================================================================

    included_iso = set(

        gam_sample[
            "ISO3"
        ]

    )

    health[
        "Included_Formal_GAM"
    ] = (

        health[
            "ISO3"
        ]
        .isin(
            included_iso
        )

    )

    included = health[
        health[
            "Included_Formal_GAM"
        ]
    ].copy()

    excluded = health[
        ~health[
            "Included_Formal_GAM"
        ]
    ].copy()

    included.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "04_GAM_included_countries.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    excluded.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "05_GAM_excluded_countries.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    # =========================================================================
    # Missing reason audit
    # =========================================================================

    audit = gam_all.copy()

    audit[
        "Missing_Accessibility"
    ] = ~audit[
        "Has_Accessibility"
    ].fillna(
        False
    )

    audit[
        "Missing_GDP"
    ] = audit[
        "GDP_per_capita_USD"
    ].isna()

    audit[
        "Missing_Urbanization"
    ] = audit[
        "Urbanization_Rate"
    ].isna()

    audit[
        "Missing_Motorization"
    ] = audit[
        "Motorization_Rate"
    ].isna()

    audit.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "06_country_sample_audit.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    missing_summary = pd.DataFrame({

        "Reason": [

            "Missing accessibility",

            "Missing GDP",

            "Missing urbanization",

            "Missing motorization",

            "Excluded from formal GAM total",

        ],

        "N": [

            int(
                audit[
                    "Missing_Accessibility"
                ].sum()
            ),

            int(
                audit[
                    "Missing_GDP"
                ].sum()
            ),

            int(
                audit[
                    "Missing_Urbanization"
                ].sum()
            ),

            int(
                audit[
                    "Missing_Motorization"
                ].sum()
            ),

            int(
                (
                    ~audit[
                        "Included_Formal_GAM"
                    ]
                ).sum()
            ),

        ]

    })

    missing_summary.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "07_missing_reason_summary.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    print(
        "\n===== MISSING REASONS ====="
    )

    print(
        missing_summary
        .to_string(
            index=False
        )
    )

    # =========================================================================
    # Included vs excluded profile
    # =========================================================================

    variables = [

        "Life_expectancy",

        "Inactivity",

        "Obesity",

        "CHI_arithmetic_100",

        "CHI_distance_100",

    ]

    profile_rows = []

    for group_name, group_df in [

        (
            "Included_Formal_GAM",
            included
        ),

        (
            "Excluded_Formal_GAM",
            excluded
        ),

    ]:

        row = {

            "Group":
                group_name,

            "N":
                len(
                    group_df
                )

        }

        for variable in variables:

            row[
                variable
                + "_mean"
            ] = float(

                group_df[
                    variable
                ].mean()

            )

            row[
                variable
                + "_median"
            ] = float(

                group_df[
                    variable
                ].median()

            )

        profile_rows.append(
            row
        )

    profile = pd.DataFrame(
        profile_rows
    )

    profile.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "08_included_vs_excluded_health_profile.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    # =========================================================================
    # Sign-change diagnostic
    # =========================================================================

    def get_coef(

        sample_name,

        index_name,

        method,

        target

    ):

        tmp = corr[
            (
                corr["Sample"]
                == sample_name
            )
            &
            (
                corr["Index"]
                == index_name
            )
            &
            (
                corr["Correlation"]
                == method
            )
            &
            (
                corr["Target"]
                == target
            )
        ]

        if tmp.empty:

            return np.nan

        return float(
            tmp.iloc[0][
                "Coefficient"
            ]
        )

    sign_rows = []

    for index_name in [

        "Arithmetic",

        "Distance"

    ]:

        for method in [

            "Pearson",

            "Spearman"

        ]:

            for target in [

                "Life_expectancy",

                "Inactivity",

                "Obesity"

            ]:

                full_value = get_coef(

                    "Health_complete",

                    index_name,

                    method,

                    target

                )

                gam_value = get_coef(

                    "Formal_GAM_complete",

                    index_name,

                    method,

                    target

                )

                sign_flip = (

                    np.isfinite(
                        full_value
                    )

                    and

                    np.isfinite(
                        gam_value
                    )

                    and

                    np.sign(
                        full_value
                    )

                    !=

                    np.sign(
                        gam_value
                    )

                )

                sign_rows.append({

                    "Index":
                        index_name,

                    "Correlation":
                        method,

                    "Target":
                        target,

                    "Health_complete":
                        full_value,

                    "Formal_GAM_complete":
                        gam_value,

                    "Difference_GAM_minus_full":
                        (
                            gam_value
                            -
                            full_value
                        ),

                    "Sign_flip":
                        sign_flip

                })

    sign_df = pd.DataFrame(
        sign_rows
    )

    sign_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "09_sign_change_diagnostic.csv"
        ),

        index=False,

        encoding=
            "utf-8-sig"

    )

    # =========================================================================
    # Report
    # =========================================================================

    report_path = os.path.join(

        OUTPUT_DIR,

        "10_CPHI_sample_audit_report.txt"

    )

    with open(

        report_path,

        "w",

        encoding=
            "utf-8"

    ) as f:

        f.write(

            "CPHI SAMPLE-COMPOSITION AUDIT\n"

        )

        f.write(

            "=" * 80
            + "\n\n"

        )

        f.write(

            "FORMAL DEVELOPMENT BACKGROUND\n"

        )

        f.write(

            "log(GDP) + urbanization + motorization\n\n"

        )

        f.write(

            "Motorization indicator: "
            "Vehicles per 1,000 people\n\n"

        )

        f.write(

            "SAMPLE SIZES\n"

        )

        f.write(

            sample_sizes.to_string(
                index=False
            )

        )

        f.write(
            "\n\n"
        )

        f.write(

            "CORRELATION COMPARISON\n"

        )

        f.write(

            wide
            .round(4)
            .to_string(
                index=False
            )

        )

        f.write(
            "\n\n"
        )

        f.write(

            "SIGN CHANGE DIAGNOSTIC\n"

        )

        f.write(

            sign_df
            .round(4)
            .to_string(
                index=False
            )

        )

        f.write(
            "\n\n"
        )

        f.write(

            "MISSING DATA REASONS\n"

        )

        f.write(

            missing_summary
            .to_string(
                index=False
            )

        )

        f.write(
            "\n\n"
        )

        f.write(

            "INCLUDED VS EXCLUDED HEALTH PROFILE\n"

        )

        f.write(

            profile
            .round(4)
            .to_string(
                index=False
            )

        )

        f.write(
            "\n\nINTERPRETATION GUIDE\n"
        )

        f.write(

            "1. Higher CPHI should correlate positively "
            "with life expectancy.\n"

        )

        f.write(

            "2. Higher CPHI should correlate negatively "
            "with raw inactivity and obesity prevalence.\n"

        )

        f.write(

            "3. Higher CPHI should generally correlate "
            "positively with HALE and negatively with "
            "premature NCD mortality.\n"

        )

        f.write(

            "4. If coefficients retain their signs from "
            "Health_complete to Formal_GAM_complete, "
            "complete-case selection has not reversed "
            "the health meaning of the index.\n"

        )

        f.write(

            "5. Arithmetic and Distance are read directly "
            "from the precomputed CPHI file and are not "
            "reconstructed in this script.\n"

        )

    print(
        "\n"
        + "=" * 90
    )

    print(
        "分析完成"
    )

    print(
        f"输出目录：\n{OUTPUT_DIR}"
    )

    print(
        "\n重点看："
    )

    print(
        "03_correlation_comparison_table.csv"
    )

    print(
        "08_included_vs_excluded_health_profile.csv"
    )

    print(
        "10_CPHI_sample_audit_report.txt"
    )

    print(
        "=" * 90
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as exc:

        print(
            "\n运行错误："
            f"{exc}"
        )

        import traceback

        traceback.print_exc()