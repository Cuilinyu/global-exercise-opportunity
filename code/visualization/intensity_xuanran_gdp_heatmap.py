import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
# =========================================================
# 0. 路径设置
# =========================================================
ACCESSIBILITY_CSV = r"/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_national_accessibility_combined(no grass).csv"
GDP_CSV = r"/home/storageSDA1/fyz_zrh/experience_new/data/economy_data/GDP 数据(OSM).csv"

OUT_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_distribution_map/test/"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_PNG = os.path.join(OUT_DIR, "gdp_intensity_accessibility_heatmap_multicolor.png")
OUT_PDF = os.path.join(OUT_DIR, "gdp_intensity_accessibility_heatmap_multicolor.pdf")

# =========================================================
# 1. 参数设置
# =========================================================
GDP_THRESHOLDS = [4466, 13845]   # 低/中/高 GDP 分界线（美元）
GDP_YEAR = 2024.0                # GDP 文件中的年份列
USE_POP_WEIGHTED_MEAN = False    # True=人口加权平均, False=国家简单平均

ROW_ORDER = ["High GDP", "Medium GDP", "Low GDP"]
COL_ORDER = ["High", "Medium", "Low"]

SHOW_TITLE = False
TITLE = "Mean accessibility by GDP group and facility intensity"

# 是否对颜色映射使用 log1p（推荐）
USE_LOG_COLOR = True

# =========================================================
# 2. 读取国家可达性数据
# =========================================================
acc = pd.read_csv(ACCESSIBILITY_CSV)

required_cols = ["Country", "Type", "Value"]
for c in required_cols:
    if c not in acc.columns:
        raise ValueError(f"Accessibility table 缺少必要字段: {c}")

acc["Value"] = pd.to_numeric(acc["Value"], errors="coerce")
acc = acc.dropna(subset=["Country", "Type", "Value"]).copy()

# 国家名清洗
acc["Country_clean"] = acc["Country"].astype(str).str.replace("_", " ", regex=False)

# 强度名称映射
type_map = {
    "High_Intensity_Sports": "High",
    "Medium_Intensity_Sports": "Medium",
    "Low_Intensity_Sports": "Low"
}
acc["Intensity"] = acc["Type"].map(type_map)
acc = acc[acc["Intensity"].notna()].copy()

# =========================================================
# 3. 读取 GDP 数据
# =========================================================
raw = pd.read_csv(GDP_CSV, header=None)

# 这个文件前面几行是说明，第 5 行（索引 4）为正式表头
header = raw.iloc[4].tolist()
gdp = raw.iloc[5:].copy()
gdp.columns = header

if "Country Name" not in gdp.columns:
    raise ValueError("GDP 数据中未找到 'Country Name' 列，请检查文件结构。")

if GDP_YEAR not in gdp.columns:
    raise ValueError(f"GDP 数据中未找到年份列 {GDP_YEAR}，请检查文件。")

gdp = gdp[["Country Name", GDP_YEAR]].copy()
gdp = gdp.rename(columns={
    "Country Name": "Country_clean",
    GDP_YEAR: "GDP_2024"
})

gdp["GDP_2024"] = pd.to_numeric(gdp["GDP_2024"], errors="coerce")
gdp = gdp.dropna(subset=["Country_clean", "GDP_2024"]).copy()

# =========================================================
# 4. 合并
# =========================================================
merged = acc.merge(gdp, on="Country_clean", how="left")

missing = merged[merged["GDP_2024"].isna()]["Country_clean"].drop_duplicates().tolist()
if len(missing) > 0:
    print("以下国家未匹配到 GDP，将被排除：")
    print(missing)

merged = merged.dropna(subset=["GDP_2024"]).copy()

# =========================================================
# 5. GDP 分组
# =========================================================
def classify_gdp(x):
    if x < GDP_THRESHOLDS[0]:
        return "Low GDP"
    elif x <= GDP_THRESHOLDS[1]:
        return "Medium GDP"
    else:
        return "High GDP"

merged["GDP_Group"] = merged["GDP_2024"].apply(classify_gdp)

# =========================================================
# 6. 计算 GDP 组 × 强度 的平均可达性
# =========================================================
if USE_POP_WEIGHTED_MEAN and "total_population" in merged.columns:
    merged["total_population"] = pd.to_numeric(merged["total_population"], errors="coerce")
    merged = merged.dropna(subset=["total_population"]).copy()

    summary = (
        merged.groupby(["GDP_Group", "Intensity"])
        .apply(lambda x: np.average(x["Value"], weights=x["total_population"]))
        .reset_index(name="Mean_Accessibility")
    )
else:
    summary = (
        merged.groupby(["GDP_Group", "Intensity"], as_index=False)["Value"]
        .mean()
        .rename(columns={"Value": "Mean_Accessibility"})
    )

mat = summary.pivot(
    index="GDP_Group",
    columns="Intensity",
    values="Mean_Accessibility"
)

mat = mat.reindex(index=ROW_ORDER, columns=COL_ORDER)

print("\nHeatmap matrix:")
print(mat)

# =========================================================
# 7. 绘图数据
# =========================================================
data_raw = mat.values.astype(float)

if USE_LOG_COLOR:
    data_display = np.log1p(data_raw)
else:
    data_display = data_raw.copy()

vmin = np.nanmin(data_display)
vmax = np.nanmax(data_display)

# =========================================================
# 8. 多色、低饱和度自定义色带
#    低值 -> 浅灰蓝
#    中值 -> 浅青绿/浅黄绿
#    高值 -> 柔和橙/砖红
# =========================================================
custom_colors = [
    "#f2f4f7",  # very light grey-blue
    "#d8e4ef",  # pale blue
    "#a9cde2",  # soft blue
    "#b9d8b3",  # soft green
    "#e7df9a",  # muted yellow-green
    "#e9b36c",  # soft orange
    "#cf6a4a"   # muted brick red
]

custom_cmap = LinearSegmentedColormap.from_list(
    "muted_multicolor",
    custom_colors,
    N=256
)

# =========================================================
# 9. 图形风格
# =========================================================
def plot_gdp_intensity_heatmap(
    data_raw,
    data_display,
    vmin,
    vmax,
    output_png,
    output_pdf
):
    """
    GDP 分组 × 设施强度的平均可达性热图。

    针对 Extended Data 多面板图优化：
    - 单元格数字加大；
    - 横纵轴分类标签加大；
    - 色条字体加大；
    - 取消图内标题；
    - 控制色条宽度，避免压缩热图主体。
    """
    fig, ax = plt.subplots(
        figsize=(4.05, 2.85),
        dpi=300
    )

    im = ax.imshow(
        data_display,
        cmap=custom_cmap,
        aspect="auto",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_xticks(
        np.arange(
            len(COL_ORDER)
        )
    )

    ax.set_xticklabels(
        COL_ORDER,
        fontsize=10.2
    )

    ax.set_yticks(
        np.arange(
            len(ROW_ORDER)
        )
    )

    ax.set_yticklabels(
        ROW_ORDER,
        fontsize=10.2
    )

    display_mid = (
        vmin + vmax
    ) / 2

    # 单元格数字
    for i in range(
        data_raw.shape[0]
    ):
        for j in range(
            data_raw.shape[1]
        ):
            val_raw = data_raw[i, j]
            val_disp = data_display[i, j]

            if np.isfinite(val_raw):
                text_color = (
                    "white"
                    if val_disp > display_mid
                    else "#222222"
                )

                ax.text(
                    j,
                    i,
                    f"{val_raw:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10.0,
                    fontweight="normal"
                )

    # 单元格边界
    ax.set_xticks(
        np.arange(
            -0.5,
            len(COL_ORDER),
            1
        ),
        minor=True
    )

    ax.set_yticks(
        np.arange(
            -0.5,
            len(ROW_ORDER),
            1
        ),
        minor=True
    )

    ax.grid(
        which="minor",
        color="#F5F5F5",
        linestyle="-",
        linewidth=1.5
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    ax.tick_params(
        axis="x",
        labelsize=10.2,
        length=3,
        width=0.8,
        pad=4
    )

    ax.tick_params(
        axis="y",
        labelsize=10.2,
        length=0,
        width=0.8,
        pad=5
    )

    for spine in [
        "top",
        "right"
    ]:
        ax.spines[spine].set_visible(
            False
        )

    ax.spines["left"].set_linewidth(
        0.8
    )

    ax.spines["bottom"].set_linewidth(
        0.8
    )

    ax.set_title("")

    # --------------------------------------------------------
    # 色度条
    # --------------------------------------------------------
    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.060,
        pad=0.045,
        aspect=20
    )

    if USE_LOG_COLOR:
        tick_raw = np.array(
            [0, 1, 2, 4, 8, 12, 16],
            dtype=float
        )

        tick_pos = np.log1p(
            tick_raw
        )

        valid_ticks = (
            (tick_pos >= vmin)
            & (tick_pos <= vmax)
        )

        tick_raw = tick_raw[
            valid_ticks
        ]

        tick_pos = tick_pos[
            valid_ticks
        ]

        cbar.set_ticks(
            tick_pos
        )

        cbar.set_ticklabels([
            f"{x:.0f}"
            for x in tick_raw
        ])

    cbar.ax.tick_params(
        labelsize=9.2,
        length=3,
        width=0.8,
        pad=2
    )

    cbar.set_label(
        "Mean accessibility",
        fontsize=10.2,
        labelpad=5
    )

    cbar.outline.set_linewidth(
        0.7
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.89,
        top=0.97,
        bottom=0.20
    )

    fig.savefig(
        output_png,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        output_pdf,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)
plot_gdp_intensity_heatmap(
    data_raw=data_raw,
    data_display=data_display,
    vmin=vmin,
    vmax=vmax,
    output_png=OUT_PNG,
    output_pdf=OUT_PDF
)
print("\nSaved:")
print(OUT_PNG)
print(OUT_PDF)