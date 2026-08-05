import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 0. 输入输出路径（只改这里）
# ==========================================
CSV_FILE_PATH = r"/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_national_accessibility_combined(no grass).csv"

OUT_DIR = r"/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_distribution_map/test/"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_INTENSITY_PNG = os.path.join(OUT_DIR, "boxscatter_intensity.png")
OUT_INTENSITY_PDF = os.path.join(OUT_DIR, "boxscatter_intensity.pdf")

OUT_COMPOSITE_PNG = os.path.join(OUT_DIR, "boxscatter_composite.png")
OUT_COMPOSITE_PDF = os.path.join(OUT_DIR, "boxscatter_composite.pdf")

# ==========================================
# 1. 全局风格
# ==========================================
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 300
})

# ==========================================
# 2. 参数
# ==========================================
TYPE_MAP = [
    ("Low_Intensity_Sports", "Low"),
    ("Medium_Intensity_Sports", "Medium"),
    ("High_Intensity_Sports", "High")
]

COLORS = {
    "High": "#E45756",
    "Medium": "#66BB6A",
    "Low": "#4DA3FF"
}

POSITIONS = [1, 2, 3]
rng = np.random.default_rng(42)

# ==========================================
# 3. 数据读取
# ==========================================
df = pd.read_csv(CSV_FILE_PATH)
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
df = df.dropna(subset=["Value", "Type"])
df = df[df["Value"] >= 0].copy()

# log transform（保留）
df["Value_log"] = np.log1p(df["Value"])

# ==========================================
# 4. 核心绘图函数：散点 + 箱型图
# ==========================================
def draw_box_scatter(
    ax,
    data,
    pos,
    color,
    scatter_width=0.22,
    box_width=0.22
):
    """
    绘制散点 + 箱型图。
    散点作为背景，箱型图作为主要统计结构。
    """
    data = np.asarray(
        data,
        dtype=float
    )

    data = data[
        np.isfinite(data)
    ]

    if len(data) == 0:
        return

    jitter = rng.normal(
        0,
        scatter_width / 4,
        len(data)
    )

    ax.scatter(
        np.full(
            len(data),
            pos
        ) + jitter,
        data,
        s=7,
        color=color,
        alpha=0.38,
        edgecolor="none",
        zorder=2
    )

    ax.boxplot(
        data,
        positions=[pos],
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(
            facecolor=color,
            alpha=0.42,
            edgecolor="#555555",
            linewidth=0.9
        ),
        medianprops=dict(
            color="#222222",
            linewidth=1.15
        ),
        whiskerprops=dict(
            color="#666666",
            linewidth=0.9
        ),
        capprops=dict(
            color="#666666",
            linewidth=0.9
        ),
        zorder=3
    )
def plot_intensity_boxscatter(
    dataframe,
    out_png,
    out_pdf
):
    """
    High、Medium、Low 三种强度的
    国家级 log(1 + accessibility) 分布。

    针对 Extended Data 多面板图优化：
    - 字体相对于图面明显增大；
    - 保持散点轻、箱型图突出；
    - 不设置图内标题；
    - 统一输出尺寸。
    """
    fig, ax = plt.subplots(
        figsize=(4.25, 2.85),
        dpi=300
    )

    for i, (type_code, label) in enumerate(
        TYPE_MAP
    ):
        data = dataframe.loc[
            dataframe["Type"] == type_code,
            "Value_log"
        ].to_numpy(dtype=float)

        draw_box_scatter(
            ax=ax,
            data=data,
            pos=POSITIONS[i],
            color=COLORS[label],
            scatter_width=0.22,
            box_width=0.24
        )

    ax.set_xticks(POSITIONS)

    ax.set_xticklabels(
        ["Low", "Medium","High" ],
        fontsize=10.5
    )

    ax.set_ylabel(
        r"$\log(1+\mathrm{accessibility})$",
        fontsize=11.2,
        labelpad=7
    )

    ax.set_xlabel("")
    ax.set_title("")

    ymin = max(
        -0.1,
        dataframe["Value_log"].min()
        - 0.05
    )

    ymax = (
        dataframe["Value_log"]
        .quantile(0.995)
        * 1.03
    )

    ax.set_ylim(
        ymin,
        ymax
    )

    ax.grid(False)

    ax.tick_params(
        axis="x",
        labelsize=10.5,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.tick_params(
        axis="y",
        labelsize=10.0,
        length=3.5,
        width=0.9,
        pad=3
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.subplots_adjust(
        left=0.20,
        right=0.985,
        top=0.97,
        bottom=0.20
    )

    fig.savefig(
        out_png,
        dpi=600,
        facecolor="white",
        edgecolor="none"
    )

    fig.savefig(
        out_pdf,
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

plot_intensity_boxscatter(
    dataframe=df,
    out_png=OUT_INTENSITY_PNG,
    out_pdf=OUT_INTENSITY_PDF
)
# ==========================================
# 6. 图2：Composite 可达性分布
# ==========================================
pivot = df.pivot_table(
    index="Country",
    columns="Type",
    values="Value",
    aggfunc="mean"
).reset_index()

pivot = pivot.dropna().copy()

# log transform
for c in ["High_Intensity_Sports",
          "Medium_Intensity_Sports",
          "Low_Intensity_Sports"]:
    pivot[c + "_log"] = np.log1p(pivot[c])

# z-score
for c in ["High_Intensity_Sports_log",
          "Medium_Intensity_Sports_log",
          "Low_Intensity_Sports_log"]:
    std_val = pivot[c].std()
    if std_val == 0 or pd.isna(std_val):
        pivot[c + "_z"] = 0.0
    else:
        pivot[c + "_z"] = (pivot[c] - pivot[c].mean()) / std_val

# composite accessibility（保留你的PCA权重）
comp = (
    0.337002 * pivot["High_Intensity_Sports_log_z"] +
    0.333600 * pivot["Medium_Intensity_Sports_log_z"] +
    0.329398 * pivot["Low_Intensity_Sports_log_z"]
)

# 为了成图更稳，裁剪极端值（仅用于显示）
low, high = np.quantile(comp, [0.01, 0.99])
comp = np.clip(comp, low, high)

pivot["Composite"] = comp

fig, ax = plt.subplots(figsize=(2.9, 3.5))  # 更窄，适合放在 composite 图的右侧

draw_box_scatter(
    ax=ax,
    data=pivot["Composite"].values,
    pos=1,
    color="#6C8DFF",
    scatter_width=0.28,
    box_width=0.24
)

# 坐标与标题
ax.set_xticks([1])
ax.set_xticklabels(["Composite"])
ax.set_ylabel("Composite coefficient")
#ax.set_title("Distribution of country-level composite accessibility", pad=8)

# 样式
ymin = pivot["Composite"].min() - 0.08
ymax = pivot["Composite"].max() + 0.08
ax.set_ylim(ymin, ymax)
ax.grid(False)
ax.tick_params(axis="both", length=3, width=0.8)

plt.tight_layout()
plt.savefig(OUT_COMPOSITE_PNG, dpi=600, bbox_inches="tight")
plt.savefig(OUT_COMPOSITE_PDF, bbox_inches="tight")
plt.close()

# ==========================================
# 7. 输出提示
# ==========================================
print("Saved files:")
print(OUT_INTENSITY_PNG)
print(OUT_INTENSITY_PDF)
print(OUT_COMPOSITE_PNG)
print(OUT_COMPOSITE_PDF)