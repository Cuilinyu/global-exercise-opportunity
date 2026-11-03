from pathlib import Path
import base64
import re


BASE = Path("/mnt/orico2/fyz_zrh/experience_new")

WORLD_SVG = (
    BASE
    / "result/total_sports_facility_ratio/"
      "Total_Sports_Facility_Area_Ratio.svg"
)

CHINA_SVG = (
    BASE
    / "data/china_standard_converted.svg"
)

OUTPUT_SVG = (
    BASE
    / "result/total_sports_facility_ratio/"
      "Total_Sports_Facility_Area_Ratio_ChinaStandard.svg"
)


# ============================================================
# 中国标准地图插图的位置
#
# 都是相对于整张图的比例：
# X/Y 控制位置
# W/H 控制大小
# ============================================================

X_RATIO = 0.745
Y_RATIO = 0.535

W_RATIO = 0.205
H_RATIO = 0.285


def get_viewbox(svg_text):
    """获取全球 SVG 的画布尺寸。"""

    m = re.search(
        r'viewBox=["\']([^"\']+)["\']',
        svg_text
    )

    if not m:
        raise ValueError("全球 SVG 中没有找到 viewBox")

    return list(
        map(float, m.group(1).split())
    )


def svg_to_base64(path):
    """把中国 SVG 嵌入最终 SVG，避免外部文件依赖。"""

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("ascii")

    return (
        "data:image/svg+xml;base64,"
        + encoded
    )


def main():

    if not WORLD_SVG.exists():
        raise FileNotFoundError(
            f"找不到全球图：\n{WORLD_SVG}"
        )

    if not CHINA_SVG.exists():
        raise FileNotFoundError(
            f"找不到中国标准地图：\n{CHINA_SVG}"
        )

    world = WORLD_SVG.read_text(
        encoding="utf-8"
    )

    x0, y0, width, height = get_viewbox(world)

    # 根据整个画布比例确定位置
    x = x0 + width * X_RATIO
    y = y0 + height * Y_RATIO
    w = width * W_RATIO
    h = height * H_RATIO

    china_uri = svg_to_base64(
        CHINA_SVG
    )

    inset = f"""

<!-- ====================================================== -->
<!-- Official China standard-map inset                     -->
<!-- ====================================================== -->

<g id="china_standard_map">

    <!-- 白色底板 -->
    <rect
        x="{x}"
        y="{y}"
        width="{w}"
        height="{h}"
        rx="2"
        ry="2"
        fill="#FFFFFF"
        fill-opacity="0.96"
        stroke="#777777"
        stroke-width="0.7"
    />

    <!-- 中国标准地图 -->
    <image
        x="{x + w * 0.02}"
        y="{y + h * 0.02}"
        width="{w * 0.96}"
        height="{h * 0.96}"
        preserveAspectRatio="xMidYMid meet"
        href="{china_uri}"
    />

</g>
"""

    pos = world.rfind("</svg>")

    if pos < 0:
        raise ValueError("SVG 文件结构异常")

    result = (
        world[:pos]
        + inset
        + world[pos:]
    )

    OUTPUT_SVG.write_text(
        result,
        encoding="utf-8"
    )

    print("\n✅ 完成")
    print(OUTPUT_SVG)


if __name__ == "__main__":
    main()