#!/usr/bin/env python3
"""Assign country-level accessibility labels for each intensity and count label
combinations.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

INPUT_CSV = Path("/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour/global_national_accessibility_combined(no grass).csv")
OUTPUT_DIR = Path("/home/storageSDA1/fyz_zrh/experience_new/result/accessibility_colour")

INTENSITY_ORDER = [
    "Low_Intensity_Sports",
    "Medium_Intensity_Sports",
    "High_Intensity_Sports",
]


def classify_accessibility(value: float) -> str:
    # Normalized classes: 0-25% L, 25-75% M, 75-100% H.
    if value < 0.25:
        return "L"
    if value < 0.75:
        return "M"
    return "H"


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"未找到输入文件: {INPUT_CSV}")

    country_labels = defaultdict(dict)
    log_values_by_type = defaultdict(list)
    raw_records = []

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"Country", "Type", "Value"}
        missing = required_cols.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"缺少必要字段: {sorted(missing)}")

        for row in reader:
            country = row["Country"].strip()
            facility_type = row["Type"].strip()
            if facility_type not in INTENSITY_ORDER:
                continue

            try:
                score = float(row["Value"])
            except (TypeError, ValueError):
                continue

            log_score = math.log(score)
            raw_records.append((country, facility_type, log_score))
            log_values_by_type[facility_type].append(log_score)

    minmax_by_type = {}
    for facility_type, vals in log_values_by_type.items():
        minmax_by_type[facility_type] = (min(vals), max(vals))

    for country, facility_type, log_score in raw_records:
        min_v, max_v = minmax_by_type[facility_type]
        norm_score = (log_score - min_v) / (max_v - min_v) if max_v > min_v else 0.0
        country_labels[country][facility_type] = classify_accessibility(norm_score)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    country_output = OUTPUT_DIR / "global_national_accessibility_labels_by_country.csv"
    count_output = OUTPUT_DIR / "global_national_accessibility_label_counts.csv"

    label_counter = Counter()
    with country_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "country",
            "low_intensity_class",
            "medium_intensity_class",
            "high_intensity_class",
            "country_label",
        ])

        for country in sorted(country_labels):
            low_label = country_labels[country].get("Low_Intensity_Sports", "NA")
            med_label = country_labels[country].get("Medium_Intensity_Sports", "NA")
            high_label = country_labels[country].get("High_Intensity_Sports", "NA")
            country_label = f"{low_label}-{med_label}-{high_label}"
            writer.writerow([country, low_label, med_label, high_label, country_label])
            label_counter[country_label] += 1

    with count_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["country_label", "count"])
        for label_tuple in product(["L", "M", "H"], repeat=3):
            label = "-".join(label_tuple)
            writer.writerow([label, label_counter.get(label, 0)])

    print(f"已生成: {country_output}")
    print(f"已生成: {count_output}")
    print("\n各标签数量:")
    for label, count in label_counter.most_common():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()