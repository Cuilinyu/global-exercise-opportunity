import geopandas as gpd
import pandas as pd
import os
import re
import time
import warnings

# Ignore geometry-operation warnings.
warnings.filterwarnings("ignore")

# 1. Paths
# Europe is an example batch; set CONTINENT to process another continent.
CONTINENT = os.environ.get("CONTINENT", "Europe")
INPUT_ROOT = os.environ.get("INPUT_ROOT", "inputs")
input_folder = os.path.join(INPUT_ROOT, "osm", CONTINENT)
base_output_dir = os.path.join(
    INPUT_ROOT, "classified_facilities", "with_grass", CONTINENT
)

# Output CRS; WGS84 is recommended for GeoJSON.
GLOBAL_OUTPUT_CRS = "EPSG:4326"
# Fallback CRS when automatic detection fails.
FALLBACK_PROCESS_CRS = "EPSG:3857"
# Detect the processing CRS for each country; disabling detection is faster.
USE_AUTO_DETECT_CRS = False
# Fixed processing CRS for fast mode.
FIXED_PROCESS_CRS = "EPSG:3857"
# Skip completed or excluded locations by output name (e.g. Canada, United_States).
SKIP_CITIES = {""}


def log_step(message):
    """Log workflow progress during long-running tasks."""
    print(f"[Workflow] {message}", flush=True)


def normalize_city_name(name):
    """Standardize city names for matching the skip list."""
    return str(name).strip().replace("-", " ").title().replace(" ", "_")


SKIP_CITIES_NORMALIZED = {normalize_city_name(city) for city in SKIP_CITIES}


# 2. Classification rules
# Rules from osm_sport_tags_deepseek(1).csv; sport_rank = 3/2/1.
# High/medium/low: 64/45/28 unique (key, value) rules; 137 in total.
# Retain reference values; verify sport=pes?pallo against the source tag.
# Low intensity includes landuse=grass; this version differs from the no-grass rules.
SPORT_CLASSES = {
    "Medium_Intensity_Sports": {
        ("building", "riding_hall"),
        ("building", "sports_centre"),
        ("building", "sports_hall"),
        ("building", "stadium"),
        ("landuse", "winter_sports"),
        ("leisure", "fitness_centre"),
        ("leisure", "fitness_station"),
        ("leisure", "horse_riding"),
        ("leisure", "ice_rink"),
        ("leisure", "playground"),
        ("leisure", "sports_centre"),
        ("leisure", "stadium"),
        ("leisure", "swimming_pool"),
        ("sport", "aerobics"),
        ("sport", "archery"),
        ("sport", "baseball"),
        ("sport", "bobsleigh"),
        ("sport", "canoe"),
        ("sport", "cricket"),
        ("sport", "curling"),
        ("sport", "cycle_polo"),
        ("sport", "cycling"),
        ("sport", "dance"),
        ("sport", "dragon_boat"),
        ("sport", "equestrian"),
        ("sport", "gaga"),
        ("sport", "golf"),
        ("sport", "gymnastics"),
        ("sport", "horse_racing"),
        ("sport", "miniature_golf"),
        ("sport", "obstacle_course"),
        ("sport", "pole_dance"),
        ("sport", "powerlifting"),
        ("sport", "running"),
        ("sport", "sailing"),
        ("sport", "scuba_diving"),
        ("sport", "shot-put"),
        ("sport", "softball"),
        ("sport", "surfing"),
        ("sport", "swimming"),
        ("sport", "table_tennis"),
        ("sport", "weightlifting"),
        ("sport", "windsurfing"),
        ("sport", "wrestling"),
        ("sport", "zurkhaneh_sport"),
    },
    "High_Intensity_Sports": {
        ("sport", "aikido"),
        ("sport", "american_football"),
        ("sport", "athletics"),
        ("sport", "australian_football"),
        ("sport", "badminton"),
        ("sport", "bandy"),
        ("sport", "basketball"),
        ("sport", "beachvolleyball"),
        ("sport", "biathlon"),
        ("sport", "bmx"),
        ("sport", "boxing"),
        ("sport", "bullfighting"),
        ("sport", "canadian_football"),
        ("sport", "crossfit"),
        ("sport", "fencing"),
        ("sport", "field_hockey"),
        ("sport", "fitness"),
        ("sport", "five-a-side"),
        ("sport", "floorball"),
        ("sport", "football"),
        ("sport", "four_square"),
        ("sport", "futnet"),
        ("sport", "futsal"),
        ("sport", "gaelic_games"),
        ("sport", "handball"),
        ("sport", "hapkido"),
        ("sport", "hiking"),
        ("sport", "hockey"),
        ("sport", "ice_hockey"),
        ("sport", "ice_skating"),
        ("sport", "judo"),
        ("sport", "karate"),
        ("sport", "kickboxing"),
        ("sport", "lacrosse"),
        ("sport", "netball"),
        ("sport", "orienteering"),
        ("sport", "paddle_tennis"),
        ("sport", "padel"),
        ("sport", "paintball"),
        ("sport", "parkour"),
        ("sport", "pes?pallo"),
        ("sport", "pickleball"),
        ("sport", "racquet"),
        ("sport", "roller_skating"),
        ("sport", "rowing"),
        ("sport", "rugby_league"),
        ("sport", "rugby_union"),
        ("sport", "seatball"),
        ("sport", "skateboard"),
        ("sport", "skating"),
        ("sport", "ski_jumping"),
        ("sport", "skiing"),
        ("sport", "soccer"),
        ("sport", "squash"),
        ("sport", "sumo"),
        ("sport", "table_soccer"),
        ("sport", "taekwondo"),
        ("sport", "tennis"),
        ("sport", "teqball"),
        ("sport", "toboggan"),
        ("sport", "trampoline"),
        ("sport", "ultimate"),
        ("sport", "volleyball"),
        ("sport", "water_polo"),
    },
    "Low_Intensity_Sports": {
        ("landuse", "grass"),
        ("landuse", "recreation_ground"),
        ("leisure", "dance"),
        ("leisure", "disc_golf_course"),
        ("leisure", "dog_park"),
        ("leisure", "garden"),
        ("leisure", "miniature_golf"),
        ("leisure", "paddling_pool[en]"),
        ("leisure", "park"),
        ("leisure", "pitch"),
        ("leisure", "water_park"),
        ("sport", "10pin"),
        ("sport", "9pin"),
        ("sport", "billiards"),
        ("sport", "boules"),
        ("sport", "croquet"),
        ("sport", "ice_stock"),
        ("sport", "korfball"),
        ("sport", "krachtbal"),
        ("sport", "laser_tag"),
        ("sport", "martial_arts"),
        ("sport", "pelota"),
        ("sport", "pilates"),
        ("sport", "safety_training"),
        ("sport", "ultralight_aviation"),
        ("sport", "wakeboarding"),
        ("sport", "water_ski"),
        ("sport", "yoga"),
    },
}

PRIORITY_ORDER = [
    "High_Intensity_Sports",
    "Medium_Intensity_Sports",
    "Low_Intensity_Sports",
]

PRIORITY_INDEX = {cls: idx for idx, cls in enumerate(PRIORITY_ORDER)}
TAG_COLUMNS = sorted({key for items in SPORT_CLASSES.values() for key, _ in items})


READ_COLUMNS = ["geometry"] + TAG_COLUMNS


def split_tag_values(raw_value):
    """Split and normalize semicolon-separated OSM tag values."""
    if pd.isna(raw_value):
        return []
    normalized = str(raw_value).strip().lower()
    if not normalized:
        return []
    parts = [part.strip() for part in normalized.split(";")]
    return [part for part in parts if part]


def read_layer_optimized(file_path, layer):
    """Read selected columns when supported; otherwise use the default reader."""
    try:
        return gpd.read_file(file_path, layer=layer, columns=READ_COLUMNS)
    except Exception:
        return gpd.read_file(file_path, layer=layer)


def classify_by_tags(row):
    """Match tags row by row and return the highest-priority class."""
    for cls in PRIORITY_ORDER:
        rule_set = SPORT_CLASSES[cls]
        for col in TAG_COLUMNS:
            if col not in row or pd.isna(row[col]):
                continue
            for val in split_tag_values(row[col]):
                if (col, val) in rule_set:
                    return cls
    return None


def ensure_wgs84(gdf):
    """Convert to geographic coordinates before estimating the UTM CRS."""
    if gdf.crs is None:
        gdf = gdf.set_crs(GLOBAL_OUTPUT_CRS)
    if gdf.crs.to_string() != GLOBAL_OUTPUT_CRS:
        gdf = gdf.to_crs(GLOBAL_OUTPUT_CRS)
    return gdf


def detect_processing_crs(file_path, layers):
    """Select a local UTM CRS; fall back to EPSG:3857 if detection fails."""
    for layer in layers:
        try:
            sample = gpd.read_file(file_path, layer=layer)
            if sample.empty:
                continue
            sample = sample[sample.geometry.notna()]
            if sample.empty:
                continue

            sample = ensure_wgs84(sample)
            estimated = sample.estimate_utm_crs()
            if estimated is not None:
                return estimated.to_string()
        except Exception:
            continue
    return FALLBACK_PROCESS_CRS


def resolve_processing_crs(file_path, layers):
    """Return the fixed or automatically detected processing CRS."""
    if USE_AUTO_DETECT_CRS:
        return detect_processing_crs(file_path, layers), "auto-detected"
    return FIXED_PROCESS_CRS, "fixed"


def to_geo_df(df_like, crs):
    return gpd.GeoDataFrame(df_like, geometry="geometry", crs=crs)


# 3. Batch processing
layers_to_read = ["multipolygons"]
pbf_files = [f for f in os.listdir(input_folder) if f.endswith(".pbf")]
total_files = len(pbf_files)

log_step(f"Input folder: {input_folder}")
log_step(f"Output folder: {base_output_dir}")
log_step(f"Found {total_files} .pbf files")
if USE_AUTO_DETECT_CRS:
    log_step("CRS mode: auto-detect per file")
else:
    log_step(f"CRS mode: fixed {FIXED_PROCESS_CRS} (fast mode)")

if total_files == 0:
    log_step("No input files found. Please check input_folder path.")

processed_files = 0
created_geojson_files = 0

for idx, pbf_file in enumerate(pbf_files, start=1):
    # Identify city names.
    city_t0 = time.perf_counter()
    log_step(f"[{idx}/{total_files}] Start processing file: {pbf_file}")

    match = re.match(r"^(.*?)(?=-\d|\d)", pbf_file)
    if match:
        city_prefix = match.group(1).strip("-")
    else:
        city_prefix = pbf_file.split(".")[0]

    city_display = normalize_city_name(city_prefix)

    if city_display in SKIP_CITIES_NORMALIZED:
        log_step(f"[{idx}/{total_files}] Skip completed city: {city_display} ({pbf_file})")
        continue

    file_path = os.path.join(input_folder, pbf_file)

    log_step(f"[{idx}/{total_files}] Resolving processing CRS")
    process_crs, crs_mode = resolve_processing_crs(file_path, layers_to_read)
    print(f"\nProcessing: {pbf_file} -> Prefix: {city_display}", flush=True)
    print(f"  - Process CRS ({crs_mode}): {process_crs}", flush=True)

    all_features = []
    layer_total_seconds = 0.0
    classify_total_seconds = 0.0

    for layer in layers_to_read:
        log_step(f"[{idx}/{total_files}] Reading layer: {layer}")
        layer_t0 = time.perf_counter()
        try:
            gdf = read_layer_optimized(file_path, layer)
            layer_read_seconds = time.perf_counter() - layer_t0
            if gdf.empty:
                log_step(
                    f"[{idx}/{total_files}] Layer {layer}: empty after read ({layer_read_seconds:.2f}s)"
                )
                continue

            candidate_columns = [col for col in TAG_COLUMNS if col in gdf.columns]
            if not candidate_columns:
                log_step(
                    f"[{idx}/{total_files}] Layer {layer}: no tag columns ({layer_read_seconds:.2f}s)"
                )
                continue

            candidate_mask = gdf[candidate_columns].notna().any(axis=1)
            if not candidate_mask.any():
                log_step(
                    f"[{idx}/{total_files}] Layer {layer}: no candidate rows ({layer_read_seconds:.2f}s)"
                )
                continue

            gdf = gdf.loc[candidate_mask].copy()
            classify_t0 = time.perf_counter()
            gdf["sport_class"] = gdf.apply(classify_by_tags, axis=1)
            classify_seconds = time.perf_counter() - classify_t0
            gdf_sports = gdf[gdf["sport_class"].notna()].copy()
            if gdf_sports.empty:
                log_step(
                    f"[{idx}/{total_files}] Layer {layer}: 0 matched, read={layer_read_seconds:.2f}s, classify={classify_seconds:.2f}s"
                )
                continue

            gdf_sports = ensure_wgs84(gdf_sports)
            if gdf_sports.crs.to_string() != process_crs:
                gdf_sports = gdf_sports.to_crs(process_crs)

            all_features.append(gdf_sports)
            layer_total_seconds += layer_read_seconds
            classify_total_seconds += classify_seconds
            log_step(
                f"[{idx}/{total_files}] Layer {layer}: matched={len(gdf_sports)}, read={layer_read_seconds:.2f}s, classify={classify_seconds:.2f}s"
            )
        except Exception:
            continue

    if not all_features:
        log_step(f"[{idx}/{total_files}] No matched sports features, skip file")
        continue

    post_t0 = time.perf_counter()
    log_step(f"[{idx}/{total_files}] Running geometry post-processing")
    gdf_combined = to_geo_df(pd.concat(all_features, ignore_index=True), process_crs)

    # 4. Process geometries
    res = {}
    for cls in PRIORITY_ORDER:
        res[cls] = gdf_combined[gdf_combined["sport_class"] == cls].copy()

    def get_poly(gdf):
        return gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]

    def get_other(gdf):
        return gdf[~gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]

    f_poly = get_poly(res["High_Intensity_Sports"])
    g_poly = get_poly(res["Medium_Intensity_Sports"])
    if not f_poly.empty and not g_poly.empty:
        g_poly = gpd.overlay(g_poly, f_poly, how="difference")
    final_grounds = to_geo_df(
        pd.concat([g_poly, get_other(res["Medium_Intensity_Sports"])], ignore_index=True),
        process_crs,
    )

    hard_mask = to_geo_df(
        pd.concat([get_poly(res["High_Intensity_Sports"]), get_poly(final_grounds)], ignore_index=True),
        process_crs,
    )
    p_poly = get_poly(res["Low_Intensity_Sports"])
    if not hard_mask.empty and not p_poly.empty:
        p_poly = gpd.overlay(p_poly, hard_mask, how="difference")
    final_public = to_geo_df(
        pd.concat([p_poly, get_other(res["Low_Intensity_Sports"])], ignore_index=True),
        process_crs,
    )
    post_seconds = time.perf_counter() - post_t0
    log_step(
        f"[{idx}/{total_files}] Geometry post-processing done in {post_seconds:.2f}s"
    )

    # 5. Format output
    export_t0 = time.perf_counter()
    city_output_dir = os.path.join(base_output_dir, city_display)
    os.makedirs(city_output_dir, exist_ok=True)
    log_step(f"[{idx}/{total_files}] Exporting GeoJSON to: {city_output_dir}")

    output_map = {
        "High_Intensity_Sports": res["High_Intensity_Sports"],
        "Medium_Intensity_Sports": final_grounds,
        "Low_Intensity_Sports": final_public,
    }

    combined_list = []
    for cls_name, data in output_map.items():
        if data.empty:
            continue

        filename = f"{cls_name}.geojson"
        out_path = os.path.join(city_output_dir, filename)

        if data.crs is None:
            data = data.set_crs(process_crs)
        data_export = data.to_crs(GLOBAL_OUTPUT_CRS)

        data_export.to_file(out_path, driver="GeoJSON")
        print(f"  ✓ Created: {os.path.join(city_display, filename)}", flush=True)
        combined_list.append(data_export)
        created_geojson_files += 1

    if combined_list:
        all_output = to_geo_df(pd.concat(combined_list, ignore_index=True), GLOBAL_OUTPUT_CRS)
        all_out_path = os.path.join(city_output_dir, "all_optimized.geojson")
        all_output.to_file(all_out_path, driver="GeoJSON")
        print(f"  ✓ Created: {os.path.join(city_display, 'all_optimized.geojson')}", flush=True)
        created_geojson_files += 1

    export_seconds = time.perf_counter() - export_t0
    city_seconds = time.perf_counter() - city_t0
    log_step(
        f"[{idx}/{total_files}] Stage timing: read={layer_total_seconds:.2f}s, classify={classify_total_seconds:.2f}s, post={post_seconds:.2f}s, export={export_seconds:.2f}s"
    )

    processed_files += 1
    log_step(f"[{idx}/{total_files}] Completed file: {pbf_file} (total {city_seconds:.2f}s)")

log_step(f"All done. Processed files: {processed_files}/{total_files}")
log_step(f"Total created GeoJSON files: {created_geojson_files}")
print("\nDone!", flush=True)
