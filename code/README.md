# Global exercise opportunity and health: analysis code

This repository contains preprocessing, accessibility, composite-index, spatial-statistics, health-index, GAM and figure scripts for the study of global exercise opportunity and health equity.

## Structure

| Directory | Purpose |
|---|---|
| 01_preprocessing | OSM facility classification, boundary clipping and selected data downloads |
| 02_accessibility | 2SFCA accessibility, national summaries and raster mosaics |
| 03_composite_indices | Spatial PCA, composite SEOA and SDI, national CSEOA |
| 04_spatial_statistics | Settlement classification, SDI and spatial summaries |
| 05_health_index | CPHI construction, alternative aggregation and validation |
| 06_models | Development and health GAMs, curves and trend diagnostics |
| 07_figures | Maps and inequality, settlement and North–South panels |
| 08_diagnostics | CPHI sample diagnostics |
| metadata | Script inventory, dependency information and checksums |

## Installation and configuration

requirements.txt lists dependencies inferred from imports; it is not a tested version lock. Geospatial libraries require compatible GDAL, PROJ and GEOS installations. Some scripts use fcntl and require Linux. No tested environment or runtime benchmark is supplied.

Continent-batch scripts use relative input/output roots and a separate continent parameter; see the batch instructions below. Other scripts retain shortened path settings that should be configured before execution. Bare file settings use filenames such as `input.csv`, without a leading slash, and resolve relative to the working directory or the configured parent directory. Set input and output locations, spatial scope and source years explicitly. Do not batch-import scripts: some execute analyses or create files at module scope. Configure renamed source inputs using the accompanying data package's metadata/path_renaming.csv. Keep the model scripts together, and keep calculate_cseoa_country_population.py with check_CSEOA_country_population.py.

## Continent batches

Run the accessibility script once per continent, from the repository root:

```bash
python code/02_accessibility/multi_accessibility5.py --continent Europe --all
python code/02_accessibility/multi_accessibility5.py --continent Africa --all
python code/02_accessibility/multi_accessibility5.py --continent "North America" --all
```

`--continent` is required. The seven supported batches are Africa, Asia, Central America, Europe, North America, Oceania and South America. `--all` processes countries within the selected batch, not all continents. Use `--list` to inspect country folders or `--country COUNTRY_NAME` to process one country. Override the working roots with `--input-root` and `--output-root`.

The default working input layout for an Africa batch is:

```text
inputs/
  classified_facilities/no_grass/Africa/<country>/
  city_boundaries/Africa/<country>/
  population/worldpop_Africa_2022/<country>/
```

These are configurable working locations; the repository's packaged data remain in their existing directories. Place or link the prepared inputs into this layout, or configure the path templates to match their locations. Existing country aliases and file-selection rules are retained. Central American population inputs use `worldpop_North_America_2022`.

Results are separated by purpose and continent:

```text
outputs/accessibility/no_grass/
  Africa/<country>/
  Europe/<country>/
  summary/country_gini_Africa_summary_new(no grass).txt
  summary/country_gini_Europe_summary_new(no grass).txt
  summary/global_national_accessibility_new(no grass).csv
```

Each continent has its own Gini summary. Country-level accessibility rows from successive batches are appended to the shared global CSV. `07_figures/gini_picture.py` reads the seven Gini summaries from this summary directory.

The classification and GAUL-clipping scripts read `CONTINENT` and `INPUT_ROOT` from environment variables; the values in their configuration blocks are labelled examples. In PowerShell:

```powershell
$env:CONTINENT = "Africa"
$env:INPUT_ROOT = "inputs"
python code/01_preprocessing/clip_by_gaul.py
```

Classification uses `inputs/osm/<continent>/` and writes prepared facility files under `inputs/classified_facilities/<rule_version>/<continent>/`. The current classification script uses `with_grass`; the historical snapshot and the accessibility batch configuration use `no_grass`. Keep these rule versions separate. GAUL clipping reads `inputs/boundaries/GAUL_2024_L2.shp` and `inputs/country_mappings/<continent_with_underscores>_gaul0_name_country.csv`, then writes city boundaries under the selected continent.

`01_preprocessing/date_seperate.py` retains its Senegal/Gambia preprocessing case and country selection. `04_spatial_statistics/urbanrural_accessibility.py` selects a continent and country separately through `CONTINENT` and `COUNTRY`; its defaults are explicitly labelled as the Europe/Turkey example. It reads accessibility rasters from `outputs/accessibility/no_grass/<continent>/<country>/` and writes settlement classes to `outputs/settlement_classification/no_grass/<continent>/<country>/`.

## Workflow

1. Prepare OSM, population, boundary, night-light and country development/health inputs.
2. Classify and clip facilities with 01_preprocessing.
3. Compute intensity-specific accessibility and mosaics with 02_accessibility.
4. Generate settlement classes and SDI with 04_spatial_statistics.
5. Estimate spatial PCA parameters and composite indices with 03_composite_indices; weight_confirm.py currently requires both accessibility and SDI inputs.
6. Produce national indices and spatial summaries.
7. Construct and validate CPHI with 05_health_index.
8. Fit development and health GAMs with 06_models, then export curves and trend diagnostics.
9. Generate the corresponding panels with 07_figures.

These are workflow stages, not an automated pipeline. Consult KNOWN_ISSUES.md before recomputing results. Facility extraction definitions and preprocessing parameter choices can change downstream outputs.

## Main analytical conventions

The facility standard contains 137 rules, including grass. Existing no-grass spatial data were generated using a different rule set. Physical-inactivity main trend exports use continent fixed effects. Composite Gini weights are 0.337002, 0.333600 and 0.329398 for high, medium and low intensity. Changes to these code settings have not automatically regenerated historical results.

export_gam_trend_diagnostics.py can synchronise manuscript workbooks; use --no-sync-tables when only independent diagnostics are required. Two SDI histogram layouts are retained under sdi_publication and sdi_horizontal; select the layout corresponding to the intended figure.

## Availability and attribution

This repository provides an independent copy at https://github.com/Cuilinyu/global-exercise-opportunity. The original manuscript code repository is https://github.com/asnoer-bot/global-exercise-opportunity. This local collection has not been validated end to end in a clean environment. A release DOI, author/contact metadata and licence have not been assigned here. Third-party inputs retain their original terms.
