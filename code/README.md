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

File-path settings retain only the filename and extension with a leading backslash (for example, `r"\input.csv"`); directory settings retain only the final directory name. On Windows, a leading backslash resolves from the current drive root. Set input and output locations, spatial scope and source years before execution. Do not batch-import scripts: some execute analyses or create files at module scope. Configure renamed source inputs using the accompanying data package's metadata/path_renaming.csv. Keep the model scripts together, and keep calculate_cseoa_country_population.py with check_CSEOA_country_population.py.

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

The manuscript identifies https://github.com/asnoer-bot/global-exercise-opportunity as its code repository. This local collection has not been validated end to end in a clean environment. A release DOI, author/contact metadata and licence have not been assigned here. Third-party inputs retain their original terms.
