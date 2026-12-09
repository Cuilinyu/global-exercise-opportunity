# External spatial inputs

This repository contains code, small reference inputs, small derived tables and the existing derived SEOA/CSEOA/SDI/CSDI GeoTIFFs listed in `metadata/raster_manifest.json`. It excludes native NPY/NPZ arrays, raw provider spatial inputs, GeoPackages, other spatial intermediates, plotting binaries, fonts and operational logs. `metadata/external_assets.csv` records the remaining omitted assets present in the result trees, with their source-relative locations and sizes. The reviewed registry records the raw facility, population and administrative-boundary inputs; it must be reconciled with locally obtained files before calculation.

Required spatial sources include the 2022 Geofabrik/OSM facilities, 2022 WorldPop population counts, the GAUL administrative processing units and 2022 LongNTL/NPP-VIIRS night lights. Obtain them from their providers under the relevant terms. Do not substitute population density for counts or independently resample the population weights without checking the original native grids.

The saved accessibility runs start from the preclassified `classification(no grass)` layers. See [facility input version](METHOD_AND_DATA_STATUS.md#facility-input-version) for the evidence available on their extraction history and the scope of the 137-rule reference classifier.

For downstream-only reproduction, obtain the saved national SEOA arrays, common selection masks, global native population/coordinate arrays and settlement/SDI arrays instead of rerunning 2SFCA. Small snapshots under `data/` do not replace those arrays. Corrected country boundaries and masks are also needed for maps. Natural Earth base-map assets can be obtained through Cartopy; their display geometry does not replace the national boundaries used for numerical statistics.

Historical scripts under `original_models`, `original_maps` and `original_stats` are function/style sources for adapters. Their original path basenames and defaults can refer to legacy inputs; run the current adapters, not these scripts as independent current analyses. `code/preprocessing` and `code/health_index` come from the earlier English reference collection and are labelled as reference routines, not newly verified upstream runs.

Small archived data filenames retain their original source names (including Chinese names) for exact matching by `common.reference`. Code comments and docstrings are English. Scientific field values, country aliases, raw labels and source filenames are not translated arbitrarily.
