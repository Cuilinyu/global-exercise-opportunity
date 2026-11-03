# Global exercise opportunity and health: data

This package contains geospatial and country-level data for analyses of sports-facility accessibility, exercise opportunity, spatial inequality and health associations.

## Package structure

| Directory | Contents |
|---|---|
| 01_publication_candidates | Data organised by the four Results sections; start with its README |
| 02_source_inputs | Country-level development, health, population and facility-reference inputs |
| 90_review_required | Alternative and historical outputs retained for provenance; these are not interchangeable with the main analytical data |
| metadata | File inventory, SHA-256 checksums and data dictionary |

## Access and reuse

CSV and XLSX contain tabular data; GeoTIFF contains raster data; GeoJSON contains vector geometries and attributes. Extract ZIP archives while preserving their member paths. Use the coordinate reference system, pixel grid and NoData metadata recorded in each spatial file. Raw input tables retain their original field names and encoding where applicable.

The national_SEOA workbook is the retained country-level SEOA table; its duplicate three-intensity CSV has been removed. Analysis-region GeoPackages are not included. Indicator rasters and tabular regional summaries remain available.

Read DATA_STATUS.md for methodological scope and version distinctions. Internal curation logs are maintained separately from this distribution. Repository identifiers, author/contact information and reuse licences must accompany the deposited release; no DOI or licence is assigned by this local package.
