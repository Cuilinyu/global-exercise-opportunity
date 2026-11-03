# Data scope and provenance

## Analytical distinctions

The 137-entry facility standard and the existing no-grass spatial outputs represent different extraction definitions. The no-grass outputs were generated using a 128-rule classification; they have not been regenerated under the 137-entry definition. Preserve this distinction when reusing facility layers or tracing downstream results.

Country typology labels in corrected_D_HML_reference are ordered by high-, medium- and low-intensity sports. Each letter describes the accessibility class, not the exercise intensity. Original class assignments are retained; the generating quantile thresholds are not supplied.

Global North–South tables use equal country weights. Their archived Composite_raw and *_plot fields are not interchangeable with the national CSEOA workbook. Some supplementary country-classification sources referenced in the original plotting metadata are not included.

The main health trend tables include only the continent-fixed-effect specification for physical inactivity. Alternative model specifications in model or historical files must be selected explicitly rather than by row position.

## Reproducibility scope

The package contains processed spatial inputs, indicator rasters, country tables and model/curve outputs. Complete fixed spatial PCA preprocessing parameters and some Development-PC1 reference-sample parameters are not provided. Raw OSM extracts, night-light snapshots, boundary source/version records and a complete third-party licence catalogue are not supplied here. The release does not claim a tested, end-to-end reproduction from raw sources.

The two analysis_regions.gpkg copies were removed at the project owner's request after local database reads failed. Reproducing the exact regional geometries requires the region-generation code and its boundary inputs.
