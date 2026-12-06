# Eight global 5-km indicator GeoTIFFs

This directory contains exactly eight global rasters for the current 5-km analysis:

| File | Indicator |
|---|---|
| Global_HSEOA_R05km.tif | High-intensity accessibility |
| Global_MSEOA_R05km.tif | Medium-intensity accessibility |
| Global_LSEOA_R05km.tif | Low-intensity accessibility |
| Global_CSEOA_R05km.tif | Composite accessibility, common 5-km baseline |
| Global_HSDI_R05km.tif | High-intensity spatial deviation index |
| Global_MSDI_R05km.tif | Medium-intensity spatial deviation index |
| Global_LSDI_R05km.tif | Low-intensity spatial deviation index |
| Global_CSDI_R05km.tif | Composite spatial deviation index |

Every file has one band. H/M/L SEOA files select band 3 (5 km) from the existing five-radius global rasters. CSEOA selects band 1 from the existing baseline file; its difference-from-baseline band is not included. The four SDI/CSDI files are byte-identical copies of the existing single-band global files.

For the selected-band exports, data type, dimensions, CRS, transform, NoData and all pixel values are preserved. Only lossless container compression changes. Every exported pixel is compared with its source band. There is no resampling, change to the calculation method or new indicator calculation. No national rasters, other radii or spatial-difference bands are included in this directory.

The raster manifest in metadata records each file's original source-relative location, selected band, dimensions, CRS, transform, data type, NoData, byte size and SHA-256. Transfer checksums and archive CRCs verify file integrity; these checks do not replace the original scientific validation.

Global display maps retain the established nearest-native-centre mapping. Native population-weighted NPY data remain authoritative for statistics. A display raster is not a substitute for the original population weights, selection mask or national statistical boundaries. Zero accessibility and NoData are distinct.

These single-band reuse exports do not replace the full multi-band inputs expected by the sensitivity pipeline. Native NPY data, country rasters and full multi-radius GeoTIFFs remain external.

TIFF files are tracked through Git LFS. The downloadable ZIP contains their full data bytes; ordinary Git objects contain LFS pointers. Run git lfs pull after cloning.
