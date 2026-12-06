Updated 5km settlement SEOA and national Gini figures, 2026-11-26

Local original script paths have been updated; pre-edit versions are stored in backup/.
Portable versioned renderer files: settlement_SEOA_updated_5km.py and national_Gini_updated_5km.py.
Supply --input and --output-dir explicitly on the server. No model calculation is performed.

Server commands (fyz_zrh environment; limit OMP/BLAS/MKL/NUMEXPR threads to 1 and disable GPU):
python settlement_SEOA_updated_5km.py --input settlement_SEOA_updated_5km.csv --output-dir OUTPUT_DIRECTORY
python national_Gini_updated_5km.py --input country_gini_updated_5km.csv --output-dir OUTPUT_DIRECTORY

Input scope:
- Settlement bars: saved population-weighted means of log1p-transformed, 0.1%/99.9% winsorized H/M/L grids, preserving the old figure data-generation definition. No log transformation of aggregated means. 7 regions x3 intensities x3 settlement types=63 values.
- Gini: 186 unique reviewed country IDs, 558 intensity-specific observations and 186 saved composite Gini observations. Composite values are read directly; obsolete hard-coded PCA weights removed. Global boxplots pool all186 countries, one observation per country; continental distributions keep the saved continent assignment. No population pooling of national Gini coefficients.
- Unclassified settlement population is not reassigned.

Layout: retain nested bar widths and original Gini box/scatter styles; remove redundant intensity tick labels and separate the two legends to avoid overlap. Seed2026 retained for jitter only.
Output: SVG/PDF/PNG. Old data, old generated figures, manuscript figures and Illustrator files have not been overwritten.
Source file SHA-256 values and full definitions: data_manifest.json.
