# Global exercise opportunity and population health

Code, small tables and derived GeoTIFF data for the updated 5-km global sports-facility accessibility study and its 1, 3, 5, 7 and 10-km sensitivity analysis. This distribution was assembled on 29 November 2026 from the completed analysis code, saved outputs and the current manuscript tables. It supersedes the numerical content of the 3 November collection; it does not merge those historical results into the updated results.

## NHB 4.0 update

This branch includes the final NHB 4.0 table snapshots, primary health FDR, Development-PC1 model data, the 186-country Fig. 2e configuration and the later radius extension. See [the NHB 4.0 update](docs/NHB_4_UPDATE.md) and [the 5-km result provenance](docs/METHOD_AND_DATA_STATUS.md#accessibility-and-gini-provenance).

The saved national runs used preclassified `classification(no grass)` facility layers. The 137-tag dictionary reflects a separate extraction standard described in the manuscript. The full extraction history of the saved layers remains unverified. This release supports checks of saved results and selected downstream stages. A complete raw-OSM reconstruction requires the original inputs and classification provenance.

## Contents

| Directory | Purpose |
|---|---|
| `code/accessibility` | Reviewed country matching and exact multi-radius Gaussian 2SFCA |
| `code/cseoa` | Common-grid selection validation, population-weighted PCA, CSEOA and sensitivity statistics |
| `code/duplicates` | Targeted duplicate-resolution and common-mask source routines; require the original audit and native grids |
| `code/paper` | Independent-task 5-km accessibility, settlement, SDI/CSDI, Gini and GAM pipeline |
| `code/robustness` | Targeted UHC and obesity-bootstrap verification |
| `code/figures` | Statistical and spatial renderers, including the latest Caspian and facility-area map revisions |
| `code/tables` | Historical stage-table assembly; see the manuscript numbering map below |
| `code/preprocessing`, `code/health_index` | Earlier English-documented preprocessing and CPHI source routines, retained as references |
| `data/paper` | Small current research outputs, inputs prepared for the models, parameters and audits |
| `data/sensitivity` | Full-precision sensitivity statistics and fitted parameters |
| `data/accessibility` | Reviewed registry and available global integrity summaries |
| `data/manuscript_tables` | Displayed cells from the November manuscript snapshot, exported without recalculation |
| `data/rasters` | Exactly eight single-band global 5-km SEOA/CSEOA/SDI/CSDI GeoTIFFs; see `data/rasters/README.md` |
| `inputs/archive/reference_data` | Small archived socioeconomic, health and mapping inputs; original source names retained |
| `metadata` | Source inventory, excluded spatial assets, checksums and validation results |

## Start here

Linux is required for the schedulers (`fcntl`, `resource`, `/proc`). Small-table inspection and package validation also work on Windows. Use Python 3.11; the numerical packages in `requirements-compute.txt` record the observed calculation environment. Native GDAL/PROJ/GEOS libraries must be compatible with the Python geospatial packages.

```bash
python -m pip install -r requirements-compute.txt
python tools/validate_package.py
python tools/configure.py --seed-results
python tools/run_stage.py accessibility validate
python tools/run_stage.py cseoa validate
python tools/verify_nhb_gini.py
python tools/export_sensitivity_table.py
```

The two `validate` commands use small synthetic fixtures, not global research data. Package validation needs only the Python standard library. `configure` resolves path templates and copies small snapshots to a working output tree without overwriting files. It does not generate missing NPY/TIF files or fit models.

`export_sensitivity_table.py` reconstructs the current Supplementary Table 2 from saved full-precision statistics and checks every displayed cell against the manuscript snapshot. It does not rerun a sensitivity experiment.

## Paths

There are no required workstation or server roots in the active Python code. Paths resolve from `repo_paths.py`, not from a user's home directory. Set `input_root` and `output_root` in `paths.json`, or set `EO_INPUT_ROOT` and `EO_OUTPUT_ROOT`, then run `tools/configure.py` again. Run scientific stages through `tools/run_stage.py` from any directory.

```text
inputs/raw/
  classification(no grass)/<continent>/<country>/*.geojson
  data/city_boundary/<continent>/<country>/*_boundaries.gpkg
  data/pop_data/.../*.tif
  data/LongNTL_2022.tif
outputs/
  SEOA_radius_sensitivity_v1/         # original national NPY and registry
  CSEOA_radius_sensitivity_v1/
    integration_v2/                 # common selection, native arrays, PCA, display products
    duplicate_resolution/
  SEOA_paper_updated_5km_v2/         # updated paper analysis
```

The registry is the authoritative map of the actual input filenames. Preserve its reviewed country scope and unique identifiers. The Ireland alias denotes Ireland. `inputs/raw` and large `outputs` are external to the Git package; do not assume a small-data clone is sufficient to repeat global calculations. See [external data](docs/EXTERNAL_DATA.md).

## GeoTIFF data and Git LFS

The updated distribution includes eight existing global 5-km indicator GeoTIFFs under `data/rasters`. The four SDI/CSDI files are unchanged copies; the four SEOA/CSEOA files are lossless selections of existing 5-km indicator bands. No resampling or indicator recalculation was performed. Git stores pointers to the GeoTIFFs. In a fresh checkout with Git LFS installed, retrieve and verify the payloads with:

```bash
git lfs install
git lfs pull
python tools/validate_package.py --hash
```

Do not upload these large rasters through a normal non-LFS Git commit. `.gitattributes` tracks TIFF files through LFS, and `.gitignore` explicitly permits the packaged raster directory. Account storage and transfer allowances must accommodate the data. Raw providers' spatial datasets and native NPY/NPZ arrays remain external.

## Scientific conventions

- Five search radii and H/M/L intensity classes; exact two-stage 2SFCA with the original Gaussian distance decay, not a substitute approximation.
- A single reviewed global selection and the saved 2SFCA population weights are shared across radii. Valid zero accessibility is retained separately from NoData. Native arrays are authoritative for statistics; resampled GeoTIFFs are display products.
- Shared CSEOA parameters are fitted at 5 km and reused; independent parameters are fitted separately. The 5-km output is shared. Preprocessing thresholds are passed to composition rather than refitted during output.
- National Gini includes all settlement classes within original city-level administrative processing-unit interiors, includes valid zero accessibility, and excludes buffer-only cells. Regional summaries are equal-weight country means, not a pooled regional Gini. Composite Gini combines intensity-specific coefficients rather than applying ordinary Gini to signed CSEOA.
- See [method and data status](docs/METHOD_AND_DATA_STATUS.md) before interpreting unknown settlement labels, country-boundary decisions, SDI, health associations or historical model templates.

## Reproduce a stage

Explicitly supply the external native data first. Inspect each CLI with `--help`. Stage modules can create outputs when imported; do not batch-import the source files.

```bash
# Country matching/approval is preserved in the supplied registry; do not rescan blindly.
python tools/run_stage.py accessibility status
# Explicit single-country calculation, only after providing its inputs:
python tools/run_stage.py accessibility run --country AND --workers 1
# Paper and figure task orchestration (Linux):
python tools/run_stage.py paper --help
python tools/run_stage.py figures --help
python tools/run_stage.py tables --help
```

Do not treat a successful code import or a historical SUCCESS receipt as verification of a newly relocated run. Changes to paths and source hashes invalidate historical cache fingerprints. Fresh runs must create new receipts. No global calculation was rerun for this release.

## Current table numbering

| Current manuscript | Data / historical generator |
|---|---|
| Supplementary Table 2 | Sensitivity; `data/manuscript_tables/Supplementary_Table_2a.csv` and `2b.csv`; full precision in `data/sensitivity` |
| Supplementary Table 3 | Local trend intervals; historical `supplementary_table_2.py` |
| Supplementary Table 4 | Health GAM statistics; historical `supplementary_table_3.py` |

Historical `supplementary_table_4.py` assembles the development GAM table, which is **not** included as a current manuscript table. The sensitivity figure scripts are retained for reproducibility but the current manuscript presents that experiment in Supplementary Table 2 only. Intermediate figure task names `Supp3/4/5` correspond to current Supplementary Figures 1/2/3. Manual Illustrator refinements are not reproduced by the Python renderers.

## Resources and validation

The calculation settings retain 2 country/task processes, 1 numerical-library thread per process, a 32-GiB project budget, a 24-GiB warning threshold, a 12-GiB worker RSS target and at least 128 GiB available system memory. GPU use is disabled. Some original workers additionally use a 15-GiB virtual-address-space ceiling, distinct from RSS. On a smaller machine these safeguards can block a full run; they have not been relaxed by packaging.

See `metadata/validation_report.json` for the checks actually performed. Syntax, paths, comments, registry scope, source transformations and small synthetic numerical tests are distinguishable from a complete external-data rerun.

## Reuse

See [LICENSE_NOTES.md](LICENSE_NOTES.md). Packaging does not assign a new licence to the authors' code or to third-party inputs. Preserve WorldPop, OSM/Geofabrik, GAUL, night-light and health/economic source attribution. A source DOI, final citation and author/contact information should be added when established.


