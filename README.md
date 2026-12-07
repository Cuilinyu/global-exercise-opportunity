# Global exercise opportunity and health

> **NHB 4.0 manuscript:** Start with the [NHB 4.0 reproducibility branch](https://github.com/Cuilinyu/global-exercise-opportunity/tree/nhb-reproducibility-update). It identifies the server calculation used for the manuscript's 5-km results, the saved national Gini coefficients and their PCA weights, and the facility input used for those runs. This branch preserves the earlier collection and its [known implementation issues](code/KNOWN_ISSUES.md). See the [NHB 4.0 provenance notes](https://github.com/Cuilinyu/global-exercise-opportunity/blob/nhb-reproducibility-update/docs/METHOD_AND_DATA_STATUS.md#accessibility-and-gini-provenance) for the current analysis and its scope.

This repository is an independent copy of [the original repository](https://github.com/asnoer-bot/global-exercise-opportunity), based on revision `f7d8ee6`. Subsequent changes are maintained separately.

Code and data for geospatial and country-level analyses of sports-facility accessibility, spatial inequality, development context and health associations.

## Repository contents

| Directory | Contents |
|---|---|
| [code](code/README.md) | Preprocessing, 2SFCA accessibility, PCA composites, spatial statistics, CPHI, GAMs and figures |
| [data](data/README.md) | Main Results data, source inputs and labelled historical alternatives |
| [docs](docs/UPLOAD.md) | Upload, retrieval and reuse instructions |
| metadata | Unified file manifest, checksums and large-file inventory |
| tools | Lightweight package validation |

## Results data

1. [Global SEO patterns](data/01_publication_candidates/01_global_SEO_patterns/README.md)
2. [Within-country inequality](data/01_publication_candidates/02_within_country_inequality/README.md)
3. [SEOA and development](data/01_publication_candidates/03_SEOA_and_development/README.md)
4. [SEOA and health](data/01_publication_candidates/04_SEOA_and_health/README.md)

## Download

Install Git and Git LFS before cloning. Spatial files and archives are stored through Git LFS; downloading only Git pointer files does not retrieve the data.

```bash
git lfs install
git clone https://github.com/Cuilinyu/global-exercise-opportunity.git
cd global-exercise-opportunity
git lfs pull
```

Repository availability depends on the actual upload; this local distribution alone does not establish that the remote files are available.

## Use

Read [code/README.md](code/README.md) for dependencies, execution stages and path configuration. Continent-batch scripts use configurable relative input/output roots and a separate continent parameter; see the batch instructions in code/README.md. Configure remaining shortened path settings before execution. [data/metadata/DATA_DICTIONARY.md](data/metadata/DATA_DICTIONARY.md) describes common fields and statistical scales. [data/DATA_STATUS.md](data/DATA_STATUS.md) and [code/KNOWN_ISSUES.md](code/KNOWN_ISSUES.md) document material analytical distinctions and implementation limitations.

Validate the packaged files without fitting models:

```bash
python tools/validate_package.py
python tools/validate_package.py --hash
```

The first check verifies file presence, byte sizes and Python syntax. The second additionally reads all files to verify SHA-256 checksums and may take substantially longer.

## Attribution and reuse

Original source identifiers and data provenance are retained in the nested metadata and unified manifest. Raw third-party labels and source encodings are preserved. See [LICENSE_NOTES.md](LICENSE_NOTES.md): no new code or third-party data licence is assigned by this packaging step. Release DOI, author/contact metadata and the final manuscript citation must be added when established.

This collection includes existing no-grass facility outputs and a separate 137-entry extraction standard. These definitions are not interchangeable. Packaging and documentation changes do not regenerate scientific results or establish that all data were produced under the current code settings.
