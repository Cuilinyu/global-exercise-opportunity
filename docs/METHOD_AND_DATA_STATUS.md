# Method and data status

## Updated and historical results

The updated 5-km results use the saved common native-grid population weights. The national CSEOA weights are approximately 0.337623, 0.337875 and 0.324502 (H/M/L), with 76.94% explained variance in the first component. Full fitted values are in `data/sensitivity/parameters`. Old fixed weights in archived renderer/model templates are not a replacement for these parameters; adapters inject the current values or load current national CSEOA directly.

The 2026-11-26 robustness revision is retained in `data/paper/audit/robustness_revision_20261126`. It includes the updated UHC sensitivity and obesity-bootstrap evidence. Life-expectancy evidence is outcome/model dependent; predictive improvement after UHC adjustment is not evidence of an independent SEOA association. The bootstrap peak-location distribution includes boundary maxima and must not be described as an interior turning-point confidence interval.

The current manuscript table-cell exports contain display-rounded values. Full-precision analysis tables are retained separately. Earlier staged table assembly or historical source tables can have different numbering and must not be substituted silently.

## Population and boundaries

The global selection covers 186 reviewed countries and territories and 50,760,772 common valid cells. Cross-country duplicate handling and the 74,130 buffer-only cells require separate interpretation: buffer-only status is not itself evidence of an erroneous cell. Duplicate processing did not justify deleting other buffer populations. See the stored input audits and duplicate-resolution records. Country-level native NPY files were not edited during global selection.

Settlement coverage is incomplete. Preserve Unknown labels and their coverage denominators; the reported approximately 99.8605% coverage is not an authorisation to impute the remainder as rural. Diagnosis outputs and recoverability decisions are distinct from an approved repair. China/Taiwan spatial-scope audits and country grouping should be interpreted using the stored source and boundary checks, not assumed settled by task success.

SDI references use positive-accessibility cells within each country, settlement type and activity intensity. Zero-accessibility observations remain in calculations where reference values are valid. CSDI uses its fitted log/PCA/exponential construction and is not a direct ratio of CSEOA to a single mean.

## Computational claims

Only packaging, validation and small synthetic checks were performed for this release. No full global accessibility, SDI, CSEOA or health-model rerun was performed. Relocated source paths change file hashes and invalidate prior code/cache fingerprints. Saved audit hashes refer to their historical sources; do not rewrite them as evidence that a new run was verified.

The Caspian-water-mask and facility-area SVG revisions are included. Map display changes do not modify the analytical national scope or recompute accessibility. Font availability and subsequent Illustrator edits can affect visual appearance.
