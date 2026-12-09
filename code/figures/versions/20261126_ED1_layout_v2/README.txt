ED1 layout v2 — 2026-11-26
Changes: equal 0.13 rad gaps between GDP groups; three segments/two internal dividers per bar; CSEOA radial axis restored in High/Medium GDP gap with exact original display transform; group text collision corrected.
Country values, GDP thresholds and country sorting unchanged: 177 total, H=60/M=45/L=72.
Run with existing Python environment:
python one_circle_gdp_groups_v5_layout_v2.py --input PATH_TO_PREPARED_COUNTRY_DATA --output-dir NEW_OUTPUT_DIRECTORY
Only renders existing country values. Does not run any original load_data(), 2SFCA, PCA, SDI or GAM.
Local/server renderer code SHA-256 must match. SVG, PDF, PNG and data/manifest outputs are generated.
