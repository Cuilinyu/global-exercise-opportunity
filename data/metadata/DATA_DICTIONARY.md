# Data dictionary and statistical conventions

| Field or group | Interpretation |
|---|---|
| Country / Standard_Country | Country identifier; names and aliases vary across source tables. Join explicitly, never by row position. |
| Continent / Region | Source grouping; Central America may be separate or included within North America. |
| Type / Exposure | High-, medium-, low-intensity or composite accessibility indicator. |
| Value / CSEOA | Corresponding national score. Composite scores are dimensionless and need not lie in 0–1. |
| total_population | Population recorded for the relevant domain; valid raster population may differ from national totals. |
| Accessibility_weight / SDI_weight | Separate spatial PCA weights for accessibility and SDI. |
| Gini / Composite_Gini | Intensity-specific or weighted composite national Gini. Continental/global composite summaries use equal-country means rather than population weights or a fresh pooled-pixel Gini. |
| population_weighted / spatial_unweighted | Different weighting schemes; population_share and area_share have different denominators. |
| Settlement_type | Rural, suburban/peri-urban or urban, according to the source branch. |
| SDI / Deviation_Index | Deviation from a reference benchmark; interpret with intensity, weighting and valid mask. |
| H_LE / H_Inactivity / H_Obesity | Favourably oriented health components on 0–1 scales; inactivity and obesity are reversed. |
| CHI_distance / CHI_distance_100 | Distance-to-ideal CPHI on 0–1 / 0–100 scales; higher values indicate more favourable health under this definition. |
| CHI_arithmetic / CHI_geometric | Alternative aggregation indices. |
| NS | N: Global North; S: Global South. |
| *_plot / Composite_raw | Archived plotting transforms and their raw scores; do not substitute them for current national CSEOA. |
| *_Data_Year | Actual observation year, which may differ from the filename. |
| Outcome / Exposure | Join keys identifying the health outcome and accessibility indicator. |
| R2 / CV_R2 | Model coefficient of determination / cross-validated R². |

CPHI uses 2021 health inputs. The separate life-expectancy and obesity analyses use 2022 inputs; physical inactivity uses 2021. Units, age groups, sex and standardisation should be read from each source rather than inferred from filenames.

For spatial PCA, valid cells are finite, outside source masks/NoData and shared across the three intensities; population must also be valid and positive. No separate static mask file is required by this documented implementation. Grid alignment remains essential.

Raw third-party field labels and source text are retained to preserve provenance. English filenames and this dictionary provide the distribution's reading interface; these changes do not translate or recode research observations.
