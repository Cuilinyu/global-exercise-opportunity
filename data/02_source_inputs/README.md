# Source inputs

development contains GDP per capita, urban population share and motor-vehicle inputs. health contains the original life-expectancy, obesity and physical-inactivity tables. sensitivity contains UHC and undernourishment inputs; validation contains HALE and premature NCD mortality. population contains country population density. facility_reference contains the full OSM tag reference table.

Filenames have been standardised in English. Source table values, units, year columns, original headings and encodings are retained. A filename containing 2022 does not imply that every observation is from 2022. Select the actual observation year required by the analysis. hale_data.csv is used for life expectancy in the CPHI construction and should not be relabelled as HALE based on its filename.

The original computational scripts use historical input paths. Configure them to these renamed inputs before execution. The filename mapping is provided in metadata/path_renaming.csv. Third-party reuse is subject to the original providers' terms; no blanket licence is assigned to these inputs.
