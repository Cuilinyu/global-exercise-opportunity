# Implementation scope and known limitations

| Component | Limitation |
|---|---|
| 02_accessibility/multi_accessibility5.py | Radius-query indices are paired with sorted distances from a separate query; neighbour pairing requires validation before recomputation. |
| calculate_gini in the same script | The Lorenz integration omits the origin; an equal-value, equal-population check returns 0.25 rather than 0. Validate against a weighted pairwise-difference formulation. |
| Facility extraction | The current 137-rule standard differs from the legacy 128-rule no-grass outputs. The literal pes?pallo tag is retained from the reference table and requires source verification. |
| Boundary inputs | clip_by_gaul.py defaults to GAUL 2024 L2, while the manuscript describes 2015; establish the boundary version actually used. |
| Development-PC1 | Vehicle-year selection differs across health scripts; reference samples of 165 and 166 countries produce slightly different scores. Fix the intended year and sample before recomputation. |
| Spatial PCA | Weights agree, but random common samples and independent downsampling use different clipping-estimation procedures. Complete source preprocessing parameters are not available. |
| Composite Gini | Weights have been set to 0.337002/0.333600/0.329398; historical figures are not automatically regenerated. |
| Physical-inactivity diagnostics | Main exports use continent fixed effects, including trend intervals and supplementary summary statistics. Existing historical exports are not automatically regenerated. Table synchronisation writes to target workbooks unless disabled. |
| Continental definitions | Some model files treat Central America separately, whereas descriptive six-continent summaries combine it with North America. |
| Portability | Absolute paths, region-specific defaults, appended CSV outputs and module-level execution require explicit configuration. |
| Country CSEOA bridge | Upstream CSV outputs and downstream XLSX inputs require a documented conversion and matching step. |
| Alternative CPHI models | method_comparation.py provides aggregation and GAM comparisons; its samples and settings should not be assumed identical to the unified main models. |

CPHI construction code is included in 05_health_index/composite health index.py. An earlier check reproduced the supplied 192-country index values. Syntax checks do not establish numerical validity or complete reproducibility. This documentation update does not change scientific algorithms or rerun models.
