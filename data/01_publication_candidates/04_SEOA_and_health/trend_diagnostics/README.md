# GAM association curves and trend data

health contains 16 models: CPHI, Life_Expectancy, Obesity_Rate and Physical_Inactivity_Continent_FE, each evaluated against four SEOA exposures. Physical inactivity uses continent fixed effects. The curve outputs derive from 300 bootstrap replicates.

Files contain country inputs, model summaries, curve grids and derivatives, significant-trend intervals, turning points, distribution summaries and histogram bins. Join models using Outcome and Exposure. These identifiers also distinguish blocks in distribution and histogram tables. Development-model counterparts are stored in the third Results directory under trend_diagnostics/development.

Interpret uncertainty intervals and turning points within the matching outcome, exposure and observed data range. Derivative-based trend intervals do not identify causal thresholds.
