# Spatial inequality and deviation analysis

This folder contains scripts used to quantify spatial inequalities in exercise opportunity.

## Overview

Although national-level accessibility averages provide an overview of exercise opportunity, they may conceal substantial within-country inequalities.

This folder implements two complementary approaches:

1. Population-weighted spatial inequality assessment
2. Local spatial deviation analysis

---

# 1. Spatial inequality assessment

Population-weighted Gini coefficients are calculated to quantify the degree of inequality in accessibility distribution within countries.

The analysis evaluates:

- country-level inequality
- regional differences
- accessibility differences across facility intensity categories

Outputs:

- country-level Gini coefficients
- regional inequality summaries
- comparative inequality statistics

---

# 2. Spatial deviation index (SDI)

The spatial deviation index identifies local accessibility deficits or surpluses relative to comparable spatial contexts.

The method compares:

- local accessibility values
- national accessibility conditions
- settlement characteristics

The analysis is used to identify:

- under-served regions
- over-served regions
- urban–peri-urban–rural accessibility mismatches

---

# Workflow

## Input

Required datasets:

- accessibility raster layers
- population raster
- administrative boundaries
- settlement classification data

---

## Processing

The workflow includes:

1. Spatial aggregation
2. Population weighting
3. Inequality calculation
4. Local deviation estimation
5. Urban–peri-urban–rural comparison

---

## Outputs

Generated outputs include:

- country-level Gini coefficients
- SDI raster layers
- accessibility deficit/surplus classifications
- settlement-level summaries

---

## Dependencies

Main Python packages:

- numpy
- pandas
- geopandas
- rasterio
- scipy
