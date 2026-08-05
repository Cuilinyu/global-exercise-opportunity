# Accessibility calculation

This folder contains the scripts used to calculate global exercise opportunity accessibility.

## Overview

Exercise opportunity is quantified as population-relative accessibility to sports facilities supporting different physical activity intensities.

The workflow integrates:
- OpenStreetMap sports-facility data
- Population distribution data
- Spatial accessibility modelling
- Facility intensity classification

Accessibility is calculated separately for:
- Low-intensity physical activity facilities
- Medium-intensity physical activity facilities
- High-intensity physical activity facilities

A composite accessibility index is subsequently constructed by integrating intensity-specific accessibility measures.

---

## Workflow

### 1. Sports facility preprocessing

Scripts in this step:

- extract sports-related features from OpenStreetMap
- classify facilities according to physical activity intensity
- remove irrelevant or duplicated facilities

Input:

- OpenStreetMap facility dataset

Output:

- classified sports-facility point dataset

---

### 2. Spatial accessibility calculation

Accessibility is calculated using a two-step floating catchment area framework with distance decay.

The analysis considers:

- facility supply
- population demand
- travel distance
- distance-decay effects

Outputs include:

- low-intensity accessibility raster
- medium-intensity accessibility raster
- high-intensity accessibility raster

---

### 3. Composite accessibility index

Intensity-specific accessibility layers are standardized and combined to generate an overall exercise opportunity index.

The composite index represents the population-weighted spatial availability of exercise-supporting infrastructure.

---

## Expected inputs

Required datasets:

- Sports facility locations
- Population raster data
- Administrative boundaries
- Distance-decay parameters

---

## Outputs

The scripts generate:

- global accessibility rasters
- country-level accessibility summaries
- population-weighted accessibility statistics

---

## Reproducibility

The scripts require Python 3.x and geospatial analysis packages.

Main dependencies include:

- geopandas
- rasterio
- numpy
- pandas
- scipy
- scikit-learn

Detailed environment specifications will be provided in the root repository.
