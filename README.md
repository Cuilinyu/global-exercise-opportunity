# Global inequalities in exercise opportunity and their implications for health equity

This repository contains the computational workflow used for assessing global exercise opportunity accessibility, spatial inequalities, and health associations.

## Overview

Exercise opportunity is defined as population-relative accessibility to sports facilities supporting different levels of physical activity intensity.

This repository provides the analysis framework used to quantify global exercise opportunity, evaluate spatial inequalities, and examine associations with population health outcomes.

## Repository contents

The repository will contain the following components:

- `accessibility/`
  - Calculation of sports-facility accessibility using spatial accessibility models.

- `inequality/`
  - Population-weighted inequality assessment and spatial deviation analysis.

- `health_analysis/`
  - Development-adjusted associations between exercise opportunity and health outcomes.

- `visualization/`
  - Code for generating manuscript figures.

## Data availability

The original datasets used in this study are obtained from publicly available sources, including:

- OpenStreetMap sports-facility data
- WorldPop population datasets
- WHO health indicators
- Global socioeconomic datasets

Third-party datasets are not redistributed in this repository. Detailed data sources, preprocessing procedures, and access instructions will be provided before publication.

## Software environment

The analysis was conducted using Python.

Main packages include:

- numpy
- pandas
- geopandas
- rasterio
- scipy
- scikit-learn
- statsmodels
- pygam
- matplotlib

A complete environment specification will be provided in `environment.yml`.

## Reproducibility

The analysis workflow will be organized as sequential scripts covering:

1. Sports-facility data preprocessing
2. Accessibility calculation
3. Composite accessibility construction
4. Spatial inequality analysis
5. Health association modelling
6. Figure generation

## License

The code license will be specified before public release.
