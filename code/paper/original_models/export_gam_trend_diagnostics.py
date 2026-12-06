#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"Export GAM trend diagnostics for Results 3.3/3.4. Reuse\nload_and_prepare()/load_and_merge() from the five plotting scripts. Save health and\ndevelopment outputs under OUTPUT_ROOT/health/ and OUTPUT_ROOT/development/. Outputs\ninclude N, R², CV-R², EDF, AIC/GCV, curve grids, first derivatives with bootstrap 95%\nconfidence intervals, supported increasing/decreasing intervals, extrema, turning\npoints, P05/P10/P25/P50/P75/P90/P95, means, standard deviations, ranges, histogram\ncounts and country-level model data. Also export development-variable contributions and\nupdate Supplementary Tables 4, 5 (A/B) and 6. Health analyses cover composite and high-,\nmedium- and low-intensity accessibility. Diagnose GDP, urbanization and vehicle\nownership within the original multivariable development model. A trend interval requires\nthe derivative's bootstrap 95% confidence interval to exclude zero.\n"

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path

import os
import sys
import importlib.util
import warnings
import argparse
import json
import shutil
from datetime import datetime
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import re
from xml.sax.saxutils import escape
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# =============================================================================
# 1. Configuration
# =============================================================================

# Place this script alongside the five source plotting scripts.
# Find source scripts by keywords rather than exact filenames.
# Allow spaces and suffixes such as (1) or (2).
SCRIPT_DIR = Path(__file__).resolve().parent

def find_source_script(keyword):
    candidates = [
        p for p in SCRIPT_DIR.glob("*.py")
        if keyword.lower() in p.name.lower()
        and "export_gam_trend_diagnostics" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"在 {SCRIPT_DIR} 中找不到包含关键词 {keyword!r} 的 Python 文件。"
        )
    # If several candidates match, prefer the shortest filename.
    candidates = sorted(candidates, key=lambda p: (len(p.name), p.name.lower()))
    if len(candidates) > 1:
        print(f"[warning] {keyword} 找到多个候选，使用：{candidates[0].name}")
        for extra in candidates[1:]:
            print(f"          其他候选：{extra.name}")
    return candidates[0]

SCRIPT_CPHI = find_source_script("SEO_to_CPHI_distance")
SCRIPT_LIFE = find_source_script("SEO_to_life_expectancy")
SCRIPT_OBESITY = find_source_script("SEO_to_obesity")
SCRIPT_INACTIVITY = find_source_script("SEO_to_physical_inactivity")
SCRIPT_DEVELOPMENT = find_source_script("development_conditions_to_SEO")

OUTPUT_ROOT = SCRIPT_DIR.parents[2] / "Codex工作区" / "GAM_trend_diagnostics"
HEALTH_DIR = OUTPUT_ROOT / "health"
DEVELOPMENT_DIR = OUTPUT_ROOT / "development"
TABLE_DIR = SCRIPT_DIR.parents[2] / "论文初稿英语" / "论文表格"
# Use the continent fixed-effects model for all physical inactivity diagnostics.
TABLE4_INACTIVITY_OUTCOME = "Physical_Inactivity_Continent_FE"

# Analyze composite and high-, medium- and low-intensity accessibility for all four health outcomes.
HEALTH_ACCESS_TYPES = [
    "Composite_Accessibility",
    "High_Intensity_Sports_accessibility",
    "Medium_Intensity_Sports_accessibility",
    "Low_Intensity_Sports_accessibility",
]

# Display scales for smooth terms; retain predictor order and model specification.
DEVELOPMENT_EXPOSURES = [
    ("Log_GDP", "exp"),
    ("Urbanization_Rate", "identity"),
    ("Log_Vehicle", "expm1"),
]

# Curve-grid resolution; more points give finer interval estimates.
GRID_N = 301

# Bootstrap replicates: 300-500 for final estimates; 100 for a trial run.
BOOTSTRAP_N = 300
BOOTSTRAP_RANDOM_STATE = 20260927

# Identify local trend intervals and turning points only within the P05-P95 predictor range
# to reduce tail instability driven by a small number of extreme countries.
CORE_Q_LOW = 0.05
CORE_Q_HIGH = 0.95

# Minimum consecutive grid points for a supported trend interval.
MIN_INTERVAL_POINTS = 6

# Histogram bin count; source figures generally use 35.
HIST_BINS = 35

# Cross-validation settings for cross-validated R²; inherit source settings where available.
DEFAULT_CV_FOLDS = 5
DEFAULT_CV_RANDOM_STATE = 42


# =============================================================================
# 2. Dynamically import source plotting scripts
# =============================================================================

def load_module(module_name, path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到原始分析脚本：{path}\n"
            "请把新脚本与 5 份原代码放在同一文件夹，或修改顶部 SCRIPT_* 路径。"
        )

    spec = importlib.util.spec_from_file_location(module_name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# 3. Shared statistical utilities
# =============================================================================

def safe_float(x):
    try:
        arr = np.asarray(x, dtype=float).ravel()
        return float(arr[0]) if arr.size else np.nan
    except Exception:
        return np.nan


def quantile_summary(values, analysis_group, variable, scale="original"):
    s = pd.Series(values, dtype="float64").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None

    q = s.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "Analysis_Group": analysis_group,
        "Variable": variable,
        "Scale": scale,
        "N": int(s.size),
        "Mean": float(s.mean()),
        "SD": float(s.std(ddof=1)) if s.size > 1 else np.nan,
        "Min": float(s.min()),
        "P05": float(q.loc[0.05]),
        "P10": float(q.loc[0.10]),
        "P25": float(q.loc[0.25]),
        "Median": float(q.loc[0.50]),
        "P75": float(q.loc[0.75]),
        "P90": float(q.loc[0.90]),
        "P95": float(q.loc[0.95]),
        "Max": float(s.max()),
    }


def histogram_rows(values, analysis_group, variable, bins=HIST_BINS, scale="original"):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return []

    counts, edges = np.histogram(arr, bins=bins)
    rows = []
    for i, count in enumerate(counts):
        rows.append({
            "Analysis_Group": analysis_group,
            "Variable": variable,
            "Scale": scale,
            "Bin_Index": i + 1,
            "Bin_Left": float(edges[i]),
            "Bin_Right": float(edges[i + 1]),
            "Bin_Center": float((edges[i] + edges[i + 1]) / 2),
            "Count": int(count),
            "Share_Pct": float(count / arr.size * 100.0),
        })
    return rows


def gam_term_edf(gam, term_idx=0):
    try:
        edof_per_coef = np.asarray(gam.statistics_.get("edof_per_coef", []), dtype=float)
        coef_idx = np.asarray(gam.terms.get_coef_indices(term_idx), dtype=int)
        coef_idx = coef_idx[(coef_idx >= 0) & (coef_idx < len(edof_per_coef))]
        return float(np.nansum(edof_per_coef[coef_idx])) if coef_idx.size else np.nan
    except Exception:
        return np.nan


def gam_term_p(gam, term_idx=0):
    try:
        vals = gam.statistics_.get("p_values", [])
        return float(vals[term_idx]) if term_idx < len(vals) else np.nan
    except Exception:
        return np.nan


def cv_predictions(X, y, fit_factory, folds=5, random_state=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_splits = min(int(folds), len(y))
    if n_splits < 3:
        return np.full(len(y), np.nan)

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pred = np.full(len(y), np.nan)
    for tr, te in splitter.split(X):
        try:
            model = fit_factory(X[tr], y[tr])
            pred[te] = model.predict(X[te])
        except Exception:
            continue
    return pred


def model_summary(gam, X, y, fit_factory, analysis_group, outcome, exposure,
                  cv_folds=5, cv_random_state=42, term_idx=0):
    pred = gam.predict(X)
    cv_pred = cv_predictions(X, y, fit_factory, cv_folds, cv_random_state)
    cv_valid = np.isfinite(cv_pred) & np.isfinite(y)

    stats = gam.statistics_
    return {
        "Analysis_Group": analysis_group,
        "Outcome": outcome,
        "Exposure": exposure,
        "N": int(len(y)),
        "R2": float(r2_score(y, pred)),
        "CV_R2": float(r2_score(y[cv_valid], cv_pred[cv_valid])) if cv_valid.sum() >= 3 else np.nan,
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "AIC": safe_float(stats.get("AIC", np.nan)),
        "GCV": safe_float(stats.get("GCV", np.nan)),
        "EDF_Total": safe_float(stats.get("edof", np.nan)),
        "EDF_Exposure": gam_term_edf(gam, term_idx),
        "P_Exposure": gam_term_p(gam, term_idx),
    }


def make_eval_matrix(x_grid, X_reference, term_idx=0):
    X_reference = np.asarray(X_reference, dtype=float)
    medians = np.nanmedian(X_reference, axis=0)
    X_eval = np.tile(medians, (len(x_grid), 1))
    X_eval[:, term_idx] = x_grid
    return X_eval


def partial_curve_on_grid(gam, x_grid, X_reference, y, center_style="center", term_idx=0):
    'Diagnose one smooth term while holding other predictors at their medians.'
    X_eval = make_eval_matrix(x_grid, X_reference, term_idx=term_idx)
    effect = np.asarray(gam.partial_dependence(term=term_idx, X=X_eval), dtype=float)

    if center_style == "no_center":
        # CPHI display scale: mean(y) + partial effect.
        curve = np.nanmean(y) + effect
    else:
        # Display scales used by the life expectancy, obesity, inactivity and development scripts.
        # effect - mean(effect) + mean(y)
        curve = effect - np.nanmean(effect) + np.nanmean(y)
    return curve


def transform_y(curve, y_transform):
    curve = np.asarray(curve, dtype=float)
    if y_transform == "exp":
        return np.exp(curve)
    return curve


def transform_x(x, x_transform):
    x = np.asarray(x, dtype=float)
    if x_transform == "expm1":
        return np.expm1(x)
    if x_transform == "exp":
        return np.exp(x)
    return x


def detect_turning_points(x, y, core_low, core_high):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dydx = np.gradient(y, x)
    rows = []

    for i in range(1, len(x)):
        if not (core_low <= x[i] <= core_high):
            continue
        s0, s1 = np.sign(dydx[i - 1]), np.sign(dydx[i])
        if s0 > 0 and s1 <= 0:
            kind = "local_maximum"
        elif s0 < 0 and s1 >= 0:
            kind = "local_minimum"
        else:
            continue

        rows.append({
            "Turning_Type": kind,
            "X_Model_Scale": float(x[i]),
            "Y_Curve": float(y[i]),
            "Derivative_Before": float(dydx[i - 1]),
            "Derivative_After": float(dydx[i]),
        })
    return rows


def merge_significant_intervals(x, low, high, core_low, core_high,
                                min_points=MIN_INTERVAL_POINTS):
    """
    derivative bootstrap CI > 0 -> significant increase
    derivative bootstrap CI < 0 -> significant decrease
    """
    x = np.asarray(x, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)

    labels = np.full(len(x), "none", dtype=object)
    labels[low > 0] = "increasing"
    labels[high < 0] = "decreasing"
    labels[(x < core_low) | (x > core_high)] = "outside_core"

    rows = []
    start = 0
    while start < len(x):
        label = labels[start]
        end = start
        while end + 1 < len(x) and labels[end + 1] == label:
            end += 1

        n_points = end - start + 1
        if label in {"increasing", "decreasing"} and n_points >= min_points:
            rows.append({
                "Trend": label,
                "Start_X_Model_Scale": float(x[start]),
                "End_X_Model_Scale": float(x[end]),
                "N_Grid_Points": int(n_points),
            })
        start = end + 1
    return rows


def bootstrap_curve_derivatives(X, y, fit_factory, x_grid,
                                center_style="center", y_transform="identity",
                                n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_RANDOM_STATE,
                                term_idx=0):
    'Bootstrap the GAM to estimate confidence intervals for display-scale first\n    derivatives.\n    '
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)

    derivs = []
    curves = []
    n = len(y)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xb = X[idx]
        yb = y[idx]
        try:
            gam_b = fit_factory(Xb, yb)
            curve_b = partial_curve_on_grid(
                gam_b, x_grid, Xb, yb, center_style=center_style, term_idx=term_idx
            )
            curve_b = transform_y(curve_b, y_transform)
            deriv_b = np.gradient(curve_b, x_grid)
            if np.isfinite(deriv_b).all():
                curves.append(curve_b)
                derivs.append(deriv_b)
        except Exception:
            continue

    if not derivs:
        nan = np.full(len(x_grid), np.nan)
        return nan, nan, nan, nan, nan, 0

    D = np.asarray(derivs, dtype=float)
    C = np.asarray(curves, dtype=float)

    return (
        np.nanpercentile(D, 2.5, axis=0),
        np.nanpercentile(D, 50, axis=0),
        np.nanpercentile(D, 97.5, axis=0),
        np.nanpercentile(C, 2.5, axis=0),
        np.nanpercentile(C, 97.5, axis=0),
        D.shape[0],
    )


def analyze_one_model(
    analysis_group,
    outcome,
    exposure,
    data,
    X,
    y,
    fit_factory,
    x_transform="identity",
    y_transform="identity",
    center_style="center",
    cv_folds=5,
    cv_random_state=42,
    term_idx=0,
):
    'Export model, curve, derivative, turning-point, interval, distribution and country\n    diagnostics for one GAM.\n    '
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    x = X[:, term_idx]

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X = X[valid]
    y = y[valid]
    data = data.iloc[np.where(valid)[0]].copy().reset_index(drop=True)
    x = X[:, term_idx]

    if len(y) < 30:
        raise ValueError(f"{analysis_group}/{outcome}: 模型样本不足 N={len(y)}")

    print(f"  {analysis_group}: {outcome} ~ {exposure} (term={term_idx}, N={len(y)})", flush=True)
    gam = fit_factory(X, y)

    q05, q95 = np.nanquantile(x, [CORE_Q_LOW, CORE_Q_HIGH])
    x_grid = np.linspace(np.nanmin(x), np.nanmax(x), GRID_N)

    curve_model = partial_curve_on_grid(
        gam, x_grid, X, y, center_style=center_style, term_idx=term_idx
    )
    curve_display = transform_y(curve_model, y_transform)
    derivative = np.gradient(curve_display, x_grid)

    d_lo, d_med, d_hi, c_lo, c_hi, boot_ok = bootstrap_curve_derivatives(
        X, y, fit_factory, x_grid,
        center_style=center_style,
        y_transform=y_transform,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_RANDOM_STATE,
        term_idx=term_idx,
    )

    if boot_ok == 0:
        raise RuntimeError(f"{analysis_group}/{outcome}/{exposure}: 所有 bootstrap 拟合失败")
    if boot_ok < BOOTSTRAP_N:
        print(f"  [warning] bootstrap successful: {boot_ok}/{BOOTSTRAP_N}", flush=True)

    x_display = transform_x(x_grid, x_transform)
    x_obs_display = transform_x(x, x_transform)
    y_obs_display = transform_y(y, y_transform)

    # Model summary.
    summary = model_summary(
        gam, X, y, fit_factory,
        analysis_group, outcome, exposure,
        cv_folds=cv_folds,
        cv_random_state=cv_random_state,
        term_idx=term_idx,
    )
    summary.update({
        "Bootstrap_Requested": BOOTSTRAP_N,
        "Bootstrap_Successful": boot_ok,
        "Core_X_P05_Model_Scale": float(q05),
        "Core_X_P95_Model_Scale": float(q95),
        "Core_X_P05_Display": float(transform_x([q05], x_transform)[0]),
        "Core_X_P95_Display": float(transform_x([q95], x_transform)[0]),
    })

    # Curve grid.
    curve_rows = []
    for i in range(len(x_grid)):
        trend = "not_significant"
        if np.isfinite(d_lo[i]) and d_lo[i] > 0:
            trend = "significant_increase"
        elif np.isfinite(d_hi[i]) and d_hi[i] < 0:
            trend = "significant_decrease"

        curve_rows.append({
            "Analysis_Group": analysis_group,
            "Outcome": outcome,
            "Exposure": exposure,
            "X_Model_Scale": float(x_grid[i]),
            "X_Display_Scale": float(x_display[i]),
            "In_Core_P05_P95": bool(q05 <= x_grid[i] <= q95),
            "Curve_Model_Scale": float(curve_model[i]),
            "Curve_Display_Scale": float(curve_display[i]),
            "Curve_Bootstrap_Lower95": float(c_lo[i]) if np.isfinite(c_lo[i]) else np.nan,
            "Curve_Bootstrap_Upper95": float(c_hi[i]) if np.isfinite(c_hi[i]) else np.nan,
            "Derivative_Display_per_ModelX": float(derivative[i]),
            "Derivative_Bootstrap_Median": float(d_med[i]) if np.isfinite(d_med[i]) else np.nan,
            "Derivative_Bootstrap_Lower95": float(d_lo[i]) if np.isfinite(d_lo[i]) else np.nan,
            "Derivative_Bootstrap_Upper95": float(d_hi[i]) if np.isfinite(d_hi[i]) else np.nan,
            "Trend_Significance": trend,
        })

    # Intervals with derivative confidence intervals excluding zero.
    interval_rows = merge_significant_intervals(
        x_grid, d_lo, d_hi, q05, q95, MIN_INTERVAL_POINTS
    )
    for row in interval_rows:
        row.update({
            "Analysis_Group": analysis_group,
            "Outcome": outcome,
            "Exposure": exposure,
            "Start_X_Display": float(transform_x([row["Start_X_Model_Scale"]], x_transform)[0]),
            "End_X_Display": float(transform_x([row["End_X_Model_Scale"]], x_transform)[0]),
        })

    # Turning points.
    turning_rows = detect_turning_points(x_grid, curve_display, q05, q95)
    for row in turning_rows:
        row.update({
            "Analysis_Group": analysis_group,
            "Outcome": outcome,
            "Exposure": exposure,
            "X_Display_Scale": float(transform_x([row["X_Model_Scale"]], x_transform)[0]),
        })

    # Exposure and outcome distribution summaries.
    dist_rows = [
        quantile_summary(x, analysis_group, f"{exposure}__model_scale", "model"),
        quantile_summary(x_obs_display, analysis_group, f"{exposure}__display_scale", "display"),
        quantile_summary(y, analysis_group, f"{outcome}__model_scale", "model"),
        quantile_summary(y_obs_display, analysis_group, f"{outcome}__display_scale", "display"),
    ]
    dist_rows = [r for r in dist_rows if r is not None]

    hist_rows = []
    hist_rows.extend(histogram_rows(x_obs_display, analysis_group, f"{exposure}__display_scale"))
    hist_rows.extend(histogram_rows(y_obs_display, analysis_group, f"{outcome}__display_scale"))

    # Country-level model data.
    country = data.copy()
    country.insert(0, "Analysis_Group", analysis_group)
    country.insert(1, "Outcome", outcome)
    country.insert(2, "Exposure", exposure)
    country["Exposure_Model_Scale"] = x
    country["Exposure_Display_Scale"] = x_obs_display
    country["Outcome_Model_Scale"] = y
    country["Outcome_Display_Scale"] = y_obs_display

    return summary, curve_rows, interval_rows, turning_rows, dist_rows, hist_rows, country


# =============================================================================
# 4. Reuse data readers and model specifications for the four health analyses
# =============================================================================

def run_health_analysis(mod_cphi, mod_life, mod_obesity, mod_inactivity):
    summaries = []
    curves = []
    intervals = []
    turnings = []
    distributions = []
    histograms = []
    country_tables = []

    # ---------- CPHI ----------
    df_cphi = mod_cphi.load_and_prepare()

    # The CPHI reader renames CHI_distance_100 to CPHI_Distance.
    # Use CPHI_Distance in the returned data frame.
    # The original CHI_distance_100 column is no longer available after renaming.
    cphi_outcome_col = "CPHI_Distance"
    if cphi_outcome_col not in df_cphi.columns:
        # Fall back to the configured source column if a version retains its original name.
        raw_name = getattr(mod_cphi, "CPHI_COLUMN", None)
        if raw_name in df_cphi.columns:
            cphi_outcome_col = raw_name
        else:
            raise KeyError(
                "CPHI load_and_prepare() 返回的数据中找不到结局列。\n"
                f"期望 CPHI_Distance 或 {raw_name!r}；\n"
                f"当前列：{df_cphi.columns.tolist()}"
            )

    for access_col in HEALTH_ACCESS_TYPES:
        required = [cphi_outcome_col, access_col, "Development_PC1"]
        data = df_cphi.dropna(subset=required).copy()
        x_access = mod_cphi.raw_access_vector(data, access_col)
        development = pd.to_numeric(data["Development_PC1"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(data[cphi_outcome_col], errors="coerce").to_numpy(dtype=float)
        X = np.column_stack([x_access, development])
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
        data, X, y = data.loc[valid].reset_index(drop=True), X[valid], y[valid]

        result = analyze_one_model(
            "Health", "CPHI", access_col, data, X, y,
            fit_factory=mod_cphi.fit_gam,
            x_transform="identity" if access_col == "Composite_Accessibility" else "expm1",
            y_transform="identity",
            center_style="no_center",
            cv_folds=getattr(mod_cphi, "CV_FOLDS", DEFAULT_CV_FOLDS),
            cv_random_state=getattr(mod_cphi, "CV_RANDOM_STATE", DEFAULT_CV_RANDOM_STATE),
        )
        _append_result(result, summaries, curves, intervals, turnings, distributions, histograms, country_tables)

    # ---------- Life expectancy ----------
    df_life, _ = mod_life.load_and_prepare()
    # build_model_arrays() requires Adjusted_* fields; create them as in the source workflow.
    df_life, _ = mod_life.create_all_adjusted_accessibilities(df_life)

    for access_col in HEALTH_ACCESS_TYPES:
        data, X, y, *_ = mod_life.build_model_arrays(df_life, access_col, use_adjusted_access=False)
        result = analyze_one_model(
            "Health", "Life_Expectancy", access_col, data, X, y,
            fit_factory=mod_life.fit_full_gam,
            x_transform="identity" if access_col == "Composite_Accessibility" else "expm1",
            y_transform="identity",
            center_style="center",
            cv_folds=getattr(mod_life, "CV_FOLDS", DEFAULT_CV_FOLDS),
            cv_random_state=getattr(mod_life, "CV_RANDOM_STATE", DEFAULT_CV_RANDOM_STATE),
        )
        _append_result(result, summaries, curves, intervals, turnings, distributions, histograms, country_tables)

    # ---------- Obesity ----------
    df_ob, *_ = mod_obesity.load_and_prepare()
    for access_col in HEALTH_ACCESS_TYPES:
        data, X, y, *_ = mod_obesity.build_model_arrays(df_ob, access_col)
        result = analyze_one_model(
            "Health", "Obesity_Rate", access_col, data, X, y,
            fit_factory=mod_obesity.fit_gam_matrix,
            x_transform="identity" if access_col == "Composite_Accessibility" else "expm1",
            y_transform="exp",  # Back-transform the ln(obesity) model output to percentages.
            center_style="center",
            cv_folds=getattr(mod_obesity, "CV_FOLDS", DEFAULT_CV_FOLDS),
            cv_random_state=getattr(mod_obesity, "CV_RANDOM_STATE", DEFAULT_CV_RANDOM_STATE),
        )
        _append_result(result, summaries, curves, intervals, turnings, distributions, histograms, country_tables)

    # ---------- Physical inactivity ----------
    df_inact = mod_inactivity.load_and_prepare()
    # Allow load_and_prepare() to return either a data frame or (df, rows).
    if isinstance(df_inact, tuple):
        df_inact = df_inact[0]

    for access_col in HEALTH_ACCESS_TYPES:
        # Use fixed-effects statistics consistently for physical inactivity diagnostics.
        data_fe, X_fe, y_fe, *_ = mod_inactivity.prepare_model_data(
            df_inact, access_col, include_continent_fe=True
        )
        result_fe = analyze_one_model(
            "Health", "Physical_Inactivity_Continent_FE", access_col,
            data_fe, X_fe, y_fe,
            fit_factory=lambda X_, y_: mod_inactivity.fit_gam_matrix_mixed(X_, y_, n_smooth=2),
            x_transform="identity" if access_col == "Composite_Accessibility" else "expm1",
            y_transform="identity", center_style="center",
            cv_folds=getattr(mod_inactivity, "CV_FOLDS", DEFAULT_CV_FOLDS),
            cv_random_state=getattr(mod_inactivity, "CV_RANDOM_STATE", DEFAULT_CV_RANDOM_STATE),
        )
        _append_result(result_fe, summaries, curves, intervals, turnings, distributions, histograms, country_tables)

    return summaries, curves, intervals, turnings, distributions, histograms, country_tables


def _append_result(result, summaries, curves, intervals, turnings, distributions, histograms, country_tables):
    summary, curve, interval, turning, dist, hist, country = result
    summaries.append(summary)
    curves.extend(curve)
    intervals.extend(interval)
    turnings.extend(turning)
    distributions.extend(dist)
    histograms.extend(hist)
    country_tables.append(country)


# =============================================================================
# 5. Reuse the Fig. 4 development analysis
# =============================================================================

def run_development_analysis(mod_dev):
    summaries = []
    curves = []
    intervals = []
    turnings = []
    distributions = []
    histograms = []
    country_tables = []
    contribution_rows = []

    merged, _ = mod_dev.load_and_merge()

    # Export development-variable distributions for Fig. 4a/b.
    for col, label, scale in [
        ("GDP_per_capita_USD", "GDP_per_capita_USD", "original"),
        ("Log_GDP", "Log_GDP", "log"),
        ("Urbanization_Rate", "Urbanization_Rate", "original"),
        ("Motor_Vehicles_Per_1000", "Motor_Vehicles_Per_1000", "original"),
        ("Log_Vehicle", "Log_Vehicle", "log1p"),
    ]:
        if col in merged.columns:
            row = quantile_summary(merged[col], "Development", label, scale)
            if row:
                distributions.append(row)
            histograms.extend(histogram_rows(merged[col], "Development", label, HIST_BINS, scale))

    for target in mod_dev.ACCESSIBILITY_TARGETS:
        target_col = target["column"]
        target_short = target["short"]

        required = [target_col] + list(mod_dev.PREDICTOR_COLUMNS)
        data = merged.dropna(subset=required).copy()
        X = data[mod_dev.PREDICTOR_COLUMNS].to_numpy(dtype=float)
        y = pd.to_numeric(data[target_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
        data, X, y = data.loc[valid].reset_index(drop=True), X[valid], y[valid]

        # Diagnose the three smooth terms separately, retaining predictor order.
        for exposure, x_transform in DEVELOPMENT_EXPOSURES:
            term_idx = list(mod_dev.PREDICTOR_COLUMNS).index(exposure)
            result = analyze_one_model(
                "Development",
                outcome=target_short,
                exposure=exposure,
                data=data,
                X=X,
                y=y,
                fit_factory=mod_dev.fit_gam,
                x_transform=x_transform,
                y_transform="identity",
                center_style="center",
                cv_folds=getattr(mod_dev, "CV_FOLDS", DEFAULT_CV_FOLDS),
                cv_random_state=getattr(mod_dev, "CV_RANDOM_STATE", DEFAULT_CV_RANDOM_STATE),
                term_idx=term_idx,
            )
            _append_result(result, summaries, curves, intervals, turnings, distributions, histograms, country_tables)

        # Normalize positive in-sample R² losses from dropping each variable, as in the source model.
        contribution_rows.extend(mod_dev.variable_contribution_by_drop_one(
            X, y,
            {"R2_InSample": result[0]["R2"], "CV_R2": result[0]["CV_R2"]},
            target, "All_Countries",
        ))

    DEVELOPMENT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(contribution_rows).to_csv(
        DEVELOPMENT_DIR / "development_relative_contributions.csv",
        index=False, encoding="utf-8-sig",
    )
    return summaries, curves, intervals, turnings, distributions, histograms, country_tables


# =============================================================================
# 6. Save results
# =============================================================================

def save_outputs(output_dir, prefix, outputs):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries, curves, intervals, turnings, distributions, histograms, country_tables = outputs

    pd.DataFrame(summaries).to_csv(
        output_dir / f"{prefix}_model_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(curves).to_csv(
        output_dir / f"{prefix}_curve_grid_and_derivatives.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(intervals).to_csv(
        output_dir / f"{prefix}_significant_trend_intervals.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(turnings).to_csv(
        output_dir / f"{prefix}_turning_points.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(distributions).to_csv(
        output_dir / f"{prefix}_distribution_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(histograms).to_csv(
        output_dir / f"{prefix}_histogram_bins.csv", index=False, encoding="utf-8-sig"
    )

    if country_tables:
        country_df = pd.concat(country_tables, ignore_index=True, sort=False)
        country_df.to_csv(
            output_dir / f"{prefix}_country_model_data.csv", index=False, encoding="utf-8-sig"
        )


def write_readme():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    lines = [
        "GAM trend diagnostics output",
        "",
        "HEALTH folder: Results 3.4",
        "- health_model_summary.csv: N, R2, CV_R2, EDF, AIC/GCV",
        "- health_curve_grid_and_derivatives.csv: fitted curve + derivative + bootstrap CI",
        "- health_significant_trend_intervals.csv: data-supported increasing/decreasing intervals",
        "- health_turning_points.csv: local maxima/minima within P05-P95 exposure range",
        "- health_distribution_summary.csv: P05/P10/P25/median/P75/P90/P95 etc.",
        "- health_histogram_bins.csv: histogram bin/count/share",
        "- health_country_model_data.csv: countries actually entering each model",
        "",
        "DEVELOPMENT folder: Results 3.3",
        "Files have the same meanings; exposures are Log_GDP, Urbanization_Rate and Log_Vehicle.",
        "Display scales: GDP per capita (USD), urbanization (%), vehicles per 1,000 people.",
        "Health analyses cover Composite, High, Medium and Low accessibility for all four outcomes.",
        "Physical inactivity is exported only as Physical_Inactivity_Continent_FE, including continent effects.",
        "Supplementary Table 4 uses continent-FE physical-inactivity intervals.",
        "Supplementary Table 6 uses the same continent-FE model for physical-inactivity N, R2, CV-R2, EDF and P.",
        "development_relative_contributions.csv: drop-one positive R2 losses, normalized to 100%; not causal contributions.",
        "Health display scales: Composite index; original accessibility units for High/Medium/Low (expm1 back-transform).",
        "A missing interval row means no significant interval only if the corresponding model summary confirms successful bootstrap fits.",
        "",
        f"Bootstrap requested: {BOOTSTRAP_N}",
        f"Core range for interval interpretation: P{CORE_Q_LOW*100:.0f}-P{CORE_Q_HIGH*100:.0f}",
    ]
    (OUTPUT_ROOT / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def _one_summary(frame, outcome, exposure):
    rows = frame[(frame["Outcome"] == outcome) & (frame["Exposure"] == exposure)]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one model: {outcome}/{exposure}; got {len(rows)}")
    row = rows.iloc[0]
    required = ["N", "R2", "CV_R2", "EDF_Exposure", "P_Exposure"]
    if not np.isfinite(row[required].astype(float)).all():
        raise ValueError(f"Incomplete model statistics: {outcome}/{exposure}")
    return row


def _interval_text(intervals, summary, outcome, exposure, decimals=2):
    model = _one_summary(summary, outcome, exposure)
    # Validate calculations before exporting trend intervals.
    if int(model["Bootstrap_Successful"]) != int(model["Bootstrap_Requested"]):
        raise ValueError(f"Incomplete bootstrap: {outcome}/{exposure}")
    selected = intervals[(intervals["Outcome"] == outcome) & (intervals["Exposure"] == exposure)]
    if selected.empty:
        return "No significant interval"
    rows = []
    for _, r in selected.sort_values("Start_X_Display").iterrows():
        pattern = f",.{decimals}f"
        label = "increase" if r["Trend"] == "increasing" else "decrease"
        rows.append(f'{format(r["Start_X_Display"], pattern)} to '
                    f'{format(r["End_X_Display"], pattern)} ({label})')
    return "\n".join(rows)


def _xlsx_values(path):
    """Read existing cells without importing or altering Excel formatting."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        tree = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        values = {}
        for cell in tree.findall(".//s:c", ns):
            value = cell.find("s:v", ns)
            if cell.get("t") == "s":
                text = shared[int(value.text)]
            elif cell.get("t") == "inlineStr":
                text = "".join(cell.itertext())
            else:
                text = value.text if value is not None else None
            values[cell.get("r")] = text
    return values


def _stage_xlsx(path, changes, destination):
    """Change selected cell contents only; preserve all other ZIP members/styles."""
    with ZipFile(path) as z:
        entries = [(info, z.read(info.filename)) for info in z.infolist()]
        xml = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
    for address, value in changes.items():
        # Replace only one existing cell's contents, retaining the original
        # namespace declarations, style id and all untouched worksheet bytes.
        pattern = re.compile(r'(<(?P<q>(?:[A-Za-z_][\w.-]*:)?)c\b[^>]*\br="'
                             + re.escape(address) + r'"[^>]*>).*?</(?P=q)c>', re.S)
        found = pattern.search(xml)
        if found is None:
            raise ValueError(f"Expected existing cell missing: {path.name}/{address}")
        opening = re.sub(r'\s+t="[^"]*"', '', found.group(1))
        prefix = found.group('q')
        if isinstance(value, str):
            opening = opening[:-1] + ' t="inlineStr">'
            content = f'<{prefix}is><{prefix}t xml:space="preserve">{escape(value)}</{prefix}t></{prefix}is>'
        else:
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite table value: {address}")
            content = f'<{prefix}v>{repr(float(value))}</{prefix}v>'
        xml = xml[:found.start()] + opening + content + f'</{prefix}c>' + xml[found.end():]
    payload = xml.encode('utf-8')
    with ZipFile(destination, "w") as z:
        for info, data in entries:
            z.writestr(info, payload if info.filename == "xl/worksheets/sheet1.xml" else data)
    check = _xlsx_values(destination)
    for address, value in changes.items():
        actual = check[address]
        if isinstance(value, str):
            assert actual == value, (address, actual, value)
        else:
            assert np.isclose(float(actual), value, rtol=0, atol=1e-12), address


def sync_supplementary_tables(table_dir):
    """Update Tables 4, 5 (A and B) and 6 from this run, keeping model sources explicit."""
    health = pd.read_csv(HEALTH_DIR / "health_model_summary.csv")
    dev = pd.read_csv(DEVELOPMENT_DIR / "development_model_summary.csv")
    hi = pd.read_csv(HEALTH_DIR / "health_significant_trend_intervals.csv")
    di = pd.read_csv(DEVELOPMENT_DIR / "development_significant_trend_intervals.csv")
    contributions = pd.read_csv(DEVELOPMENT_DIR / "development_relative_contributions.csv")
    shorts = ["Composite", "High_Intensity", "Medium_Intensity", "Low_Intensity"]
    codes = ["CSEOA", "HSEOA", "MSEOA", "LSEOA"]
    exposures = HEALTH_ACCESS_TYPES
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    staging = OUTPUT_ROOT / "table_sync" / stamp
    staging.mkdir(parents=True, exist_ok=False)
    specs = []
    table4 = {}
    for col, short, exposure in zip("BCDE", shorts, exposures):
        for row, predictor, precision in [(3, "Log_GDP", 0), (4, "Urbanization_Rate", 2), (5, "Log_Vehicle", 2)]:
            table4[f"{col}{row}"] = _interval_text(di, dev, short, predictor, precision)
        for row, outcome in [(7, "CPHI"), (8, TABLE4_INACTIVITY_OUTCOME), (9, "Life_Expectancy"), (10, "Obesity_Rate")]:
            table4[f"{col}{row}"] = _interval_text(hi, health, outcome, exposure)
    table4["A12"] = "Health rows report accessibility intervals on the original scale. Physical inactivity uses the continent-fixed-effects model throughout."
    specs.append(("Supplementary_Table4_GAM_trend_intervals.xlsx", table4))

    table5 = {}
    for i, (short, code) in enumerate(zip(shorts, codes)):
        row = 6 + i
        summary = _one_summary(dev, short, "Log_GDP")
        table5.update({f"B{row}": int(summary["N"]), f"C{row}": float(summary["R2"]), f"D{row}": float(summary["CV_R2"])})
        for j, (predictor, _) in enumerate(DEVELOPMENT_EXPOSURES):
            summary = _one_summary(dev, short, predictor)
            selected = contributions[(contributions["Target_Short"] == short) & (contributions["Term"] == predictor)]
            if len(selected) != 1:
                raise ValueError(f"Missing contribution: {short}/{predictor}")
            contribution = float(selected.iloc[0]["Contribution_Percent"])
            if not np.isfinite(contribution):
                raise ValueError(f"Undefined relative contribution: {short}/{predictor}")
            r = 13 + i * 3 + j
            table5.update({f"C{r}": float(summary["EDF_Exposure"]), f"D{r}": float(summary["P_Exposure"]), f"E{r}": contribution})
        total = contributions.loc[contributions["Target_Short"] == short, "Contribution_Percent"].sum()
        if not np.isclose(total, 100):
            raise ValueError(f"Relative contributions do not sum to 100: {short}")
    table5["A27"] = "Relative contributions are normalized positive decreases in in-sample R² on removing individual predictors; they do not denote causal effects. All models use current national accessibility data."
    specs.append(("Supplementary_Table5_Development.xlsx", table5))

    table6 = {}
    outcomes = [(TABLE4_INACTIVITY_OUTCOME, "Physical inactivity"), ("Obesity_Rate", "Obesity"), ("Life_Expectancy", "Life expectancy"), ("CPHI", "CPHI")]
    for i, (outcome, label) in enumerate(outcomes):
        for j, exposure in enumerate(exposures):
            r = 6 + i * 4 + j
            primary = _one_summary(health, outcome, exposure)
            table6.update({f"C{r}": int(primary["N"]), f"D{r}": round(float(primary["R2"]), 2),
                           f"E{r}": round(float(primary["CV_R2"]), 2), f"F{r}": float(primary["EDF_Exposure"]),
                           f"G{r}": float(primary["P_Exposure"])})
    specs.append(("Supplementary_Table6_Health_outcomes.xlsx", table6))
    log = []
    # Validate every source and stage all three before publishing any table.
    for name, changes in specs:
        path = Path(table_dir) / name
        before = _xlsx_values(path)
        # Layout anchors protect against writing to a different table version.
        if "Table4" in name:
            assert before.get("A1") == "Indicator" and before.get("A10") == "Obesity prevalence"
        elif "Table5" in name:
            assert before.get("A6") == "CSEOA" and before.get("B13") == "GDP"
        else:
            assert before.get("A6") == "Physical inactivity" and before.get("B6") == "CSEOA"
        if set(changes) - set(before):
            raise ValueError(f"Table layout differs: {name}")
        shutil.copy2(path, staging / (name + ".before.bak"))
        _stage_xlsx(path, changes, staging / name)
        log.extend({"File": name, "Cell": address, "Before": before[address], "After": value} for address, value in changes.items())
    for name, _ in specs:
        path = Path(table_dir) / name
        if path.read_bytes() != (staging / (name + ".before.bak")).read_bytes():
            raise RuntimeError(f"Table changed during calculation: {path}")
        try:
            with path.open("r+b"):
                pass
        except PermissionError as exc:
            raise PermissionError(f"请关闭 Excel 中的 {name} 后重试；新版表格已保存于 {staging}") from exc
    (staging / "cell_changes.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    published = []
    try:
        for name, _ in specs:
            shutil.copy2(staging / name, Path(table_dir) / name)
            published.append(name)
            print(f"Updated supplementary table: {Path(table_dir) / name}", flush=True)
    except OSError:
        for name in published:
            shutil.copy2(staging / (name + ".before.bak"), Path(table_dir) / name)
        raise
    print(f"Table backups and cell-level audit: {staging}", flush=True)


# =============================================================================
# 7. main
# =============================================================================

def main():
    global OUTPUT_ROOT, HEALTH_DIR, DEVELOPMENT_DIR, BOOTSTRAP_N
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_N)
    parser.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    parser.add_argument("--no-sync-tables", action="store_true", help="Only export diagnostics; do not update Excel tables")
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    OUTPUT_ROOT = args.output_root
    HEALTH_DIR = OUTPUT_ROOT / "health"
    DEVELOPMENT_DIR = OUTPUT_ROOT / "development"
    BOOTSTRAP_N = args.bootstrap
    for d in [OUTPUT_ROOT, HEALTH_DIR, DEVELOPMENT_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    print("\n[1/3] Importing original analysis scripts...")
    print("  CPHI       :", SCRIPT_CPHI.name)
    print("  Life       :", SCRIPT_LIFE.name)
    print("  Obesity    :", SCRIPT_OBESITY.name)
    print("  Inactivity :", SCRIPT_INACTIVITY.name)
    print("  Development:", SCRIPT_DEVELOPMENT.name)

    mod_cphi = load_module("orig_cphi", SCRIPT_CPHI)
    mod_life = load_module("orig_life", SCRIPT_LIFE)
    mod_obesity = load_module("orig_obesity", SCRIPT_OBESITY)
    mod_inactivity = load_module("orig_inactivity", SCRIPT_INACTIVITY)
    mod_dev = load_module("orig_development", SCRIPT_DEVELOPMENT)

    print("\n[2/3] Running HEALTH diagnostics...")
    health_outputs = run_health_analysis(
        mod_cphi, mod_life, mod_obesity, mod_inactivity
    )
    save_outputs(HEALTH_DIR, "health", health_outputs)

    print("\n[3/3] Running DEVELOPMENT diagnostics...")
    dev_outputs = run_development_analysis(mod_dev)
    save_outputs(DEVELOPMENT_DIR, "development", dev_outputs)

    write_readme()
    if not args.no_sync_tables:
        sync_supplementary_tables(args.table_dir)

    print("\nDone.")
    print(f"Health outputs:      {HEALTH_DIR}")
    print(f"Development outputs: {DEVELOPMENT_DIR}")
    print("\n建议先看：")
    print("  health/health_significant_trend_intervals.csv")
    print("  health/health_turning_points.csv")
    print("  health/health_distribution_summary.csv")
    print("  development/development_significant_trend_intervals.csv")
    print("  development/development_distribution_summary.csv")


if __name__ == "__main__":
    main()
