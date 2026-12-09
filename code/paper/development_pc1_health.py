"""Refit the single-predictor GAMs in Extended Data Fig. 3 from saved country inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pygam import LinearGAM, s
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from repo_paths import repository_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(repository_path("data/paper/13_development_pc1_health")),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(repository_path("outputs/development_pc1_health_refit")),
    )
    args = parser.parse_args()
    reference = pd.read_csv(args.input_dir / "Figure_Summary.csv")
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    summaries = []

    for row in reference.itertuples(index=False):
        data = pd.read_csv(args.input_dir / f"{row.Outcome}_Model_Data.csv")
        predictor = data[["Development_PC1"]].to_numpy()
        outcome = data[row.Outcome].to_numpy()
        model = LinearGAM(s(0, n_splines=8), lam=row.Lambda, max_iter=300)
        model.fit(predictor, outcome)
        cv_prediction = np.empty(len(data))
        for train, test in folds.split(predictor):
            fold_model = LinearGAM(s(0, n_splines=8), lam=row.Lambda, max_iter=300)
            fold_model.fit(predictor[train], outcome[train])
            cv_prediction[test] = fold_model.predict(predictor[test])
        cv_r2 = r2_score(outcome, cv_prediction)
        summaries.append({
            "Outcome": row.Outcome,
            "N": len(data),
            "CV_R2": cv_r2,
            "GAM_P": model.statistics_["p_values"][0],
            "reference_CV_R2": row.CV_R2,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(args.output_dir / "model_summary.csv", index=False)


if __name__ == "__main__":
    main()
