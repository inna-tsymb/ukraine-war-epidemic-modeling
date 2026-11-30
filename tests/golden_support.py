"""Shared by test_golden.py and regenerate_golden.py."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

GOLDEN = Path(__file__).parent / "golden"

# Small result tables compared directly (floating point, rtol 1e-6).
TABLES = [
    "seir_parameters",
    "period_summary",
    "calibration_measles",
    "ml_training_data",
    "ml_pooled_training",
    "ml_model_metrics",
    "ml_predictions",
    "ridge_predictions",
    "ml_feature_importance",
    "ml_forecast_summary",
    "forecast_summary",
    "combined_risk",
    "seir_vs_ml_comparison",
]
# Daily simulation outputs are large; compare a per-year digest instead.
SIMULATION_GLOBS = ["seir_simulation_*.csv", "intervention_*.csv"]
DIGEST = "simulation_digest.csv"


def run_pipeline(home: Path) -> Path:
    """Run ``epimodel all`` in an isolated home; return its data directory."""
    env = {**os.environ, "EPIMODEL_HOME": str(home), "MPLBACKEND": "Agg"}
    subprocess.run(
        [sys.executable, "-m", "epimodel.cli", "all"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return home / "data"


def simulation_digest(data_dir: Path) -> pd.DataFrame:
    rows = []
    for pattern in SIMULATION_GLOBS:
        for f in sorted(data_dir.glob(pattern)):
            df = pd.read_csv(f)
            keys = [c for c in ("scenario", "intervention") if c in df.columns]
            g = df.groupby(["year", *keys])
            out = g.agg(new_infections=("new_infections", "sum"), R_eff_last=("R_eff", "last"))
            out = out.reset_index()
            out.insert(0, "file", f.name)
            rows.append(out)
    return pd.concat(rows, ignore_index=True)
