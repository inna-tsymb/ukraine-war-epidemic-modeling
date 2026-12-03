"""Shared by test_golden.py and regenerate_golden.py."""

import os
import platform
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
    "waning_sensitivity_forecast",
    "waning_sensitivity_history",
    "waning_sensitivity_ml",
]
# Tables produced by Gradient Boosting models (small training sets). Tree splits on 13-78 rows
# hit near-ties, so exact values depend on CPU architecture even with pinned libraries and one
# thread. They are compared strictly (rtol 1e-6) only on the platform the references were
# generated on (the canonical CI platform, linux-x86_64); elsewhere the structure must match
# and the R2 scores must agree within R2_ATOL_OFF_PLATFORM.
R2_ATOL_OFF_PLATFORM = 0.1
R2_COLUMNS = ["R2_LOO"]
PLATFORM_DEPENDENT = [
    "ml_model_metrics",
    "ml_predictions",
    "ml_feature_importance",
    "ml_forecast_summary",
    "seir_vs_ml_comparison",
    "waning_sensitivity_ml",
]
PLATFORM_FILE = GOLDEN / "PLATFORM"


def current_platform() -> str:
    return f"{sys.platform}-{platform.machine()}"


def golden_platform() -> str:
    return PLATFORM_FILE.read_text().strip()


def assert_same_structure(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Same columns/rows/keys and finite numbers, but values may differ."""
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    for col in expected.columns:
        if expected[col].dtype == object or str(expected[col].dtype).startswith("str"):
            assert actual[col].tolist() == expected[col].tolist(), col
        else:
            assert actual[col].notna().all(), col
            assert pd.api.types.is_numeric_dtype(actual[col]), col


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
