"""Classical ML Forecasting for War-Related Epidemic Risk in Ukraine

Gradient Boosting model trained on SEIR simulation outputs (2014-2026)
to predict reported disease cases from infrastructure destruction features.

Complements the mechanistic SEIR model with a data-driven approach:
  - Feature importance: quantifies relative impact of each war factor
  - ML vs SEIR comparison: cross-validates both approaches
  - Scenario projections: 2027-2035 under baseline/ceasefire/escalation

Features: displacement, WASH deficit, healthcare disruption,
          vaccination coverage, effective R₀, year trend
Target:   annual reported cases per disease

Author: Кучерова І.Б., ЦГЗ МОЗ України"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut

from epimodel.ml.features import FEATURE_BASE, FEATURE_COLS, historical_rows, scenario_rows
from epimodel.ml.forecast import forecast_disease
from epimodel.params import (
    DISEASES,
    POP_2024,
    REPORTING_FRACTION,
)
from epimodel.paths import DATA
from epimodel.scenarios import FORECAST_YEARS, SCENARIOS
from epimodel.seir import run_simulation

warnings.filterwarnings("ignore")


def build_training_data():
    """
    Extract features and targets from SEIR historical simulations (2014-2026).
    Each row = one disease × one year.
    """
    rows = [row for dk in DISEASES for row in historical_rows(dk)]
    cols = [
        "disease",
        "disease_uk",
        "year",
        *FEATURE_BASE,
        "war_period",
        "reported_cases",
        "total_infections",
    ]
    return pd.DataFrame(rows)[cols]


def build_scenario_features(disease_key, scenario_key):
    """Build feature rows for forecast years under a given scenario."""
    return pd.DataFrame(scenario_rows(disease_key, scenario_key))


def train_per_disease_models(train_df):
    """Train one Gradient Boosting model per disease."""
    models = {}
    metrics = []

    for dk in DISEASES:
        disease_data = train_df[train_df["disease"] == dk].copy()
        X = disease_data[FEATURE_COLS].values
        y = disease_data["reported_cases"].values

        # Gradient Boosting with conservative hyperparameters (small dataset)
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X, y)

        # Leave-One-Out CV (appropriate for n=13)
        loo = LeaveOneOut()
        cv_preds = np.zeros(len(y))
        for train_idx, test_idx in loo.split(X):
            m = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=42,
            )
            m.fit(X[train_idx], y[train_idx])
            cv_preds[test_idx] = m.predict(X[test_idx])

        cv_preds = np.maximum(cv_preds, 0)  # non-negative
        mae = mean_absolute_error(y, cv_preds)
        r2 = r2_score(y, cv_preds)

        models[dk] = model
        metrics.append(
            {
                "disease": dk,
                "disease_uk": DISEASES[dk]["name_uk"],
                "n_samples": len(y),
                "MAE_LOO": round(mae, 1),
                "R2_LOO": round(r2, 3),
                "mean_cases": round(np.mean(y), 1),
                "MAPE_LOO": round(100 * mae / max(np.mean(y), 1), 1),
            }
        )

        print(
            f"  {DISEASES[dk]['name_uk']:15s}  R²={r2:.3f}  MAE={mae:.0f}  "
            f"MAPE={100 * mae / max(np.mean(y), 1):.0f}%"
        )

    return models, pd.DataFrame(metrics)


def ml_forecast_scenarios(models, train_df):
    """Generate ML-based forecasts for 2027-2035 under 3 scenarios."""
    all_predictions = []

    for dk in DISEASES:
        for sc_key, sc in SCENARIOS.items():
            feat_df = build_scenario_features(dk, sc_key)
            X_pred = feat_df[FEATURE_COLS].values
            preds = models[dk].predict(X_pred)
            preds = np.maximum(preds, 0)  # non-negative

            for j, y in enumerate(FORECAST_YEARS):
                all_predictions.append(
                    {
                        "disease": dk,
                        "disease_uk": DISEASES[dk]["name_uk"],
                        "scenario": sc["name_uk"],
                        "scenario_key": sc_key,
                        "year": y,
                        "ml_predicted_cases": preds[j],
                    }
                )

    return pd.DataFrame(all_predictions)


def generate_ml_summary(ml_preds):
    """Summary table of ML forecasts by disease and scenario."""
    rows = []
    for dk in DISEASES:
        d = DISEASES[dk]
        for sc_key, sc in SCENARIOS.items():
            sc_data = ml_preds[(ml_preds["disease"] == dk) & (ml_preds["scenario_key"] == sc_key)]
            total = sc_data["ml_predicted_cases"].sum()
            peak_year = sc_data.loc[sc_data["ml_predicted_cases"].idxmax(), "year"]
            peak_cases = sc_data["ml_predicted_cases"].max()

            rows.append(
                {
                    "Disease_uk": d["name_uk"],
                    "Scenario": sc["name_uk"],
                    "ML_total_2027_2035": int(total),
                    "ML_peak_year": int(peak_year),
                    "ML_peak_cases": int(peak_cases),
                    "Est_deaths_disrupted": int(total * d["cfr_disrupted"]),
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "ml_forecast_summary.csv", index=False)
    return summary


def seir_baseline_reference(disease_key):
    """SEIR numbers the ML forecast is compared against (computed, not read from disk).

    Returns ``{"total": ..., "yearly": ...}``: total reported cases 2027-2035 under the
    baseline scenario, and the yearly reported series from a plain 2014-2035 simulation.
    """
    forecast_df = forecast_disease(disease_key, "baseline")
    in_window = forecast_df[forecast_df["year"].isin(FORECAST_YEARS)]
    rf = REPORTING_FRACTION.get(disease_key, 0.1)
    sim = run_simulation(disease_key, list(range(2014, 2036)), POP_2024, initial_infected=10)
    return {
        "total": int(in_window["reported_cases"].sum()),
        "yearly": sim.groupby("year")["new_infections"].sum() * rf,
    }
